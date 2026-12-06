"""Synthetic dataset generation pipeline on top of a local Lemonade Server.

Stages (each one runs to completion before the next, so generator and judge
can be different LLMs even with Lemonade's one-LLM-loaded-at-a-time default):

  1. seeds     topics mode:    expand seed topics into subtopics
               documents mode: chunk text files into passages
  2. prompts   write diverse user instructions (persona x task type x difficulty)
  3. answers   generate the assistant response for every instruction
  4. judge     LLM-as-judge scores each pair 1-10 (optional)
  5. dedup     drop near-duplicate instructions via embedding cosine similarity
  6. export    chat-format + alpaca-format JSONL, train/val split, stats

Every stage caches its output under <output_dir>/_work, so an interrupted
run resumes where it stopped. Delete that folder to start fresh.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .lemonade_client import LemonadeClient, LemonadeError

DEFAULTS = {
    "server": {"base_url": "http://localhost:13305/api/v1", "timeout": 600},
    "models": {"generator": "Qwen3-4B-GGUF", "judge": "Qwen3-4B-GGUF",
               "embedder": "nomic-embed-text-v1-GGUF"},
    "mode": "topics",
    "domain": "general knowledge",
    "language": "English",
    "seed_topics": [],
    "documents_dir": "seeds/docs",
    "chunk_chars": 1800,
    "subtopics_per_topic": 4,
    "samples_per_subtopic": 3,
    "samples_per_chunk": 3,
    "personas": ["a curious beginner"],
    "task_types": ["explanation"],
    "difficulties": ["easy", "medium", "hard"],
    "system_prompt": "You are a helpful, accurate assistant.",
    "generation": {"prompt_temperature": 0.9, "answer_temperature": 0.6,
                   "max_answer_tokens": 1200, "no_think": True},
    "quality": {"enable_judge": True, "min_score": 7, "enable_dedup": True,
                "dedup_threshold": 0.92, "min_answer_chars": 40},
    "split": {"val_fraction": 0.1},
    "concurrency": 2,
    "seed": 42,
    "output_dir": "output",
}


# --------------------------------------------------------------------- utils
def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def sid(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class JsonlCache:
    """Append-only JSONL keyed by 'id' — gives every stage resumability."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.rows: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["id"]] = row

    def __contains__(self, key: str) -> bool:
        return key in self.rows

    def add(self, row: dict) -> None:
        with self.lock:
            self.rows[row["id"]] = row
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


# ------------------------------------------------------------------ pipeline
class Pipeline:
    def __init__(self, config: dict, base_dir: Path):
        self.cfg = deep_merge(DEFAULTS, config)
        self.base_dir = base_dir
        self.client = LemonadeClient(self.cfg["server"]["base_url"], self.cfg["server"]["timeout"])
        self.out = (base_dir / self.cfg["output_dir"]).resolve()
        self.work = self.out / "_work"
        self.work.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(self.cfg["seed"])
        self.gen_model = self.cfg["models"]["generator"]
        self.judge_model = self.cfg["models"]["judge"]

    # helpers -----------------------------------------------------------
    def _user(self, text: str) -> dict:
        if self.cfg["generation"].get("no_think"):
            text += "\n/no_think"  # Qwen3 soft switch; harmless for other models
        return {"role": "user", "content": text}

    def _parallel(self, items, fn, label: str) -> None:
        if not items:
            log(f"{label}: nothing to do (cached)")
            return
        done, failed, t0 = 0, 0, time.time()
        with ThreadPoolExecutor(max_workers=self.cfg["concurrency"]) as ex:
            futs = [ex.submit(fn, it) for it in items]
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as e:  # keep going; failures are just skipped
                    failed += 1
                    log(f"  ! {label} item failed: {e}")
                done += 1
                if done % 5 == 0 or done == len(items):
                    rate = done / max(time.time() - t0, 1e-6)
                    eta = (len(items) - done) / max(rate, 1e-6)
                    log(f"  {label}: {done}/{len(items)} ({failed} failed) ~{eta:.0f}s left")

    # stage 1 -----------------------------------------------------------
    def stage_seeds(self) -> list[dict]:
        cache = JsonlCache(self.work / "seeds.jsonl")
        if self.cfg["mode"] == "documents":
            return self._seed_documents(cache)
        topics = self.cfg["seed_topics"]
        if not topics:
            raise ValueError("mode 'topics' needs a non-empty seed_topics list")
        n = self.cfg["subtopics_per_topic"]

        def expand(topic: str):
            msg = (f"Domain: {self.cfg['domain']}.\nList {n} distinct, specific subtopics of "
                   f"\"{topic}\" that a dataset of user questions should cover. Make them "
                   f"non-overlapping and concrete.\nReturn JSON: {{\"subtopics\": [string, ...]}}")
            res = self.client.chat_json(self.gen_model, [self._user(msg)], temperature=0.8, max_tokens=600)
            subs = res.get("subtopics", []) if isinstance(res, dict) else res
            cache.add({"id": sid("topic", topic), "topic": topic,
                       "subtopics": [str(s) for s in subs][:n]})

        todo = [t for t in topics if sid("topic", t) not in cache]
        self._parallel(todo, expand, "seeds")
        seeds = []
        for t in topics:
            row = cache.rows.get(sid("topic", t))
            if row:
                seeds += [{"id": sid("sub", t, s), "topic": t, "subtopic": s} for s in row["subtopics"]]
        log(f"seeds: {len(seeds)} subtopics from {len(topics)} topics")
        return seeds

    def _seed_documents(self, cache: JsonlCache) -> list[dict]:
        ddir = (self.base_dir / self.cfg["documents_dir"]).resolve()
        files = sorted(p for p in ddir.rglob("*") if p.suffix.lower() in {".txt", ".md"})
        if not files:
            raise ValueError(f"No .txt/.md files found in {ddir}")
        size = self.cfg["chunk_chars"]
        seeds = []
        for f in files:
            text = f.read_text(encoding="utf-8", errors="ignore")
            paras, buf = [p.strip() for p in text.split("\n\n") if p.strip()], ""
            chunks = []
            for p in paras:
                if len(buf) + len(p) > size and buf:
                    chunks.append(buf)
                    buf = ""
                buf = f"{buf}\n\n{p}" if buf else p
            if buf:
                chunks.append(buf)
            for i, c in enumerate(chunks):
                if len(c) >= 200:
                    seeds.append({"id": sid("chunk", f.name, i), "source": f.name, "chunk": i, "passage": c})
        log(f"seeds: {len(seeds)} passages from {len(files)} files")
        return seeds

    # stage 2 -----------------------------------------------------------
    def stage_prompts(self, seeds: list[dict]) -> list[dict]:
        cache = JsonlCache(self.work / "prompts.jsonl")
        doc_mode = self.cfg["mode"] == "documents"
        per = self.cfg["samples_per_chunk" if doc_mode else "samples_per_subtopic"]
        jobs = []
        for s in seeds:
            for k in range(per):
                pid = sid("prompt", s["id"], k)
                if pid in cache:
                    continue
                r = random.Random(f"{self.cfg['seed']}-{pid}")  # deterministic per job → resumable
                jobs.append({"id": pid, "seed": s, "persona": r.choice(self.cfg["personas"]),
                             "task_type": r.choice(self.cfg["task_types"]),
                             "difficulty": r.choice(self.cfg["difficulties"])})

        def make(job):
            s = job["seed"]
            if doc_mode:
                ctx = f"Source passage:\n\"\"\"\n{s['passage']}\n\"\"\"\n\nThe request must be answerable from this passage alone."
            else:
                ctx = f"Topic: {s['topic']} → subtopic: {s['subtopic']}"
            msg = (f"You write realistic user messages for training an AI assistant ({self.cfg['domain']}).\n"
                   f"{ctx}\nAuthor persona: {job['persona']}\nTask type: {job['task_type']}\n"
                   f"Difficulty: {job['difficulty']}\nLanguage: {self.cfg['language']}\n\n"
                   "Write ONE message that this person sends TO the assistant, asking it to do something "
                   "(the task type describes what they ask for). It must be a request or question in the "
                   "user's own voice, NOT the answer, NOT a summary, NOT a reply from support. Be specific, "
                   "include any needed details or data inline (except when the user would refer to a "
                   "document the assistant has), vary phrasing, and do not mention the persona, task type "
                   "or difficulty labels.\n"
                   "Return JSON: {\"instruction\": string}")
            res = self.client.chat_json(self.gen_model, [self._user(msg)],
                                        temperature=self.cfg["generation"]["prompt_temperature"], max_tokens=500)
            instr = (res.get("instruction") if isinstance(res, dict) else None) or ""
            if len(instr.strip()) < 10:
                raise LemonadeError("empty instruction")
            cache.add({**{k: v for k, v in job.items() if k != "seed"}, "seed_id": s["id"],
                       "meta": {k: v for k, v in s.items() if k not in ("id",)},
                       "instruction": instr.strip()})

        self._parallel(jobs, make, "prompts")
        return list(cache.rows.values())

    # stage 3 -----------------------------------------------------------
    def stage_answers(self, prompts: list[dict]) -> list[dict]:
        cache = JsonlCache(self.work / "answers.jsonl")
        doc_mode = self.cfg["mode"] == "documents"
        jobs = [p for p in prompts if p["id"] not in cache]

        def answer(p):
            system = self.cfg["system_prompt"]
            user = p["instruction"]
            gen_user = user
            if doc_mode:  # ground the answer, but the exported sample keeps the plain question
                gen_user = (f"Use only this reference material to answer.\n\"\"\"\n{p['meta']['passage']}\n\"\"\"\n\n"
                            f"Question: {user}")
            text = self.client.chat(self.gen_model, [{"role": "system", "content": system}, self._user(gen_user)],
                                    temperature=self.cfg["generation"]["answer_temperature"],
                                    max_tokens=self.cfg["generation"]["max_answer_tokens"])
            if not text:
                raise LemonadeError("empty answer")
            cache.add({**p, "response": text})

        self._parallel(jobs, answer, "answers")
        return list(cache.rows.values())

    # stage 4 -----------------------------------------------------------
    def stage_judge(self, rows: list[dict]) -> list[dict]:
        if not self.cfg["quality"]["enable_judge"]:
            return rows
        cache = JsonlCache(self.work / "judged.jsonl")
        jobs = [r for r in rows if r["id"] not in cache]

        def judge(r):
            ref = ""
            if self.cfg["mode"] == "documents":
                ref = f"Reference passage (ground truth):\n\"\"\"\n{r['meta']['passage']}\n\"\"\"\n\n"
            msg = (f"You are a strict reviewer of AI training data. Most samples deserve 5-8; give 9-10 "
                   f"only to flawless ones.\n{ref}"
                   f"USER MESSAGE:\n{r['instruction']}\n\nASSISTANT RESPONSE:\n{r['response']}\n\n"
                   "First list every concrete problem, then score 1-10. Check:\n"
                   "- Is the user message a genuine request a real user would send? If it is itself an "
                   "answer/summary/support reply, or the response just repeats it, score at most 3.\n"
                   "- Is every claim in the response correct"
                   + (" AND supported by the reference passage? Misapplying a rule to the user's situation "
                      "is a factual error" if ref else "") + "? Any factual error: score at most 4.\n"
                   "- Does it fully answer every part of the request, clearly and without padding?\n"
                   "Return JSON: {\"issues\": [string, ...], \"score\": integer 1-10, \"reason\": short string}")
            res = self.client.chat_json(self.judge_model, [self._user(msg)], temperature=0.1, max_tokens=600)
            try:
                score = int(res.get("score"))
            except (TypeError, ValueError, AttributeError):
                raise LemonadeError(f"bad judge output: {res}")
            cache.add({**r, "judge_score": max(1, min(10, score)), "judge_reason": res.get("reason", ""),
                       "judge_issues": res.get("issues", [])})

        self._parallel(jobs, judge, "judge")
        return list(cache.rows.values())

    # stage 5 -----------------------------------------------------------
    def stage_dedup(self, rows: list[dict]) -> tuple[list[dict], int]:
        if not self.cfg["quality"]["enable_dedup"] or len(rows) < 2:
            return rows, 0
        log(f"dedup: embedding {len(rows)} instructions")
        texts = [f"search_document: {r['instruction']}" for r in rows]
        vecs = self.client.embed(self.cfg["models"]["embedder"], texts)
        unit = []
        for v in vecs:
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            unit.append([x / n for x in v])
        thr = self.cfg["quality"]["dedup_threshold"]
        # keep higher-scoring rows first when there is a conflict
        order = sorted(range(len(rows)), key=lambda i: -rows[i].get("judge_score", 0))
        kept_idx: list[int] = []
        for i in order:
            if all(sum(a * b for a, b in zip(unit[i], unit[j])) < thr for j in kept_idx):
                kept_idx.append(i)
        kept = [rows[i] for i in sorted(kept_idx)]
        return kept, len(rows) - len(kept)

    # stage 6 -----------------------------------------------------------
    def export(self, all_rows: list[dict], kept: list[dict], stats: dict) -> None:
        sys_prompt = self.cfg["system_prompt"]
        with_ctx = self.cfg["mode"] == "documents" and self.cfg.get("include_context_in_export", True)

        def ctx(r):
            return r["meta"]["passage"] if with_ctx else ""

        def chat_fmt(r):
            user = f"Context:\n{ctx(r)}\n\nQuestion: {r['instruction']}" if with_ctx else r["instruction"]
            return {"messages": [{"role": "system", "content": sys_prompt},
                                 {"role": "user", "content": user},
                                 {"role": "assistant", "content": r["response"]}]}

        def alpaca_fmt(r):
            return {"instruction": r["instruction"], "input": ctx(r), "output": r["response"]}

        shuffled = kept[:]
        random.Random(self.cfg["seed"]).shuffle(shuffled)
        n_val = int(len(shuffled) * self.cfg["split"]["val_fraction"])
        val, train = shuffled[:n_val], shuffled[n_val:]

        write_jsonl(self.out / "raw_with_metadata.jsonl", all_rows)
        write_jsonl(self.out / "dataset_chat.jsonl", map(chat_fmt, shuffled))
        write_jsonl(self.out / "dataset_alpaca.jsonl", map(alpaca_fmt, shuffled))
        write_jsonl(self.out / "train.jsonl", map(chat_fmt, train))
        write_jsonl(self.out / "val.jsonl", map(chat_fmt, val))
        stats.update({"train": len(train), "val": len(val)})
        (self.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # driver ------------------------------------------------------------
    def run(self) -> dict:
        t0 = time.time()
        if not self.client.health():
            sys.exit(f"Lemonade server not reachable at {self.cfg['server']['base_url']}. "
                     "Start it with:  lemonade-server serve   (or open the Lemonade app)")
        log(f"Lemonade OK — generator={self.gen_model} judge={self.judge_model} mode={self.cfg['mode']}")

        seeds = self.stage_seeds()
        prompts = self.stage_prompts(seeds)
        answers = self.stage_answers(prompts)
        judged = self.stage_judge(answers)

        q = self.cfg["quality"]
        good = [r for r in judged if len(r["response"]) >= q["min_answer_chars"]
                and (not q["enable_judge"] or r.get("judge_score", 0) >= q["min_score"])]
        kept, n_dupes = self.stage_dedup(good)

        scores = [r["judge_score"] for r in judged if "judge_score" in r]
        stats = {
            "mode": self.cfg["mode"], "generator": self.gen_model, "judge": self.judge_model,
            "seeds": len(seeds), "generated": len(answers), "judged": len(scores),
            "passed_quality": len(good), "near_duplicates_removed": n_dupes, "final": len(kept),
            "mean_judge_score": round(sum(scores) / len(scores), 2) if scores else None,
            "score_histogram": {str(s): scores.count(s) for s in range(1, 11) if scores.count(s)},
            "by_task_type": _count(kept, "task_type"), "by_difficulty": _count(kept, "difficulty"),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        self.export(judged, kept, stats)
        log(f"done: {len(kept)} samples kept of {len(answers)} generated → {self.out}")
        return stats


def _count(rows, key):
    out: dict[str, int] = {}
    for r in rows:
        out[r.get(key, "?")] = out.get(r.get(key, "?"), 0) + 1
    return out
