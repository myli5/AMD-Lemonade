import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


class Lesson07(NarratedScene):
    LESSON = 7
    SUBTITLE = "How the work of running an LLM is divided, and how to choose"

    def construct(self):
        self.intro(
            "We've seen the three engines inside a Ryzen AI processor. Now let's see how they "
            "divide the work of running a large language model, and how to choose the right "
            "one for your task.")
        self.phases()
        self.roles()
        self.hybrid()
        self.decision()
        self.outro("Let's recap.", [
            ("Prefill reads the prompt in parallel: compute-bound → time to first token",
             "Prefill reads the prompt in parallel. It's compute-bound, and sets the time to "
             "first token."),
            ("Decode makes one token at a time: memory-bandwidth-bound → tokens per second",
             "Decode generates one token at a time. It's bound by memory bandwidth, and sets "
             "tokens per second."),
            ("CPU orchestrates · GPU maximizes throughput · NPU maximizes efficiency",
             "The CPU orchestrates, the GPU maximizes throughput, and the NPU maximizes "
             "efficiency."),
            ("Hybrid mode: NPU for prefill, iGPU for decode",
             "Hybrid mode combines them: the NPU for prefill, the integrated GPU for decode."),
        ])

    # ------------------------------------------------------------------
    def phases(self):
        prompt = ["Why", "is", "the", "sky", "blue", "?"]
        p_tok = VGroup(*[pill(w, SKY, 24) for w in prompt]).arrange(RIGHT, buff=0.15)
        p_lbl = T("Prompt tokens", 22, GREY_L, BOLD)
        top = VGroup(p_lbl, p_tok).arrange(RIGHT, buff=0.4).move_to(UP * 2.0)
        model = RoundedRectangle(corner_radius=0.2, width=3.2, height=1.2, stroke_color=LEMON,
                                 stroke_width=3, fill_color=LEMON, fill_opacity=0.12)
        model.move_to(UP * 0.35 + RIGHT * 0.3)
        model_lbl = T("LLM", 32, LEMON, BOLD).move_to(model)
        weights = RoundedRectangle(corner_radius=0.15, width=3.6, height=0.6, stroke_color=TEAL,
                                   stroke_width=2, fill_color=TEAL, fill_opacity=0.15)
        weights.next_to(model, RIGHT, buff=0.9)
        w_lbl = fit(T("model weights in memory", 20, TEAL, BOLD), weights.width - 0.3).move_to(weights)

        pre_tag = VGroup(T("① Prefill", 30, SKY, BOLD),
                         T("whole prompt at once · compute-bound", 22, GREY_L),
                         pill("sets time to first token (TTFT)", SKY, 20)
                         ).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        pre_tag.next_to(model, LEFT, buff=0.8).shift(DOWN * 0.1)
        fit(pre_tag, 3.9).to_edge(LEFT, buff=0.5)

        with self.voiceover(
                "Generating text with an LLM happens in two phases. In the first phase, called "
                "prefill, the model reads your entire prompt.") as t:
            self.play(FadeIn(p_lbl), LaggedStart(*[FadeIn(p, shift=DOWN * 0.2) for p in p_tok],
                                                 lag_ratio=0.15), run_time=1.2)
            self.play(FadeIn(model), FadeIn(model_lbl), run_time=0.6)
        with self.voiceover(
                "All the prompt tokens can be processed in parallel, so this phase is limited "
                "mainly by raw compute. It determines the time to first token: how long you "
                "wait before the answer starts.") as t:
            self.send_packets([(p.get_bottom(), model.get_top() + RIGHT * (p.get_x() * 0.5))
                               for p in p_tok], SKY, 0.9)
            self.play(Flash(model.get_top(), color=SKY, flash_radius=0.6), FadeIn(pre_tag),
                      run_time=0.9)

        out_words = ["Sunlight", "scatters", "off", "air", "…"]
        o_tok = VGroup(*[pill(w, GREEN_, 24) for w in out_words]).arrange(RIGHT, buff=0.15)
        o_lbl = T("Output tokens", 22, GREY_L, BOLD)
        bottom = VGroup(o_lbl, o_tok).arrange(RIGHT, buff=0.4).move_to(DOWN * 1.35)
        dec_tag = VGroup(T("② Decode", 30, GREEN_, BOLD),
                         T("one token at a time · memory-bound", 22, GREY_L),
                         pill("sets tokens per second", GREEN_, 20)
                         ).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        dec_tag.to_edge(DOWN, buff=0.35).to_edge(LEFT, buff=0.5)
        with self.voiceover(
                "In the second phase, called decode, the model generates the answer one token "
                "at a time. For every new token, the model's weights have to be read from "
                "memory again, so this phase is limited mainly by memory bandwidth.") as t:
            self.play(FadeIn(weights), FadeIn(w_lbl), FadeIn(o_lbl), run_time=0.6)
            for w in o_tok:
                self.send_packets([(weights.get_left(), model.get_right())], TEAL, 0.35)
                self.play(FadeIn(w, shift=DOWN * 0.2), run_time=0.3)
        with self.voiceover(
                "This phase determines generation speed, measured in tokens per second."):
            self.play(FadeIn(dec_tag), run_time=0.8)
        self.clear_body()

    # ------------------------------------------------------------------
    def roles(self):
        data = [("CPU", CPU_C, "The orchestrator",
                 ["Flexible: runs anything", "Server logic, tokenizing,\nscheduling",
                  "Fallback for small models"]),
                ("Integrated GPU", GPU_C, "The throughput engine",
                 ["Massively parallel math", "Fast prefill and decode", "llama.cpp via Vulkan / ROCm"]),
                ("NPU", NPU_C, "The efficiency engine",
                 ["Purpose-built for AI", "Best performance per watt", "Frees CPU & GPU;\ngreat on battery"])]
        cols = VGroup()
        for name, c, role, pts in data:
            box = RoundedRectangle(corner_radius=0.2, width=4.1, height=4.7, stroke_color=c,
                                   stroke_width=3, fill_color=c, fill_opacity=0.07)
            head = VGroup(T(name, 32, c, BOLD), T(role, 22, WHITE_)).arrange(DOWN, buff=0.1)
            lst = bullet_list(pts, 21, dot_color=c, buff=0.25, max_w=3.6)
            content = VGroup(head, lst).arrange(DOWN, buff=0.4)
            content.move_to(box)
            head.align_to(box.get_top() + DOWN * 0.3, UP)
            lst.next_to(head, DOWN, buff=0.4)
            cols.add(VGroup(box, head, lst))
        cols.arrange(RIGHT, buff=0.3).move_to(DOWN * 0.3)
        says = [
            "Each engine has a natural role. The CPU is the orchestrator. It's flexible and can "
            "run anything: it hosts the server, tokenizes text, schedules work, and can run "
            "small models on its own when no accelerator is available.",
            "The integrated GPU is the throughput engine. Its massive parallelism speeds up both "
            "prefill and decode, and in Lemonade it's typically used through llama.cpp with the "
            "Vulkan or ROCm backend.",
            "The NPU is the efficiency engine. It's purpose-built for AI and offers the best "
            "performance per watt, which keeps the CPU and GPU free for other work and is ideal "
            "when you're running on battery.",
        ]
        for col, s in zip(cols, says):
            with self.voiceover(s) as t:
                self.play(FadeIn(col[0]), FadeIn(col[1], shift=DOWN * 0.2), run_time=0.7)
                for row in col[2]:
                    self.play(FadeIn(row, shift=RIGHT * 0.2), run_time=0.5)
                    self.wait(t(0.12))
        self.clear_body()

    # ------------------------------------------------------------------
    def hybrid(self):
        prompt = card("Prompt", SKY, 2.2, 1.0, size=26)
        npu = card("NPU", NPU_C, 2.8, 1.5, sub="Prefill\n(compute-heavy)", size=30)
        igpu = card("Integrated GPU", GPU_C, 2.8, 1.5, sub="Decode\n(bandwidth-heavy)", size=26)
        out = card("Tokens", GREEN_, 2.2, 1.0, size=26)
        row = VGroup(prompt, npu, igpu, out).arrange(RIGHT, buff=0.7).move_to(UP * 0.6)
        arrs = VGroup(*[arrow(row[i].get_right(), row[i + 1].get_left(), GREY_L)
                        for i in range(3)])
        kv = T("prompt state handed over", 18, GREY_L).next_to(row, DOWN, buff=0.3).set_x(arrs[1].get_x())
        ex = VGroup(T("Example model name:", 22, GREY_L),
                    Text("Llama-3.1-8B-Instruct-Hybrid", font=MONO, font_size=26, color=LEMON)
                    ).arrange(RIGHT, buff=0.3).next_to(row, DOWN, buff=1.0)
        with self.voiceover(
                "On Ryzen AI, AMD also developed a hybrid execution mode that combines engines, "
                "giving each phase to the engine that suits it best.") as t:
            self.play(FadeIn(prompt), FadeIn(npu), FadeIn(igpu), FadeIn(out), run_time=0.9)
        with self.voiceover(
                "The NPU handles the compute-heavy prefill of your prompt. Then the integrated "
                "GPU takes over the decode phase, generating the answer token by token.") as t:
            self.play(GrowArrow(arrs[0]), run_time=0.5)
            self.send_packets([(arrs[0].get_start(), arrs[0].get_end())], SKY, 0.6)
            self.play(Indicate(npu, color=NPU_C), run_time=0.8)
            self.play(GrowArrow(arrs[1]), FadeIn(kv), run_time=0.6)
            self.send_packets([(arrs[1].get_start(), arrs[1].get_end())], LEMON, 0.6)
            self.play(Indicate(igpu, color=GPU_C), run_time=0.8)
            self.play(GrowArrow(arrs[2]), run_time=0.5)
            for _ in range(3):
                self.send_packets([(arrs[2].get_start(), arrs[2].get_end())], GREEN_, 0.35)
        with self.voiceover(
                "You may see model names that end in Hybrid, such as "
                "Llama-3.1-8B-Instruct-Hybrid, which are prepared for this mode."):
            self.play(FadeIn(ex, shift=UP * 0.2), run_time=0.8)
        self.clear_body()

    # ------------------------------------------------------------------
    def decision(self):
        head = T("Which engine should I use?", 34, LEMON, BOLD)
        rows = [("On battery, or a long-running background task", "NPU", NPU_C,
                 "FastFlowLM · Ryzen AI LLM"),
                ("Maximum speed, or a large model", "GPU", GPU_C, "llama.cpp · Vulkan / ROCm"),
                ("No accelerator, or a tiny model", "CPU", CPU_C, "llama.cpp · CPU"),
                ("Speech-to-text  /  images", "GPU · NPU · CPU", TEAL, "whisper.cpp  /  sd.cpp")]
        items = VGroup()
        for need, eng, c, how in rows:
            n = T(need, 24, WHITE_)
            a = Arrow(LEFT * 0.4, RIGHT * 0.4, color=GREY_L, buff=0, stroke_width=3)
            e = pill(eng, c, 22)
            h = T(how, 20, GREY_L)
            items.add(VGroup(n, a, e, h))
        need_w = max(it[0].width for it in items)
        for it in items:
            it[1].next_to(it[0].get_left() + RIGHT * need_w, RIGHT, buff=0.3)
            it[2].next_to(it[1], RIGHT, buff=0.3)
            it[3].next_to(it[2], RIGHT, buff=0.3)
        items.arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        tip = code_block('''
            $ lemonade backends                          # see what's installed
            $ lemonade backends install llamacpp:vulkan  # add a backend
        ''', size=20, title="terminal")
        g = VGroup(head, items, tip).arrange(DOWN, buff=0.5)
        fit(g, 13, 6.0).move_to(DOWN * 0.3)
        with self.voiceover(
                "So how do you choose? On battery, or for a long-running background task, "
                "prefer the NPU. For maximum speed, or a model too large for the NPU, use the "
                "GPU. With no accelerator, or for a tiny model, the CPU works fine. And for "
                "speech or images, pick the engine built for that job.") as t:
            self.play(FadeIn(head), run_time=0.5)
            for it in items:
                self.play(FadeIn(it, shift=RIGHT * 0.2), run_time=0.6)
                self.wait(t(0.13))
        with self.voiceover(
                "Lemonade makes switching easy. A model's recipe and backend decide where it "
                "runs, and the lemonade backends command shows what's installed and lets you "
                "add new ones."):
            self.play(FadeIn(tip, shift=UP * 0.2), run_time=0.8)
