"""One command: build the story with Lemonade Server, then render the narrated explainer video.

    python main.py                                   # -> demo/embedding_explainer.mp4
    python main.py --query "Bake a chocolate cake"
    python main.py --no-llm --no-tts                 # built-in script, silent (still needs embeddings)
    python main.py --render-only                     # re-render the existing build/story.json
"""

from __future__ import annotations

import argparse
import os
import sys

import build_story
import explainer
import lemonade


def main() -> int:
    ap = argparse.ArgumentParser(description="Lemonade Server embedding explainer")
    ap.add_argument("--query", default=build_story.DEFAULT_QUERY, help="sentence to search for")
    ap.add_argument("--no-llm", action="store_true", help="use built-in narration instead of the LLM")
    ap.add_argument("--no-tts", action="store_true", help="no voice-over, captions only")
    ap.add_argument("--render-only", action="store_true", help="skip the pipeline, re-render build/story.json")
    ap.add_argument("-p", "--preview", action="store_true", help="open the video when done")
    args = ap.parse_args()

    story = build_story.BUILD / "story.json"
    if not args.render_only:
        try:
            status = lemonade.health()
            print(f"Lemonade Server {status.get('version', '?')} at {lemonade.BASE_URL}")
        except lemonade.LemonadeError as e:
            print(f"error: {e}\nStart it with `lemonade-server serve` or set LEMONADE_BASE_URL.", file=sys.stderr)
            return 1
        story = build_story.build(args.query, use_llm=not args.no_llm, use_tts=not args.no_tts)
    elif not story.exists():
        print("error: build/story.json not found; run without --render-only first.", file=sys.stderr)
        return 1

    print("Rendering slides + audio with ffmpeg ...")
    out, _ = explainer.render(story)
    print(f"Done: {out}")
    if args.preview and hasattr(os, "startfile"):
        os.startfile(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
