"""Module 1 in about three minutes: a standalone overview video.

It is not built from the lesson renders: it is its own scene with a condensed script
that covers the whole module once. Build it with

    python build.py --short          # → output/Module1_Full_Course_Short.mp4 (+ .srt)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


class Module1Short(NarratedScene):

    def construct(self):
        self.title_card()
        self.what_it_is()
        self.local_vs_cloud()
        self.architecture()
        self.api()
        self.hardware()
        self.roles()
        self.install()
        self.wrap_up()

    # ------------------------------------------------------------------
    def bar(self, label: str):
        """Small section header (replaces the lesson header used by the full course)."""
        if self.header is not None:
            self.remove(self.header)
        tag = pill(f"MODULE {MODULE_NO}", LEMON, size=18, text_color=BG, fill_opacity=1)
        title = T(label, 26, WHITE_, BOLD)
        grp = VGroup(tag, title).arrange(RIGHT, buff=0.3).to_corner(UL, buff=0.42)
        line = Line(LEFT * 6.7, RIGHT * 6.7, stroke_width=1.5, color=GREY_)
        line.set_opacity(0.4).next_to(grp, DOWN, buff=0.22).set_x(0)
        self.header = VGroup(grp, line)
        self.play(FadeIn(self.header, shift=DOWN * 0.2), run_time=0.5)

    def next_section(self):
        mobs = list(self.mobjects)
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=0.5)
        self.header = None

    # ------------------------------------------------------------------
    def title_card(self):
        icon = lemon_icon(0.75)
        kicker = T(f"MODULE {MODULE_NO}  ·  IN THREE MINUTES", 22, LEMON, BOLD)
        title = fit(T(MODULE_TITLE, 54, WHITE_, BOLD), 12.5)
        line = Line(LEFT * 1.5, RIGHT * 1.5, color=LEMON, stroke_width=4)
        sub = T("What it is · how it works · what it runs on · how to set it up", 26, GREY_L)
        g = VGroup(icon, kicker, title, line, fit(sub, 12)).arrange(DOWN, buff=0.35)
        with self.voiceover(
                "Here is Module one, Introduction to AMD Lemonade Server, in about three minutes."):
            self.play(GrowFromCenter(icon), FadeIn(kicker, shift=UP * 0.2), run_time=0.8)
            self.play(FadeIn(title, shift=UP * 0.3), Create(line), run_time=0.9)
            self.play(FadeIn(sub), run_time=0.6)
        self.next_section()

    # ------------------------------------------------------------------
    def what_it_is(self):
        self.bar("What is Lemonade Server?")
        y0 = DOWN * 0.45
        apps = VGroup(*[card(s, SKY, 3.0, 0.85, size=24) for s in
                        ("Chat interface", "Coding assistant", "Your own app")]
                      ).arrange(DOWN, buff=0.3).move_to(LEFT * 5.0 + y0)
        hw = VGroup(card("CPU", CPU_C, 2.3, 0.85), card("GPU", GPU_C, 2.3, 0.85),
                    card("NPU", NPU_C, 2.3, 0.85)).arrange(DOWN, buff=0.3)
        hw.move_to(RIGHT * 5.3 + y0)
        box = RoundedRectangle(corner_radius=0.25, width=3.2, height=3.2, stroke_color=LEMON,
                               stroke_width=4, fill_color=LEMON, fill_opacity=0.1)
        txt = VGroup(lemon_icon(0.4), T("Lemonade\nServer", 30, WHITE_, BOLD)
                     ).arrange(DOWN, buff=0.2)
        server = VGroup(box, txt.move_to(box)).move_to(y0 + RIGHT * 0.15)
        a_in = VGroup(*[arrow(a.get_right(), [box.get_left()[0], a.get_y(), 0], SKY)
                        for a in apps])
        a_out = VGroup(*[arrow([box.get_right()[0], h.get_y(), 0], h.get_left(),
                               h[0].get_stroke_color()) for h in hw])
        with self.voiceover(
                "Lemonade is an open-source local AI server, sponsored by AMD. It offers "
                "cloud-style AI APIs, but runs on your own PC, free and private."):
            self.play(GrowFromCenter(server), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(a, shift=RIGHT * 0.3) for a in apps],
                                  lag_ratio=0.3), run_time=1.2)
            self.play(LaggedStart(*[FadeIn(h, shift=LEFT * 0.3) for h in hw],
                                  lag_ratio=0.3), run_time=1.2)
        with self.voiceover(
                "Applications send requests to it over a standard web API, and it runs each "
                "model on your CPU, GPU or NPU, for text, embeddings, speech and images."):
            self.play(LaggedStart(*[GrowArrow(a) for a in a_in], lag_ratio=0.2),
                      LaggedStart(*[GrowArrow(a) for a in a_out], lag_ratio=0.2),
                      run_time=1.0)
            self.send_packets([(a.get_start(), a.get_end()) for a in a_in], LEMON, 0.6)
            self.play(Indicate(box, color=LEMON, scale_factor=1.04), run_time=0.4)
            self.send_packets([(a.get_start(), a.get_end()) for a in a_out], LEMON, 0.6)
        self.next_section()

    # ------------------------------------------------------------------
    def local_vs_cloud(self):
        self.bar("Local vs. cloud inference")
        c_icon = cloud(SKY, 0.8)
        l_icon = laptop(LEMON, 1.5)
        cl = bullet_list(["Biggest models, elastic scale", "Pay per token",
                          "Data leaves the device"], 26, dot_color=SKY)
        lo = bullet_list(["Private: data stays on the PC", "Works offline",
                          "No per-token cost"], 26, dot_color=LEMON)
        left = VGroup(c_icon, T("Cloud", 34, SKY, BOLD), cl).arrange(DOWN, buff=0.35)
        right = VGroup(l_icon, T("Local", 34, LEMON, BOLD), lo).arrange(DOWN, buff=0.35)
        cols = VGroup(left, right).arrange(RIGHT, buff=1.6).move_to(DOWN * 0.25)
        div = Line(UP * 2.3, DOWN * 2.6, color=GREY_, stroke_width=1.5).set_opacity(0.5)
        div.move_to(DOWN * 0.25).set_x((left.get_right()[0] + right.get_left()[0]) / 2)
        with self.voiceover(
                "Why local? Cloud inference offers the biggest models and elastic scale, but "
                "you pay per token, and your data leaves the device.") as t:
            self.play(FadeIn(left[:2], shift=UP * 0.2), Create(div), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in cl],
                                  lag_ratio=0.5), run_time=t(0.5))
        with self.voiceover(
                "Local inference is private, works offline, and has no per-token cost. The "
                "limit is memory.") as t:
            self.play(FadeIn(right[:2], shift=UP * 0.2), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in lo],
                                  lag_ratio=0.5), run_time=t(0.45))
        self.next_section()

    # ------------------------------------------------------------------
    def architecture(self):
        self.bar("Architecture")
        clients = VGroup(*[card(s, SKY, 3.1, 0.8, size=22) for s in
                           ("Web UI & desktop app", "lemonade CLI", "Your apps")]
                         ).arrange(RIGHT, buff=0.35).move_to(UP * 1.7)
        core = RoundedRectangle(corner_radius=0.2, width=10.2, height=1.55, stroke_color=LEMON,
                                stroke_width=3, fill_color=LEMON, fill_opacity=0.08)
        core.move_to(DOWN * 0.15)
        core_lbl = T("lemond  ·  C++ server", 22, LEMON, BOLD).next_to(core.get_top(), DOWN, 0.15)
        parts = VGroup(*[pill(s, LEMON, 20) for s in
                         ("API layer", "Model manager", "Backend manager")]
                       ).arrange(RIGHT, buff=0.35).next_to(core_lbl, DOWN, buff=0.2)
        engines = VGroup(*[card(s, c, 2.35, 0.75, size=20) for s, c in
                           (("llama.cpp", CORAL), ("FastFlowLM", VIOLET),
                            ("whisper.cpp", GREEN_), ("sd.cpp", ORANGE_))]
                         ).arrange(RIGHT, buff=0.3).move_to(DOWN * 2.15)
        a1 = arrow(clients.get_bottom(), core.get_top(), SKY, buff=0.08)
        a2 = arrow(core.get_bottom(), engines.get_top(), GREY_L, buff=0.08)
        with self.voiceover(
                "Under the hood there are three layers. Clients, like the web UI, the "
                "lemonade command line, and your own apps, talk to lemond, the C++ server at "
                "the core.") as t:
            self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in clients],
                                  lag_ratio=0.3), run_time=t(0.35))
            self.play(GrowArrow(a1), FadeIn(core), FadeIn(core_lbl), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(p) for p in parts], lag_ratio=0.3), run_time=1.0)
        with self.voiceover(
                "lemond loads models on demand and hands the work to engines like llama.cpp, "
                "FastFlowLM for the NPU, and whisper.cpp.") as t:
            self.play(GrowArrow(a2), run_time=0.5)
            self.play(LaggedStart(*[FadeIn(e, shift=UP * 0.2) for e in engines],
                                  lag_ratio=0.3), run_time=t(0.4))
        self.next_section()

    # ------------------------------------------------------------------
    def api(self):
        self.bar("The REST API")
        url = pill("http://localhost:13305/api/v1", LEMON, 30)
        url.move_to(UP * 1.75)
        code = code_block('''
            from openai import OpenAI

            client = OpenAI(base_url="http://localhost:13305/api/v1",
                            api_key="lemonade")
            reply = client.chat.completions.create(
                model="Qwen3-0.6B-GGUF",
                messages=[{"role": "user", "content": "Hello!"}])
        ''', size=22, title="chat.py")
        code.next_to(url, DOWN, buff=0.45)
        with self.voiceover(
                "The server listens on localhost:13305, under /api/v1. The endpoints are "
                "OpenAI-compatible: chat, completions, embeddings, audio, images, and model "
                "management.") as t:
            self.play(FadeIn(url, shift=DOWN * 0.2), run_time=0.7)
            self.play(FadeIn(code, shift=UP * 0.2), run_time=1.0)
        with self.voiceover(
                "So any OpenAI client library works: just change the base URL. And set an API "
                "key before you expose the server beyond your own machine."):
            self.play(Create(code_line_box(code, 2)), run_time=0.8)
            self.play(Indicate(url, color=LEMON, scale_factor=1.05), run_time=0.8)
        self.next_section()

    # ------------------------------------------------------------------
    def hardware(self):
        self.bar("Supported AMD hardware")
        soc = RoundedRectangle(corner_radius=0.25, width=8.0, height=3.2, stroke_color=GREY_L,
                               stroke_width=3, fill_color=PANEL, fill_opacity=1)
        soc.move_to(UP * 0.35)
        soc_lbl = T("Ryzen AI processor · one chip", 20, GREY_L, BOLD)
        soc_lbl.next_to(soc.get_top(), DOWN, buff=0.18)
        units = VGroup(card("CPU", CPU_C, 2.2, 1.25, sub="Zen 5", size=28),
                       card("iGPU", GPU_C, 2.2, 1.25, sub="RDNA 3.5", size=28),
                       card("NPU", NPU_C, 2.2, 1.25, sub="XDNA 2 · ~50 TOPS", size=28)
                       ).arrange(RIGHT, buff=0.35).move_to(soc).shift(UP * 0.05)
        mem = card("Unified memory · shared by all three", TEAL, 7.2, 0.6, size=20)
        mem.next_to(units, DOWN, buff=0.25)
        others = VGroup(pill("Ryzen AI Max · big unified memory", LEMON, 20),
                        pill("Radeon GPUs · Vulkan / ROCm", CORAL, 20),
                        pill("Any x86-64 CPU", SKY, 20)).arrange(RIGHT, buff=0.3)
        fit(others, 13).next_to(soc, DOWN, buff=0.45)
        with self.voiceover(
                "Lemonade shines on AMD Ryzen AI processors, which put three engines on one "
                "chip: a Zen 5 CPU, an RDNA 3.5 integrated GPU, and an XDNA 2 NPU with around "
                "fifty TOPS, all sharing the same unified memory.") as t:
            self.play(FadeIn(soc), FadeIn(soc_lbl), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(u, scale=0.9) for u in units], lag_ratio=0.4),
                      run_time=t(0.45))
            self.play(FadeIn(mem, shift=UP * 0.15), run_time=0.6)
        with self.voiceover(
                "It also runs on Ryzen AI Max, Radeon graphics cards, and any x86-64 CPU. "
                "In practice, memory decides which models you can run.") as t:
            self.play(LaggedStart(*[FadeIn(o, shift=UP * 0.2) for o in others],
                                  lag_ratio=0.4), run_time=t(0.5))
        self.next_section()

    # ------------------------------------------------------------------
    def roles(self):
        self.bar("CPU, iGPU and NPU roles")
        pre = card("Prefill", NPU_C, 5.2, 1.6, sub="reads the whole prompt in parallel\n"
                   "compute-bound → time to first token", size=32, sub_size=20)
        dec = card("Decode", GPU_C, 5.2, 1.6, sub="writes one token at a time\n"
                   "bandwidth-bound → tokens per second", size=32, sub_size=20)
        row = VGroup(pre, dec).arrange(RIGHT, buff=0.9).move_to(UP * 0.75)
        a = arrow(pre.get_right(), dec.get_left(), GREY_L)
        hyb = VGroup(pill("NPU", NPU_C, 24), T("prefill", 24, GREY_L), T("+", 28, WHITE_),
                     pill("iGPU", GPU_C, 24), T("decode", 24, GREY_L)).arrange(RIGHT, buff=0.25)
        hyb_lbl = T("Hybrid mode", 26, LEMON, BOLD)
        hyb_g = VGroup(hyb_lbl, hyb).arrange(DOWN, buff=0.3).next_to(row, DOWN, buff=0.7)
        cpu = T("The CPU orchestrates and is the universal fallback.", 22, GREY_L)
        cpu.next_to(hyb_g, DOWN, buff=0.4)
        with self.voiceover(
                "Running a language model has two phases. Prefill reads the prompt in "
                "parallel and sets the time to first token. Decode writes one token at a time "
                "and is limited by memory bandwidth.") as t:
            self.play(FadeIn(pre, shift=RIGHT * 0.2), run_time=0.7)
            self.wait(t(0.3))
            self.play(GrowArrow(a), FadeIn(dec, shift=LEFT * 0.2), run_time=0.8)
        with self.voiceover(
                "Hybrid mode uses each engine where it's best: the NPU for prefill, the "
                "integrated GPU for decode, while the CPU orchestrates."):
            self.play(FadeIn(hyb_g, shift=UP * 0.2), run_time=0.9)
            self.play(FadeIn(cpu), run_time=0.6)
        self.next_section()

    # ------------------------------------------------------------------
    def install(self):
        self.bar("Install and configure")
        plats = VGroup(*[pill(s, c, 22) for s, c in
                         (("Windows 11 · lemonade.msi", SKY), ("Ubuntu · Debian · Fedora", ORANGE_),
                          ("Docker", TEAL), ("macOS · .pkg", GREY_L))]
                       ).arrange(RIGHT, buff=0.25)
        fit(plats, 13).move_to(UP * 1.75)
        code = code_block('''
            $ lemonade status                  # is the server running?
            $ lemonade pull Qwen3-0.6B-GGUF    # download a small model
            $ lemonade run Qwen3-0.6B-GGUF     # load it and open the chat UI
            $ lemonade config set port=9000    # change a setting
        ''', size=22, title="terminal")
        code.next_to(plats, DOWN, buff=0.5)
        with self.voiceover(
                "Lemonade runs on Windows 11, Linux, Docker and macOS. On Windows, just run "
                "lemonade.msi, and keep your AMD drivers up to date.") as t:
            self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in plats],
                                  lag_ratio=0.4), run_time=t(0.5))
        with self.voiceover(
                "Then check it with lemonade status, pull a model, and run it to start "
                "chatting. Settings can be changed with lemonade config set, the config.json "
                "file, or environment variables.") as t:
            self.play(FadeIn(code, shift=UP * 0.2), run_time=0.7)
            for i, frac in ((0, 0.12), (1, 0.12), (2, 0.15), (3, 0.3)):
                box = code_line_box(code, i)
                self.play(Create(box), run_time=0.4)
                self.wait(t(frac))
                self.play(FadeOut(box), run_time=0.3)
        self.next_section()

    # ------------------------------------------------------------------
    def wrap_up(self):
        head = T("Module 1 at a glance", 40, LEMON, BOLD)
        items = bullet_list([
            "A free, private, open-source local AI server",
            "Cloud-style APIs on localhost:13305",
            "Runs models on your CPU, GPU and NPU",
            "Ryzen AI: NPU prefill + iGPU decode",
            "Install, pull a model, and start building",
        ], 28, buff=0.36)
        g = fit(VGroup(head, items).arrange(DOWN, aligned_edge=LEFT, buff=0.5), 12.5, 5.8)
        with self.voiceover(
                "To sum up: a free, private AI server with cloud-style APIs, running on your "
                "CPU, GPU and NPU. Install it, pull a model, and start building. Thanks for "
                "watching!") as t:
            self.play(FadeIn(head, shift=RIGHT * 0.2), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.3) for r in items],
                                  lag_ratio=0.5), run_time=t(0.7))
        self.play(FadeOut(g), run_time=0.7)
        icon = lemon_icon(0.6)
        self.play(GrowFromCenter(icon), run_time=0.6)
        self.wait(0.6)
        self.play(FadeOut(icon), run_time=0.5)
