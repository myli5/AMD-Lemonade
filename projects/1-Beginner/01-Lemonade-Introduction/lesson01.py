import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


class Lesson01(NarratedScene):
    LESSON = 1
    SUBTITLE = "What Lemonade Server is, and why it matters"

    def construct(self):
        self.intro(
            "Welcome to Module one: Introduction to AMD Lemonade Server. "
            "In this first lesson, we'll answer a simple question: what is Lemonade Server, "
            "and why would you want to use it?")
        self.definition()
        self.big_picture()
        self.capabilities()
        self.audience()
        self.roadmap()
        self.outro("Let's recap the key ideas from this lesson.", [
            ("Lemonade is an open-source local AI server: free and private",
             "Lemonade is an open-source local AI server. It's free, and your data stays private."),
            ("Apps talk to it through standard, cloud-style APIs",
             "Applications talk to it through standard APIs, the same style used by cloud services."),
            ("It runs optimized engines on your CPU, GPU and NPU",
             "Behind that API, it runs optimized inference engines on your CPU, GPU and NPU."),
            ("One server for text, speech, images and more",
             "And one server can handle text, speech, images and more."),
        ])

    # ------------------------------------------------------------------
    def definition(self):
        quote = T("“The local AI server that gives you the same capabilities\n"
                  "as cloud APIs, except 100% free and private.”", 34, WHITE_)
        box = SurroundingRectangle(quote, buff=0.45, corner_radius=0.2, color=LEMON,
                                   fill_color=PANEL, fill_opacity=1)
        src = T("— Lemonade project README", 22, GREY_).next_to(box, DOWN, aligned_edge=RIGHT)
        icon = lemon_icon(0.4).next_to(box, UP, buff=0.3)
        q = VGroup(icon, box, quote, src).move_to(UP * 0.7)
        with self.voiceover(
                "Lemonade is an open-source local AI server. In the project's own words, it is "
                "the local AI server that gives you the same capabilities as cloud APIs, except "
                "one hundred percent free and private."):
            self.play(GrowFromCenter(icon), FadeIn(box), run_time=0.8)
            self.play(FadeIn(quote, shift=UP * 0.2), run_time=1.2)
            self.play(FadeIn(src), run_time=0.5)

        chips = VGroup(pill("Open source · Apache 2.0", TEAL, 24),
                       pill("Sponsored by AMD", CORAL, 24),
                       pill("Runs on your own PC", LEMON, 24)).arrange(RIGHT, buff=0.4)
        chips.next_to(q, DOWN, buff=0.6)
        with self.voiceover(
                "The project is open source under the Apache 2.0 license, it is sponsored by "
                "AMD, and everything runs right on your own computer, using its CPU, its GPU "
                "and, where available, its NPU."):
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.3) for c in chips],
                                  lag_ratio=0.6), run_time=2.4)
        self.clear_body()

    # ------------------------------------------------------------------
    def big_picture(self):
        y0 = DOWN * 0.35
        apps = VGroup(*[card(s, SKY, 3.0, 0.9, size=26) for s in
                        ("Chat interface", "Coding assistant", "Your own app")]
                      ).arrange(DOWN, buff=0.35).move_to(LEFT * 5.0 + y0)
        apps_lbl = T("Applications", 24, GREY_L, BOLD).next_to(apps, UP, buff=0.3)
        hw = VGroup(card("CPU", CPU_C, 2.4, 0.9), card("GPU", GPU_C, 2.4, 0.9),
                    card("NPU", NPU_C, 2.4, 0.9)).arrange(DOWN, buff=0.35)
        hw.move_to(RIGHT * 5.3 + y0)
        hw_lbl = T("Your hardware", 24, GREY_L, BOLD).next_to(hw, UP, buff=0.3)

        srv_box = RoundedRectangle(corner_radius=0.25, width=3.4, height=3.5,
                                   stroke_color=LEMON, stroke_width=4,
                                   fill_color=LEMON, fill_opacity=0.1)
        srv_txt = VGroup(lemon_icon(0.45), T("Lemonade\nServer", 32, WHITE_, BOLD)
                         ).arrange(DOWN, buff=0.25)
        server = VGroup(srv_box, srv_txt.move_to(srv_box)).move_to(y0 + RIGHT * 0.15)

        a_in = VGroup(*[arrow(a.get_right(), [srv_box.get_left()[0], a.get_y(), 0], SKY)
                        for a in apps])
        a_out = VGroup(*[arrow([srv_box.get_right()[0], h.get_y(), 0], h.get_left(),
                               h[0].get_stroke_color()) for h in hw])

        with self.voiceover(
                "Here's the big picture. On one side you have applications: a chat interface, "
                "a coding assistant, or a script you wrote yourself."):
            self.play(FadeIn(apps_lbl),
                      LaggedStart(*[FadeIn(a, shift=RIGHT * 0.3) for a in apps], lag_ratio=0.3),
                      run_time=1.8)
        with self.voiceover(
                "On the other side is your hardware: the CPU, the graphics processor, and, on "
                "Ryzen AI PCs, a neural processing unit, or NPU."):
            self.play(FadeIn(hw_lbl),
                      LaggedStart(*[FadeIn(h, shift=LEFT * 0.3) for h in hw], lag_ratio=0.3),
                      run_time=1.8)
        with self.voiceover(
                "Lemonade Server sits in the middle. Applications send requests to it over a "
                "standard web API, and it works out how to run each model efficiently on the "
                "hardware you have.") as t:
            self.play(GrowFromCenter(server), run_time=0.9)
            self.play(LaggedStart(*[GrowArrow(a) for a in a_in], lag_ratio=0.2),
                      LaggedStart(*[GrowArrow(a) for a in a_out], lag_ratio=0.2), run_time=1.2)
            for _ in range(2):
                self.send_packets([(a.get_start(), a.get_end()) for a in a_in], LEMON, 0.7)
                self.play(Indicate(srv_box, color=LEMON, scale_factor=1.04), run_time=0.5)
                self.send_packets([(a.get_start(), a.get_end()) for a in a_out], LEMON, 0.7)

        api = pill("OpenAI · Anthropic · Ollama-compatible APIs", LEMON, 24)
        api.next_to(VGroup(apps, server, hw), DOWN, buff=0.45)
        with self.voiceover(
                "Because the API follows the same conventions as popular services, including "
                "OpenAI, Anthropic and Ollama style endpoints, many existing tools can talk to "
                "Lemonade with little more than a change of address."):
            self.play(FadeIn(api, shift=UP * 0.2), run_time=0.8)
            self.play(Circumscribe(VGroup(a_in), color=LEMON), run_time=1.5)
            self.send_packets([(a.get_end(), a.get_start()) for a in a_in], GREEN_, 0.9)
        self.clear_body()

    # ------------------------------------------------------------------
    def capabilities(self):
        data = [("Text generation", "Chat & completions with LLMs", LEMON),
                ("Embeddings", "Vectors for search & RAG", TEAL),
                ("Speech-to-text", "Transcribe audio", SKY),
                ("Text-to-speech", "Generate natural voices", GREEN_),
                ("Image generation", "Create and edit images", CORAL),
                ("One interface", "The same API for every model", VIOLET)]
        tiles = VGroup(*[card(a, c, 3.9, 1.35, sub=b, size=28, sub_size=20)
                         for a, b, c in data]).arrange_in_grid(2, 3, buff=(0.35, 0.35))
        tiles.move_to(UP * 0.75)
        with self.voiceover(
                "Lemonade isn't limited to chat. Through one interface it can serve text "
                "generation with large language models, embeddings for search, speech to text, "
                "text to speech, and image generation."):
            self.play(LaggedStart(*[FadeIn(t, scale=0.9) for t in tiles], lag_ratio=0.35),
                      run_time=3.5)

        engines = VGroup(*[pill(s, GREY_L, 22) for s in
                           ("llama.cpp", "FastFlowLM", "whisper.cpp",
                            "stable-diffusion.cpp", "Kokoro")]).arrange(RIGHT, buff=0.25)
        lbl = T("Engines managed for you", 22, GREY_, BOLD)
        eng = VGroup(lbl, engines).arrange(DOWN, buff=0.25).next_to(tiles, DOWN, buff=0.55)
        fit(eng, 13)
        with self.voiceover(
                "Behind the scenes, it manages optimized inference engines, such as llama.cpp "
                "for language models, FastFlowLM for NPUs, whisper.cpp for speech and "
                "stable-diffusion.cpp for images, so you don't have to set up each one by hand."):
            self.play(FadeIn(lbl), run_time=0.5)
            self.play(LaggedStart(*[FadeIn(e, shift=UP * 0.2) for e in engines],
                                  lag_ratio=0.4), run_time=2.5)
        self.clear_body()

    # ------------------------------------------------------------------
    def audience(self):
        data = [("Developers", "Build AI features without\nper-token cloud bills", SKY),
                ("Enthusiasts", "Run open models privately\non your own PC", LEMON),
                ("Organizations", "Keep sensitive data\non the device", TEAL)]
        cols = VGroup()
        for title, desc, c in data:
            ic = person(c, 1.4)
            col = VGroup(ic, T(title, 32, WHITE_, BOLD), T(desc, 24, GREY_L)
                         ).arrange(DOWN, buff=0.3)
            box = SurroundingRectangle(col, buff=0.4, corner_radius=0.2, color=c,
                                       fill_color=c, fill_opacity=0.07)
            box.stretch_to_fit_width(3.9)
            cols.add(VGroup(box, col))
        cols.arrange(RIGHT, buff=0.45).move_to(DOWN * 0.3)
        with self.voiceover(
                "So who is Lemonade for? Developers who want to build AI features without "
                "cloud bills. Enthusiasts who want to run open models privately. And "
                "organizations that need sensitive data to stay on the device."):
            for c in cols:
                self.play(FadeIn(c, shift=UP * 0.3), run_time=0.8)
                self.wait(0.9)
        self.clear_body()

    # ------------------------------------------------------------------
    def roadmap(self):
        items = VGroup()
        for i, name in enumerate(LESSONS, 1):
            num = T(f"{i:02d}", 26, LEMON, BOLD)
            items.add(VGroup(num, T(name, 26, WHITE_)).arrange(RIGHT, buff=0.3))
        left = VGroup(*items[:5]).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        right = VGroup(*items[5:]).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        right.align_to(left, UP)
        cols = VGroup(left, right).arrange(RIGHT, buff=0.9, aligned_edge=UP)
        head = T("Module 1 roadmap", 36, LEMON, BOLD)
        g = fit(VGroup(head, cols).arrange(DOWN, buff=0.5), 13).move_to(DOWN * 0.3)
        here = SurroundingRectangle(items[0], buff=0.12, corner_radius=0.1, color=LEMON)
        with self.voiceover(
                "Here's the roadmap for this module. We'll compare local and cloud inference, "
                "explore Lemonade's architecture and its REST API, look at supported AMD "
                "hardware and the Ryzen AI architecture, understand the roles of the CPU, "
                "integrated GPU and NPU, review operating system requirements, and finally "
                "install and configure Lemonade Server.") as t:
            self.play(FadeIn(head), Create(here), FadeIn(items[0]), run_time=0.8)
            for it in items[1:]:
                self.play(FadeIn(it, shift=RIGHT * 0.2), run_time=t(0.07))
