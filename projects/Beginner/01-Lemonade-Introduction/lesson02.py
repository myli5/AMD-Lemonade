import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


class Lesson02(NarratedScene):
    LESSON = 2
    SUBTITLE = "Two ways to run AI models, and when to use each"

    def construct(self):
        self.intro(
            "In this lesson we compare two ways of running AI models: in the cloud, and "
            "locally, on your own machine. Understanding the trade-offs will help you decide "
            "when Lemonade Server is the right tool for the job.")
        self.flows()
        self.compare()
        self.memory_rule()
        self.not_either_or()
        self.outro("Let's recap.", [
            ("Cloud: biggest models and elastic scale, but pay per token and data leaves the device",
             "Cloud inference offers the biggest models and elastic scale, but you pay per "
             "token and your data leaves the device."),
            ("Local: private, offline-capable, no per-token cost",
             "Local inference is private, works offline, and has no per-token cost."),
            ("Local model size is bounded by memory: params × bytes per weight",
             "Locally, model size is bounded by memory: roughly parameters times bytes per weight."),
            ("Same API style lets you mix both, just switch the base URL",
             "Because Lemonade speaks the same API style, you can mix both by switching the base URL."),
        ])

    # ------------------------------------------------------------------
    def flows(self):
        # --- cloud (top half)
        top_y = 1.25
        lap1 = laptop(GREY_L, 1.5).move_to([-4.6, top_y, 0])
        cl = cloud(SKY, 0.9).move_to([1.2, top_y + 0.2, 0])
        dc = server_rack(GREY_L, 0.75).move_to([4.6, top_y, 0])
        lbl1 = T("Cloud inference", 30, SKY, BOLD).move_to([-4.6, top_y + 1.25, 0])
        net_lbl = T("internet", 20, BG, BOLD).move_to(cl).shift(DOWN * 0.1)
        dc_lbl = T("provider data center", 20, GREY_L).next_to(dc, DOWN, buff=0.15)
        path_out = [lap1.get_right() + RIGHT * 0.1, cl.get_left() + RIGHT * 0.1,
                    cl.get_right() + LEFT * 0.1, dc.get_left() + LEFT * 0.1]
        wire = VGroup(DashedLine(path_out[0], path_out[1], color=GREY_),
                      DashedLine(path_out[2], path_out[3], color=GREY_))

        divider = DashedLine(LEFT * 6.8, RIGHT * 6.8, color=GREY_, dash_length=0.1
                             ).set_opacity(0.4).shift(DOWN * 0.35)

        # --- local (bottom half)
        bot_y = -1.95
        lap2 = laptop(GREY_L, 1.9).move_to([-0.2, bot_y, 0])
        npu = chip("AI", LEMON, 0.55).move_to(lap2[0])
        lbl2 = T("Local inference", 30, LEMON, BOLD).move_to([-4.6, bot_y + 1.25, 0])

        with self.voiceover(
                "With cloud inference, your prompt leaves your device. It travels over the "
                "internet to a provider's data center, the model processes it there, and the "
                "response travels all the way back.") as t:
            self.play(FadeIn(lbl1), FadeIn(lap1), run_time=0.6)
            self.play(FadeIn(cl), FadeIn(net_lbl), Create(wire), FadeIn(dc), FadeIn(dc_lbl),
                      run_time=1.0)
            for _ in range(2):
                self.send_packets([(path_out[0], path_out[1])], LEMON, 0.6)
                self.send_packets([(path_out[2], path_out[3])], LEMON, 0.6)
                self.play(Indicate(dc, color=SKY), run_time=0.4)
                self.send_packets([(path_out[3], path_out[2])], GREEN_, 0.6)
                self.send_packets([(path_out[1], path_out[0])], GREEN_, 0.6)

        cost = VGroup(pill("$ per token", CORAL, 20), pill("needs network", CORAL, 20),
                      pill("data off-device", CORAL, 20)).arrange(RIGHT, buff=0.25)
        cost.next_to(lbl1, RIGHT, buff=0.6)
        with self.voiceover(
                "You usually pay per token, you need a working network connection, and your "
                "data is processed on someone else's servers."):
            self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in cost],
                                  lag_ratio=0.5), run_time=1.6)

        loop = Circle(radius=0.75, color=LEMON, stroke_width=2).move_to(lap2[0])
        loop.set_stroke(opacity=0.5)
        perks = VGroup(pill("no per-token cost", GREEN_, 20), pill("works offline", GREEN_, 20),
                       pill("data stays on device", GREEN_, 20)).arrange(DOWN, buff=0.18,
                                                                         aligned_edge=LEFT)
        perks.next_to(lap2, RIGHT, buff=0.9)
        with self.voiceover(
                "With local inference, the model runs on your own hardware. The prompt never "
                "leaves the device, there is no per-token charge, and it keeps working even "
                "when you are offline.") as t:
            self.play(Create(divider), FadeIn(lbl2), FadeIn(lap2), run_time=0.7)
            self.play(FadeIn(npu), run_time=0.4)
            dot = Dot(color=LEMON).move_to(loop.point_from_proportion(0))
            self.add(dot)
            self.play(MoveAlongPath(dot, loop), run_time=1.2, rate_func=linear)
            self.play(MoveAlongPath(dot, loop), run_time=1.0, rate_func=linear)
            self.remove(dot)
            self.play(LaggedStart(*[FadeIn(p, shift=LEFT * 0.2) for p in perks],
                                  lag_ratio=0.5), run_time=1.5)
        self.clear_body()

    # ------------------------------------------------------------------
    def compare(self):
        data = [["", "Cloud inference", "Local inference (Lemonade)"],
                ["Privacy", "Data sent to a provider", "Data stays on your device"],
                ["Cost", "Pay per token / subscription", "Hardware you own + electricity"],
                ["Connectivity", "Requires internet", "Works offline"],
                ["Latency", "Network round trip + queueing", "Depends only on your hardware"],
                ["Model size", "Largest frontier models", "Limited by your memory"],
                ["Scale", "Elastic, near-unlimited", "One machine's capacity"],
                ["Upkeep", "Managed by provider", "You update models & drivers"]]
        tbl = grid_table(data, [2.4, 4.6, 5.2], row_h=0.6, size=22,
                         head_colors=[LEMON, SKY, LEMON]).move_to(DOWN * 0.3)
        good = GREEN_
        bad = CORAL
        marks = {1: (bad, good), 2: (None, good), 3: (bad, good), 4: (None, good),
                 5: (good, bad), 6: (good, bad), 7: (good, bad)}
        with self.voiceover(
                "Let's compare the two side by side. On privacy, local wins: data stays on "
                "the device. On cost, the cloud is pay as you go, while local is mostly a "
                "one-time hardware investment, plus electricity.") as t:
            self.play(FadeIn(tbl[0]), run_time=0.6)
            for r in (1, 2):
                self.play(FadeIn(tbl[r], shift=UP * 0.1), run_time=0.7)
                self.wait(t(0.2))
        with self.voiceover(
                "The cloud needs a reliable network, while local inference works offline. Cloud "
                "latency includes the network round trip and possible queueing; locally, "
                "response time depends only on your own hardware.") as t:
            for r in (3, 4):
                self.play(FadeIn(tbl[r], shift=UP * 0.1), run_time=0.7)
                self.wait(t(0.25))
        with self.voiceover(
                "On the other hand, the cloud offers the very largest frontier models and "
                "nearly unlimited scale, and the provider handles maintenance. Locally, model "
                "size is limited by your memory and compute, and you keep models and drivers "
                "up to date yourself.") as t:
            for r in (5, 6, 7):
                self.play(FadeIn(tbl[r], shift=UP * 0.1), run_time=0.6)
                self.wait(t(0.15))
        with self.voiceover("Each approach has clear strengths."):
            anims = []
            for r, (c1, c2) in marks.items():
                for col, c in ((1, c1), (2, c2)):
                    if c is not None:
                        anims.append(tbl[r][col][0].animate.set_fill(c, opacity=0.18))
            self.play(LaggedStart(*anims, lag_ratio=0.08), run_time=1.6)
        self.clear_body()

    # ------------------------------------------------------------------
    def memory_rule(self):
        head = T("Rule of thumb: how much memory does a model need?", 32, LEMON, BOLD)
        formula = T("memory  ≈  parameters  ×  bytes per weight   (+ context / KV cache)",
                    30, WHITE_, t2c={"parameters": SKY, "bytes per weight": CORAL,
                                     "(+ context / KV cache)": GREY_L})
        fit(formula, 12.8)
        rows = [("16-bit", 2.0), ("8-bit", 1.0), ("4-bit", 0.5)]
        bars = VGroup()
        scale = 0.38
        for name, b in rows:
            gb = 8 * b
            lab = T(f"8B model @ {name}", 24, GREY_L)
            bar = Rectangle(width=gb * scale, height=0.42, stroke_width=0,
                            fill_color=CORAL if b > 1 else (LEMON if b == 1 else GREEN_),
                            fill_opacity=0.85)
            val = T(f"≈ {gb:g} GB", 24, WHITE_, BOLD)
            bars.add(VGroup(lab, bar, val))
        lab_w = max(r[0].width for r in bars)
        for row in bars:
            row[1].next_to(row[0].get_left() + RIGHT * lab_w, RIGHT, buff=0.35)
            row[2].next_to(row[1], RIGHT, buff=0.25)
        bars.arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        VGroup(head, formula, bars).arrange(DOWN, buff=0.6).move_to(DOWN * 0.2)
        with self.voiceover(
                "Here's a useful rule of thumb for local inference. A model's memory footprint "
                "is roughly its number of parameters, times the bytes used to store each "
                "weight, plus some extra for the context, the so-called KV cache."):
            self.play(FadeIn(head), run_time=0.6)
            self.play(Write(formula), run_time=2.0)
        with self.voiceover(
                "Take an eight billion parameter model. At 16-bit precision the weights need "
                "about sixteen gigabytes. At 8-bit, about eight. Quantized to 4-bit, only about "
                "four gigabytes, which fits comfortably on a modern laptop.") as t:
            for row in bars:
                self.play(FadeIn(row[0]), GrowFromEdge(row[1], LEFT), run_time=0.8)
                self.play(FadeIn(row[2]), run_time=0.3)
                self.wait(t(0.15))
        self.clear_body()

    # ------------------------------------------------------------------
    def not_either_or(self):
        head = T("It's not either-or", 36, LEMON, BOLD).move_to(UP * 2.2)
        cloud_line = code_block('base_url = "https://api.example-cloud.com/v1"',
                                size=26, title="app config")
        local_line = code_block('base_url = "http://localhost:13305/api/v1"',
                                size=26, title="app config")
        local_line.move_to(cloud_line)
        g = VGroup(cloud_line).move_to(UP * 0.4)
        local_line.move_to(g)
        tags = VGroup(pill("everyday · private · high-volume → local", LEMON, 22),
                      pill("hardest, largest-model tasks → cloud", SKY, 22)
                      ).arrange(DOWN, buff=0.25).next_to(g, DOWN, buff=0.7)
        with self.voiceover(
                "In practice, it isn't either-or. Many teams run everyday, privacy-sensitive, "
                "or high-volume tasks locally, and reserve the cloud for the hardest problems "
                "that need the very largest models."):
            self.play(FadeIn(head), run_time=0.5)
            self.play(LaggedStart(*[FadeIn(tg, shift=UP * 0.2) for tg in tags],
                                  lag_ratio=0.6), run_time=1.6)
        with self.voiceover(
                "And because Lemonade speaks the same API dialects as cloud services, switching "
                "an application between them can be as simple as changing its base URL."):
            self.play(FadeIn(cloud_line), run_time=0.6)
            self.wait(1.2)
            self.play(ReplacementTransform(cloud_line, local_line), run_time=1.2)
            self.play(Circumscribe(local_line, color=LEMON), run_time=1.2)
