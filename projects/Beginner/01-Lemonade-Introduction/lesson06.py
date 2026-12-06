import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


def unit_grid(rows, cols, size, color, buff=0.06, fill=0.35):
    g = VGroup(*[Square(size, stroke_color=color, stroke_width=1.5, fill_color=color,
                        fill_opacity=fill) for _ in range(rows * cols)])
    return g.arrange_in_grid(rows, cols, buff=buff)


class Lesson06(NarratedScene):
    LESSON = 6
    SUBTITLE = "Three compute engines on one chip, sharing one pool of memory"

    def construct(self):
        self.intro(
            "Ryzen AI processors are what make the AI PC possible. In this lesson we'll look "
            "inside one: three different compute engines on a single chip, all sharing a "
            "common pool of memory.")
        self.soc()
        self.xdna()
        self.efficiency()
        self.family_table()
        self.outro("Let's recap.", [
            ("CPU (Zen 5): general-purpose work and orchestration",
             "The Zen 5 CPU handles general-purpose work and orchestration."),
            ("iGPU (RDNA 3.5): massively parallel math",
             "The RDNA 3.5 integrated GPU provides massively parallel math."),
            ("NPU (XDNA 2): dedicated AI engine, ~50 TOPS at low power",
             "The XDNA 2 NPU is a dedicated AI engine delivering around fifty TOPS at low power."),
            ("Unified memory: all three share the same system RAM",
             "And all three engines share the same unified system memory."),
        ])

    # ------------------------------------------------------------------
    def soc(self):
        chip_box = RoundedRectangle(corner_radius=0.3, width=11.6, height=4.3, stroke_color=GREY_L,
                                    stroke_width=3, fill_color=PANEL, fill_opacity=1)
        chip_box.move_to(UP * 0.25)
        chip_lbl = T("Ryzen AI processor · one chip (SoC)", 20, GREY_L, BOLD)
        chip_lbl.next_to(chip_box.get_top(), DOWN, buff=0.2)

        def block(title, sub, color, grid):
            box = RoundedRectangle(corner_radius=0.18, width=3.4, height=2.5, stroke_color=color,
                                   stroke_width=3, fill_color=color, fill_opacity=0.1)
            head = VGroup(T(title, 26, color, BOLD), T(sub, 18, GREY_L)).arrange(DOWN, buff=0.05)
            content = VGroup(head, grid).arrange(DOWN, buff=0.2).move_to(box)
            return VGroup(box, content)

        cpu = block("CPU", "Zen 5 cores", CPU_C, unit_grid(2, 4, 0.42, CPU_C, 0.1))
        gpu = block("Integrated GPU", "Radeon · RDNA 3.5", GPU_C, unit_grid(4, 8, 0.17, GPU_C, 0.05))
        npu = block("NPU", "XDNA 2 · AI Engine tiles", NPU_C, unit_grid(4, 6, 0.2, NPU_C, 0.06))
        blocks = VGroup(cpu, gpu, npu).arrange(RIGHT, buff=0.3)
        blocks.move_to(chip_box).shift(UP * 0.15)
        mc = RoundedRectangle(corner_radius=0.12, width=10.8, height=0.5, stroke_color=TEAL,
                              stroke_width=2, fill_color=TEAL, fill_opacity=0.15)
        mc.next_to(blocks, DOWN, buff=0.25)
        mc_lbl = T("shared memory controller & fabric", 18, TEAL, BOLD).move_to(mc)
        ram = RoundedRectangle(corner_radius=0.12, width=10.8, height=0.55, stroke_color=LEMON,
                               stroke_width=2.5, fill_color=LEMON, fill_opacity=0.15)
        ram.next_to(chip_box, DOWN, buff=0.35)
        ram_lbl = T("Unified system memory (LPDDR5X)", 20, LEMON, BOLD).move_to(ram)
        links = VGroup(*[Line([x, mc.get_bottom()[1], 0], [x, ram.get_top()[1], 0], color=LEMON,
                              stroke_width=3) for x in np.linspace(-4, 4, 5)])
        b_links = VGroup(*[Line(b.get_bottom(), [b.get_x(), mc.get_top()[1], 0], color=TEAL,
                                stroke_width=3) for b in blocks])

        with self.voiceover(
                "Here's a simplified view of a Ryzen AI processor. It's a system on a chip, "
                "with several different engines packaged together."):
            self.play(FadeIn(chip_box), FadeIn(chip_lbl), run_time=0.9)
        with self.voiceover(
                "The first engine is the CPU, built on Zen 5 cores. It handles general-purpose "
                "work: the operating system, your applications, and the logic that "
                "orchestrates AI workloads.") as t:
            self.play(FadeIn(cpu[0]), FadeIn(cpu[1][0]), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(s, scale=0.5) for s in cpu[1][1]], lag_ratio=0.1),
                      run_time=1.2)
        with self.voiceover(
                "The second is the integrated Radeon GPU, based on the RDNA 3.5 architecture. "
                "Its compute units execute thousands of operations in parallel, which suits the "
                "matrix math at the heart of neural networks.") as t:
            self.play(FadeIn(gpu[0]), FadeIn(gpu[1][0]), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(s, scale=0.5) for s in gpu[1][1]], lag_ratio=0.02),
                      run_time=1.2)
            self.play(gpu[1][1].animate.set_fill(GPU_C, 0.9), run_time=0.4)
            self.play(gpu[1][1].animate.set_fill(GPU_C, 0.35), run_time=0.4)
        with self.voiceover(
                "The third is the NPU, the neural processing unit, based on AMD's XDNA 2 "
                "architecture. It's built specifically for AI, delivering around fifty TOPS, "
                "that's trillions of operations per second, at very low power.") as t:
            self.play(FadeIn(npu[0]), FadeIn(npu[1][0]), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(s, scale=0.5) for s in npu[1][1]], lag_ratio=0.04),
                      run_time=1.2)
            tops = pill("≈ 50 TOPS", NPU_C, 22).next_to(npu, UP, buff=-0.05).shift(RIGHT * 0.9)
            self.play(FadeIn(tops, scale=0.8), run_time=0.5)
        with self.voiceover(
                "All three engines share the same system memory through a common memory "
                "controller. With this unified memory, data doesn't have to be copied across a "
                "slow bus between separate devices, and every engine can reach the model "
                "weights directly.") as t:
            self.play(FadeIn(mc), FadeIn(mc_lbl), *[Create(l) for l in b_links], run_time=0.9)
            self.play(FadeIn(ram), FadeIn(ram_lbl), *[Create(l) for l in links], run_time=0.9)
            for _ in range(2):
                self.send_packets([(ram.get_top() + RIGHT * x, b.get_bottom())
                                   for x, b in zip((-3.6, 0, 3.6), blocks)], LEMON, 0.9)
        self.clear_body()

    # ------------------------------------------------------------------
    def xdna(self):
        rows, cols = 4, 8
        tiles = VGroup()
        for _ in range(rows * cols):
            sq = RoundedRectangle(corner_radius=0.06, width=1.05, height=0.8, stroke_color=NPU_C,
                                  stroke_width=2, fill_color=NPU_C, fill_opacity=0.1)
            core = Square(0.3, stroke_width=0, fill_color=NPU_C, fill_opacity=0.7)
            mem = Rectangle(width=0.32, height=0.3, stroke_width=0, fill_color=TEAL,
                            fill_opacity=0.6)
            VGroup(core, mem).arrange(RIGHT, buff=0.12).move_to(sq)
            tiles.add(VGroup(sq, core, mem))
        tiles.arrange_in_grid(rows, cols, buff=0.22).move_to(DOWN * 0.3)
        legend = VGroup(
            VGroup(Square(0.25, stroke_width=0, fill_color=NPU_C, fill_opacity=0.8),
                   T("compute (vector / matrix)", 20, GREY_L)).arrange(RIGHT, buff=0.15),
            VGroup(Rectangle(width=0.25, height=0.25, stroke_width=0, fill_color=TEAL,
                             fill_opacity=0.8),
                   T("local memory", 20, GREY_L)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.6).next_to(tiles, DOWN, buff=0.4)
        head = T("Inside XDNA 2: a spatial dataflow array", 30, NPU_C, BOLD)
        head.next_to(tiles, UP, buff=0.35)
        with self.voiceover(
                "Let's zoom into the NPU. XDNA 2 uses a spatial dataflow design: an array of "
                "AI Engine tiles, each with its own compute units and local memory.") as t:
            self.play(FadeIn(head), run_time=0.5)
            self.play(LaggedStart(*[FadeIn(tl, scale=0.6) for tl in tiles], lag_ratio=0.03),
                      run_time=1.8)
            self.play(FadeIn(legend), run_time=0.5)
        with self.voiceover(
                "The tiles are connected by a programmable interconnect. Instead of fetching "
                "every value from main memory, data streams from tile to tile, each one doing "
                "part of the work. That's why the NPU achieves so much throughput per watt.") as t:
            grid = [[tiles[r * cols + c] for c in range(cols)] for r in range(rows)]
            for _ in range(2):
                for c in range(cols):
                    col = VGroup(*[grid[r][c][0] for r in range(rows)])
                    self.play(col.animate.set_fill(NPU_C, 0.55), run_time=0.12)
                    self.play(col.animate.set_fill(NPU_C, 0.1), run_time=0.08)
            pairs = []
            for r in range(rows):
                pairs.append((grid[r][0].get_left(), grid[r][-1].get_right()))
            self.send_packets(pairs, LEMON, 1.4, radius=0.07)
        self.clear_body()

    # ------------------------------------------------------------------
    def efficiency(self):
        axis = Line(LEFT * 3.5, RIGHT * 3.5, color=GREY_).shift(DOWN * 2.0)
        vals = [("CPU", CPU_C, 1.0), ("iGPU", GPU_C, 2.0), ("NPU", NPU_C, 3.6)]
        bars = VGroup()
        for i, (name, c, h) in enumerate(vals):
            b = Rectangle(width=1.4, height=h, stroke_width=0, fill_color=c, fill_opacity=0.85)
            b.next_to(axis, UP, buff=0).set_x(-2.3 + i * 2.3)
            lab = T(name, 26, WHITE_, BOLD).next_to(b, DOWN, buff=0.15).set_y(axis.get_y() - 0.35)
            bars.add(VGroup(b, lab))
        title = T("AI performance per watt", 30, WHITE_, BOLD).next_to(axis, UP, buff=4.3)
        note = T("illustrative, not measured data", 20, GREY_).next_to(title, DOWN, buff=0.1)
        with self.voiceover(
                "The practical upshot: for sustained AI workloads, the NPU can deliver strong "
                "performance while drawing much less power than the CPU or GPU. This chart is "
                "illustrative rather than measured, but the pattern holds: that means better "
                "battery life, and a cooler, quieter laptop, while the CPU and GPU stay free for "
                "other work.") as t:
            self.play(FadeIn(title), FadeIn(note), Create(axis), run_time=0.7)
            for b in bars:
                self.play(GrowFromEdge(b[0], DOWN), FadeIn(b[1]), run_time=0.8)
            self.play(Indicate(bars[2], color=NPU_C), run_time=1.0)
        self.clear_body()

    # ------------------------------------------------------------------
    def family_table(self):
        data = [["", "Ryzen AI 300 series", "Ryzen AI Max series"],
                ["Codename", "Strix Point", "Strix Halo"],
                ["CPU", "up to 12 Zen 5 cores", "up to 16 Zen 5 cores"],
                ["iGPU", "Radeon 890M · up to 16 CUs", "Radeon 8060S · up to 40 CUs"],
                ["NPU", "XDNA 2 · 50+ TOPS", "XDNA 2 · 50 TOPS"],
                ["Memory", "shared LPDDR5X", "up to 128 GB unified LPDDR5X"],
                ["Sweet spot", "efficient AI on thin laptops", "large models, big iGPU"]]
        tbl = grid_table(data, [2.6, 4.9, 4.9], row_h=0.66, size=23,
                         head_colors=[LEMON, NPU_C, LEMON]).move_to(DOWN * 0.3)
        with self.voiceover(
                "Two members of the family are especially relevant. The Ryzen AI 300 series, "
                "code-named Strix Point, offers up to twelve Zen 5 cores, a Radeon 890M "
                "graphics with up to sixteen compute units, and an NPU rated at fifty TOPS or "
                "more.") as t:
            self.play(FadeIn(tbl[0]), run_time=0.5)
            for r in tbl[1:5]:
                self.play(FadeIn(r[0]), FadeIn(r[1]), run_time=t(0.1))
        with self.voiceover(
                "The Ryzen AI Max series, code-named Strix Halo, scales up to sixteen cores, a "
                "much larger Radeon 8060S GPU with forty compute units, the same class of NPU, "
                "and up to 128 gigabytes of unified memory. That's what lets it run very large "
                "models locally.") as t:
            for r in tbl[1:5]:
                self.play(FadeIn(r[2]), run_time=t(0.08))
            for r in tbl[5:]:
                self.play(FadeIn(r, shift=UP * 0.1), run_time=t(0.08))
            self.play(tbl[5][2][0].animate.set_fill(LEMON, opacity=0.2), run_time=0.6)
