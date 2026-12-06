import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


class Lesson05(NarratedScene):
    LESSON = 5
    SUBTITLE = "Which AMD devices run Lemonade, and what each brings"

    def construct(self):
        self.intro(
            "Lemonade runs on a wide range of hardware, but it's especially optimized for AMD "
            "platforms. In this lesson we'll map out the supported AMD devices and what each "
            "one brings to local AI.")
        self.families()
        self.backend_matrix()
        self.rocm_list()
        self.beyond_amd()
        self.memory_fit()
        self.outro("Let's recap.", [
            ("Ryzen AI processors: CPU + Radeon iGPU + XDNA 2 NPU",
             "Ryzen AI processors combine a CPU, a Radeon integrated GPU and an XDNA 2 NPU."),
            ("Ryzen AI Max: large unified memory for big models",
             "Ryzen AI Max systems add a large unified memory pool for big models."),
            ("Radeon GPUs (RDNA 3 / RDNA 4): Vulkan everywhere, ROCm on listed chips",
             "Radeon GPUs run llama.cpp through Vulkan broadly, and ROCm on the listed chips."),
            ("Any x86-64 CPU works as a fallback; NVIDIA and Apple are supported too",
             "Any x86-64 CPU works as a fallback, and NVIDIA and Apple hardware are supported too."),
            ("Memory capacity usually decides which models you can run",
             "And memory capacity usually decides which models you can run."),
        ])

    # ------------------------------------------------------------------
    def families(self):
        data = [
            ("Ryzen AI processors", "laptops · mini PCs",
             "CPU + Radeon iGPU + XDNA 2 NPU", "e.g. Ryzen AI 300 series", NPU_C),
            ("Ryzen AI Max", "high-end laptops · desktops",
             "Big Radeon iGPU + NPU +\nlarge unified memory", "e.g. Ryzen AI MAX+ 395", LEMON),
            ("Radeon GPUs", "desktop & workstation cards",
             "RDNA 3 and RDNA 4\ndiscrete GPUs", "e.g. RX 7900 XTX, RX 9070 XT", GPU_C),
        ]
        cards = VGroup()
        for title, where, what, ex, c in data:
            box = RoundedRectangle(corner_radius=0.2, width=4.1, height=4.4, stroke_color=c,
                                   stroke_width=3, fill_color=c, fill_opacity=0.07)
            ic = chip("AI" if c == NPU_C else ("MAX" if c == LEMON else "GPU"), c, 0.9)
            content = VGroup(ic, T(title, 30, WHITE_, BOLD), T(where, 20, GREY_),
                             T(what, 22, WHITE_), pill(ex, c, 18)).arrange(DOWN, buff=0.28)
            fit(content, 3.8, 4.1)
            cards.add(VGroup(box, content.move_to(box)))
        cards.arrange(RIGHT, buff=0.35).move_to(DOWN * 0.35)
        says = [
            "The first family is Ryzen AI processors, found in thin and light laptops and mini "
            "PCs. Each one combines a CPU, a Radeon integrated GPU, and an XDNA 2 neural "
            "processing unit on a single chip. The Ryzen AI 300 series is a typical example.",
            "The second is Ryzen AI Max, such as the Ryzen AI MAX+ 395. It pairs a much larger "
            "integrated GPU with an NPU and a big pool of unified memory, which makes it a "
            "favorite for running large models locally.",
            "The third family is Radeon discrete graphics cards, from the RDNA 3 and RDNA 4 "
            "generations, such as the Radeon RX 7900 XTX or RX 9070 XT. These bring high "
            "memory bandwidth and lots of compute for fast generation.",
        ]
        for c, s in zip(cards, says):
            with self.voiceover(s):
                self.play(FadeIn(c, shift=UP * 0.3), run_time=0.9)
        self.clear_body()

    # ------------------------------------------------------------------
    def backend_matrix(self):
        data = [["Hardware", "Lemonade engine / backend", "Notes"],
                ["XDNA 2 NPU", "FastFlowLM  ·  Ryzen AI LLM", "low power, sustained AI"],
                ["XDNA 2 NPU", "whisper.cpp (NPU)", "speech-to-text, Windows"],
                ["Radeon iGPU / dGPU", "llama.cpp · Vulkan", "broad AMD GPU support"],
                ["Radeon iGPU / dGPU", "llama.cpp · ROCm", "tuned for listed GPU chips"],
                ["x86-64 CPU", "llama.cpp · CPU", "works everywhere"]]
        tbl = grid_table(data, [3.3, 4.9, 4.3], row_h=0.72, size=23,
                         head_colors=[LEMON, LEMON, LEMON]).move_to(DOWN * 0.3)
        tint = {1: NPU_C, 2: NPU_C, 3: GPU_C, 4: GPU_C, 5: CPU_C}
        for r, c in tint.items():
            tbl[r][0][1].set_color(c)
        with self.voiceover(
                "Each kind of hardware maps to specific engines and backends. On the NPU, "
                "Lemonade uses FastFlowLM and Ryzen AI LLM for language models, and an NPU "
                "build of whisper.cpp for speech recognition on Windows.") as t:
            self.play(FadeIn(tbl[0]), run_time=0.5)
            self.play(FadeIn(tbl[1], shift=UP * 0.1), run_time=0.7)
            self.wait(t(0.2))
            self.play(FadeIn(tbl[2], shift=UP * 0.1), run_time=0.7)
        with self.voiceover(
                "On Radeon graphics, integrated or discrete, llama.cpp runs through Vulkan, "
                "which works broadly across AMD GPUs, or through ROCm, AMD's compute platform, "
                "which is tuned for a specific list of GPU architectures.") as t:
            self.play(FadeIn(tbl[3], shift=UP * 0.1), run_time=0.7)
            self.wait(t(0.25))
            self.play(FadeIn(tbl[4], shift=UP * 0.1), run_time=0.7)
        with self.voiceover(
                "And any x86-64 CPU can run llama.cpp's CPU backend, which is a dependable "
                "fallback for small models."):
            self.play(FadeIn(tbl[5], shift=UP * 0.1), run_time=0.7)
        self.clear_body()

    # ------------------------------------------------------------------
    def rocm_list(self):
        head = T("GPU architectures listed for Lemonade's ROCm backend", 30, LEMON, BOLD)
        data = [["Target", "Architecture", "Example products"],
                ["gfx1151", "Strix Halo", "Ryzen AI MAX+ Pro 395"],
                ["gfx120X", "RDNA 4", "Radeon AI PRO R9700 · RX 9070 XT / GRE / 9070 · RX 9060 XT"],
                ["gfx110X", "RDNA 3", "Radeon PRO W7900 / W7800 / W7700 · RX 7900 XTX / XT / GRE · "
                                      "RX 7800 XT · RX 7700 XT"]]
        tbl = grid_table(data, [1.9, 2.3, 8.6], row_h=0.8, size=21)
        g = VGroup(head, tbl).arrange(DOWN, buff=0.5).move_to(UP * 0.2)
        note = T("Not on the list? The Vulkan backend still works on most AMD GPUs.", 24, GREY_L)
        note.next_to(g, DOWN, buff=0.5)
        with self.voiceover(
                "Lemonade's documentation lists the GPU architectures supported by its ROCm "
                "backend. These include Strix Halo, the chip inside Ryzen AI Max, RDNA 4 cards "
                "such as the Radeon AI PRO R9700 and the RX 9000 series, and RDNA 3 cards such "
                "as the RX 7000 series and Radeon PRO W7000 workstation cards.") as t:
            self.play(FadeIn(head), FadeIn(tbl[0]), run_time=0.6)
            for r in tbl[1:]:
                self.play(FadeIn(r, shift=UP * 0.1), run_time=0.6)
                self.wait(t(0.17))
        with self.voiceover(
                "If your GPU isn't on that list, don't worry: the Vulkan backend still runs "
                "on most AMD graphics hardware. Check the documentation for the current list, "
                "as it grows over time."):
            self.play(FadeIn(note, shift=UP * 0.2), run_time=0.7)
        self.clear_body()

    # ------------------------------------------------------------------
    def beyond_amd(self):
        amd = card("AMD Ryzen AI · Radeon", LEMON, 4.6, 1.3, sub="deepest optimization: NPU, ROCm, Vulkan",
                   size=28)
        nv = card("NVIDIA GPUs", GREEN_, 3.6, 1.1, sub="CUDA backend", size=26)
        mac = card("Apple Silicon", GREY_L, 3.6, 1.1, sub="Metal backend", size=26)
        cpu = card("Any x86-64 CPU", CPU_C, 3.6, 1.1, sub="CPU backend", size=26)
        others = VGroup(nv, mac, cpu).arrange(RIGHT, buff=0.35)
        g = VGroup(amd, others).arrange(DOWN, buff=0.7).move_to(DOWN * 0.2)
        with self.voiceover(
                "Lemonade isn't exclusive to AMD. It also supports NVIDIA GPUs through CUDA, "
                "Apple Silicon through Metal, and plain CPUs. But AMD platforms, especially "
                "those with an NPU, get the deepest optimization."):
            self.play(FadeIn(others, shift=UP * 0.2), run_time=1.0)
            self.wait(1.5)
            self.play(FadeIn(amd, scale=0.9), run_time=0.8)
            self.play(Circumscribe(amd, color=LEMON), run_time=1.2)
        self.clear_body()

    # ------------------------------------------------------------------
    def memory_fit(self):
        data = [["Model size (4-bit)", "Weights ≈", "A comfortable fit"],
                ["1–4B parameters", "1–3 GB", "Any Ryzen AI laptop"],
                ["7–8B parameters", "≈ 5 GB", "16 GB+ laptop or 8 GB+ GPU"],
                ["≈ 30B parameters", "≈ 18–20 GB", "24–32 GB GPU or 32 GB+ system"],
                ["≈ 70B parameters", "≈ 40 GB", "Ryzen AI Max with up to 128 GB unified"]]
        tbl = grid_table(data, [3.6, 2.6, 6.4], row_h=0.75, size=23).move_to(UP * 0.1)
        foot = T("Approximate; add memory for context (KV cache) and the OS.", 22, GREY_)
        foot.next_to(tbl, DOWN, buff=0.35)
        with self.voiceover(
                "When choosing hardware, memory is often the deciding factor. Small models of one "
                "to four billion parameters run on any Ryzen AI laptop. Seven or eight billion "
                "parameter models want about five gigabytes at 4-bit precision.") as t:
            self.play(FadeIn(tbl[0]), run_time=0.5)
            self.play(FadeIn(tbl[1], shift=UP * 0.1), run_time=0.6)
            self.wait(t(0.3))
            self.play(FadeIn(tbl[2], shift=UP * 0.1), run_time=0.6)
        with self.voiceover(
                "Around thirty billion parameters, you need a GPU with twenty-four to thirty-two "
                "gigabytes, or plenty of system memory. And seventy billion parameter models are "
                "where Ryzen AI Max shines: with up to 128 gigabytes of unified memory, a large "
                "share of which can be given to the GPU, it can hold models that don't fit on "
                "most discrete cards.") as t:
            self.play(FadeIn(tbl[3], shift=UP * 0.1), run_time=0.6)
            self.wait(t(0.3))
            self.play(FadeIn(tbl[4], shift=UP * 0.1), run_time=0.6)
            self.play(tbl[4][2][0].animate.set_fill(LEMON, opacity=0.2), run_time=0.6)
            self.play(FadeIn(foot), run_time=0.5)
