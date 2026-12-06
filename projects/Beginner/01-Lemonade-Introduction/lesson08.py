import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


class Lesson08(NarratedScene):
    LESSON = 8
    SUBTITLE = "Is your system ready? Platforms, features and prerequisites"

    def construct(self):
        self.intro(
            "Before we install anything, let's make sure your system is ready. In this lesson "
            "we'll cover which operating systems Lemonade supports, which features depend on "
            "the platform, and what software you'll need.")
        self.platforms()
        self.features()
        self.checklist()
        self.check_hw()
        self.outro("Let's recap.", [
            ("Windows 11, major Linux distros, Docker and macOS are supported",
             "Lemonade supports Windows 11, the major Linux distributions, Docker and macOS."),
            ("Some engines are platform-specific: check the support table",
             "Some engines are platform-specific, so check the support table for your setup."),
            ("Keep AMD graphics and NPU drivers current",
             "Keep your AMD graphics and NPU drivers up to date."),
            ("Plan RAM and disk for your models; the server itself needs no Python",
             "Plan memory and disk space for your models. The server itself needs no Python."),
        ])

    # ------------------------------------------------------------------
    def platforms(self):
        data = [("Windows 11", ".msi installer", SKY),
                ("Ubuntu 24.04+", "PPA", ORANGE_),
                ("Debian Trixie+", ".deb package", CORAL),
                ("Fedora 43+", ".rpm package", SKY),
                ("Arch Linux", "extra repository", TEAL),
                ("Snap", "lemonade-server", GREEN_),
                ("Docker", "container image", SKY),
                ("macOS", ".pkg installer", GREY_L)]
        tiles = VGroup(*[card(n, c, 2.95, 1.25, sub=s, size=26, sub_size=19) for n, s, c in data]
                       ).arrange_in_grid(2, 4, buff=(0.3, 0.35)).move_to(DOWN * 0.3)
        with self.voiceover(
                "Lemonade supports Windows 11, which installs from a standard M S I package.") as t:
            self.play(FadeIn(tiles[0], scale=0.9), run_time=0.7)
            self.play(Indicate(tiles[0], color=SKY, scale_factor=1.05), run_time=0.8)
        with self.voiceover(
                "On Linux, there are packages for Ubuntu 24.04 and later through a P P A, for "
                "Debian Trixie and later as a .deb, for Fedora 43 and later as an .rpm, for Arch "
                "Linux in its extra repository, and as a snap.") as t:
            for tl in tiles[1:6]:
                self.play(FadeIn(tl, scale=0.9), run_time=t(0.12))
        with self.voiceover(
                "You can also run it in Docker, and there's a macOS installer package too."):
            for tl in tiles[6:]:
                self.play(FadeIn(tl, scale=0.9), run_time=0.6)
        self.clear_body()

    # ------------------------------------------------------------------
    def features(self):
        data = [["Engine / feature", "Windows", "Linux", "macOS"],
                ["llama.cpp · Vulkan / ROCm / CPU", "✓", "✓", "Metal"],
                ["FastFlowLM (NPU)", "✓", "✓", "—"],
                ["Ryzen AI LLM (NPU)", "✓", "—", "—"],
                ["whisper.cpp on NPU", "✓", "—", "—"],
                ["vLLM (ROCm)", "—", "✓", "—"],
                ["stable-diffusion.cpp", "✓", "✓", "Metal"]]
        tbl = grid_table(data, [5.6, 2.0, 2.0, 2.0], row_h=0.66, size=23).move_to(DOWN * 0.35)
        for row in tbl[1:]:
            for cell in row[1:]:
                txt = cell[1]
                if txt.text == "✓":
                    txt.set_color(GREEN_)
                elif txt.text == "—":
                    txt.set_color(GREY_)
                else:
                    txt.set_color(GREY_L)
        src = T("Summary of the Lemonade README support table: check it for your exact setup.",
                19, GREY_).next_to(tbl, DOWN, buff=0.3)
        with self.voiceover(
                "Most features work on both Windows and Linux. llama.cpp with Vulkan, ROCm or "
                "CPU, FastFlowLM on the NPU, and image generation are all available on both, "
                "and macOS uses Metal versions of several engines.") as t:
            self.play(FadeIn(tbl[0]), FadeIn(src), run_time=0.5)
            for r in (1, 2, 6):
                self.play(FadeIn(tbl[r], shift=UP * 0.1), run_time=t(0.12))
        with self.voiceover(
                "A few engines are platform-specific. Ryzen AI LLM and the NPU build of "
                "whisper.cpp are Windows only, while vLLM with ROCm is Linux only.") as t:
            for r in (3, 4, 5):
                self.play(FadeIn(tbl[r], shift=UP * 0.1), run_time=0.6)
                self.wait(t(0.12))
        self.clear_body()

    # ------------------------------------------------------------------
    def checklist(self):
        items = [
            ("Supported OS, 64-bit", "Windows 11, a recent Linux distro, or macOS"),
            ("Up-to-date AMD graphics driver", "needed for GPU backends (Vulkan / ROCm)"),
            ("AMD NPU driver", "needed for NPU backends on Ryzen AI"),
            ("Enough RAM for your model", "see the rule of thumb from Lesson 2"),
            ("Free disk space", "models are often several GB each"),
            ("Internet for first downloads", "then inference runs fully offline"),
        ]
        rows = VGroup()
        for main, sub in items:
            check = T("✓", 30, GREEN_, BOLD)
            txt = VGroup(T(main, 26, WHITE_, BOLD), T(sub, 20, GREY_L)
                         ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            rows.add(VGroup(check, txt).arrange(RIGHT, buff=0.3, aligned_edge=UP))
        left = VGroup(*rows[:3]).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        right = VGroup(*rows[3:]).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        cols = VGroup(left, right).arrange(RIGHT, buff=1.0, aligned_edge=UP)
        head = T("Pre-install checklist", 34, LEMON, BOLD)
        g = fit(VGroup(head, cols).arrange(DOWN, buff=0.55), 13).move_to(UP * 0.1)
        no_py = pill("No Python required to run the server: clients can use any language",
                     TEAL, 20).next_to(g, DOWN, buff=0.5)
        says = [
            "Here's a quick checklist. First, a supported 64-bit operating system.",
            "Second, an up-to-date AMD graphics driver, which the GPU backends rely on.",
            "Third, on Ryzen AI systems, the AMD NPU driver, which the NPU backends need.",
            "Fourth, enough memory for the models you want to run. Remember the rule of thumb "
            "from lesson two.",
            "Fifth, free disk space, because models are often several gigabytes each.",
            "And finally, an internet connection for the first downloads of models and "
            "backends. After that, inference runs entirely offline.",
        ]
        self.play(FadeIn(head), run_time=0.5)
        for row, s in zip(rows, says):
            with self.voiceover(s, pause=0.2):
                self.play(FadeIn(row, shift=RIGHT * 0.2), run_time=0.6)
        with self.voiceover(
                "Note that the server itself is a native application, so you don't need Python "
                "to run it, and your client applications can be written in any language."):
            self.play(FadeIn(no_py, shift=UP * 0.2), run_time=0.7)
        self.clear_body()

    # ------------------------------------------------------------------
    def check_hw(self):
        win = VGroup(T("Windows", 28, SKY, BOLD),
                     bullet_list(["Task Manager → Performance:\nlists the NPU once its driver is installed",
                                  "Settings → System → About:\nshows your processor model"],
                                 22, dot_color=SKY, buff=0.35, max_w=5.6)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        after = VGroup(T("After installing Lemonade", 28, LEMON, BOLD),
                       code_block('''
                           $ curl http://localhost:13305/api/v1/system-info
                       ''', size=20, title="terminal", max_w=6.4),
                       T("reports the CPU, GPUs and NPU Lemonade can use", 20, GREY_L)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        cols = VGroup(win, after).arrange(RIGHT, buff=0.8, aligned_edge=UP)
        fit(cols, 13).move_to(DOWN * 0.2)
        with self.voiceover(
                "Not sure what your machine has? On Windows, Task Manager's Performance tab "
                "lists the NPU once its driver is installed, and the About page in Settings "
                "shows your exact processor model."):
            self.play(FadeIn(win[0]), run_time=0.4)
            for r in win[1]:
                self.play(FadeIn(r, shift=RIGHT * 0.2), run_time=0.6)
                self.wait(1.2)
        with self.voiceover(
                "And once Lemonade is installed, its system info endpoint reports exactly which "
                "CPU, GPUs and NPU it can use."):
            self.play(FadeIn(after, shift=UP * 0.2), run_time=0.8)
