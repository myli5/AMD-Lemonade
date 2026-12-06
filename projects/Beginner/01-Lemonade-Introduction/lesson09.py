import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


class Lesson09(NarratedScene):
    LESSON = 9
    SUBTITLE = "Install, verify, run your first model, and tune the settings"

    def construct(self):
        self.intro(
            "It's time to get hands-on. In this final lesson of the module, we'll install "
            "Lemonade Server, verify that it's running, download and run a first model, and "
            "adjust its configuration.")
        self.windows_install()
        self.linux_install()
        self.verify()
        self.first_model()
        self.backends()
        self.config()
        self.outro("Let's recap the setup.", [
            ("Windows: run lemonade.msi from the GitHub releases page",
             "On Windows, run lemonade.msi from the project's GitHub releases page."),
            ("Linux & macOS: use your distro's package, snap, Docker or .pkg",
             "On Linux and macOS, use your distribution's package, the snap, Docker, or the "
             ".pkg installer."),
            ("Verify with lemonade status, /health, or the web UI on port 13305",
             "Verify with lemonade status, the health endpoint, or the web UI on port 13305."),
            ("lemonade pull / run / load / list manage models",
             "Use lemonade pull, run, load and list to manage models."),
            ("Configure with lemonade config set, config.json, or LEMONADE_* variables",
             "And configure with lemonade config set, the config.json file, or environment "
             "variables."),
        ])

    # ------------------------------------------------------------------
    def windows_install(self):
        head = T("Windows 11", 34, SKY, BOLD)
        steps = [("1", "Download", "lemonade.msi from\nGitHub releases"),
                 ("2", "Install", "run the installer\nand follow the prompts"),
                 ("3", "Done", "Lemonade starts\nautomatically with Windows")]
        cards = VGroup()
        for n, title, desc in steps:
            box = RoundedRectangle(corner_radius=0.2, width=3.7, height=2.6, stroke_color=SKY,
                                   stroke_width=3, fill_color=SKY, fill_opacity=0.08)
            num = Circle(radius=0.32, stroke_width=0, fill_color=SKY, fill_opacity=1)
            num_t = T(n, 26, BG, BOLD).move_to(num)
            content = VGroup(VGroup(num, num_t), T(title, 28, WHITE_, BOLD), T(desc, 21, GREY_L)
                             ).arrange(DOWN, buff=0.22).move_to(box)
            cards.add(VGroup(box, content))
        cards.arrange(RIGHT, buff=0.6)
        arrs = VGroup(*[arrow(cards[i].get_right(), cards[i + 1].get_left(), GREY_L, buff=0.08)
                        for i in range(2)])
        url = Text("github.com/lemonade-sdk/lemonade/releases", font=MONO, font_size=22,
                   color=LEMON)
        g = VGroup(head, VGroup(cards, arrs), url).arrange(DOWN, buff=0.8).move_to(DOWN * 0.2)
        bar_bg = RoundedRectangle(corner_radius=0.08, width=3.0, height=0.16, stroke_width=0,
                                  fill_color=GREY_, fill_opacity=0.4)
        bar_bg.next_to(cards[1], DOWN, buff=0.25)
        bar = Rectangle(width=0.01, height=0.16, stroke_width=0,
                               fill_color=GREEN_, fill_opacity=1).align_to(bar_bg, LEFT)
        bar.move_to(bar_bg, aligned_edge=LEFT)
        with self.voiceover(
                "On Windows 11, installation takes three steps. First, download the "
                "lemonade.msi installer from the releases page of the project's GitHub "
                "repository.") as t:
            self.play(FadeIn(head), run_time=0.4)
            self.play(FadeIn(cards[0], shift=UP * 0.2), FadeIn(url), run_time=0.8)
        with self.voiceover(
                "Second, run the installer and follow the prompts.") as t:
            self.play(GrowArrow(arrs[0]), FadeIn(cards[1], shift=UP * 0.2), run_time=0.7)
            self.add(bar_bg, bar)
            self.play(bar.animate.stretch_to_fit_width(3.0, about_edge=LEFT), run_time=1.5)
        with self.voiceover(
                "And that's it. After installation, Lemonade Server starts automatically "
                "with the operating system, so it's ready whenever an application needs it."):
            self.play(GrowArrow(arrs[1]), FadeIn(cards[2], shift=UP * 0.2), run_time=0.7)
            self.play(Indicate(cards[2], color=GREEN_, scale_factor=1.04), run_time=0.9)
        self.clear_body()

    # ------------------------------------------------------------------
    def linux_install(self):
        data = [["Platform", "How to install"],
                ["Ubuntu 24.04+", "Lemonade PPA"],
                ["Debian Trixie+", ".deb package"],
                ["Fedora 43+", ".rpm package"],
                ["Arch Linux", "extra/lemonade-server"],
                ["Any distro with snapd", "snap: lemonade-server"],
                ["Containers", "Docker image"],
                ["macOS", ".pkg installer"]]
        tbl = grid_table(data, [3.6, 4.4], row_h=0.56, size=22).move_to(LEFT * 2.6 + DOWN * 0.3)
        doc = VGroup(T("Exact commands for\neach platform:", 24, WHITE_, BOLD),
                     Text("lemonade-server.ai/docs", font=MONO, font_size=22, color=LEMON),
                     T("→ Guide → Install", 20, GREY_L)).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        doc.next_to(tbl, RIGHT, buff=0.7)
        with self.voiceover(
                "On Linux, use the package for your distribution: the P P A on Ubuntu, a .deb "
                "on Debian, an .rpm on Fedora, the extra repository on Arch, or the snap package "
                "on any distribution with snap support. There's also a Docker image, and a "
                ".pkg installer for macOS.") as t:
            self.play(FadeIn(tbl[0]), run_time=0.4)
            for r in tbl[1:]:
                self.play(FadeIn(r, shift=UP * 0.1), run_time=t(0.07))
        with self.voiceover(
                "The installation guide at lemonade-server.ai lists the exact commands for each "
                "platform, so follow it for the current instructions."):
            self.play(FadeIn(doc, shift=LEFT * 0.2), run_time=0.8)
        self.clear_body()

    # ------------------------------------------------------------------
    def verify(self):
        code = code_block('''
            $ lemonade status                               # is the server running?
            $ curl http://localhost:13305/api/v1/health     # ask the API directly
        ''', size=21, title="terminal")
        browser = RoundedRectangle(corner_radius=0.15, width=6.2, height=2.3, stroke_color=GREY_L,
                                   stroke_width=2, fill_color=PANEL, fill_opacity=1)
        bar = RoundedRectangle(corner_radius=0.12, width=5.8, height=0.4, stroke_width=0,
                               fill_color=CODE_BG, fill_opacity=1).move_to(browser.get_top() + DOWN * 0.35)
        addr = Text("http://localhost:13305", font=MONO, font_size=18, color=LEMON).move_to(bar)
        ui = VGroup(lemon_icon(0.3), T("Lemonade web UI:\nchat · model manager", 22, WHITE_)
                    ).arrange(RIGHT, buff=0.3).move_to(browser).shift(DOWN * 0.25)
        web = VGroup(browser, bar, addr, ui)
        g = VGroup(code, web).arrange(DOWN, buff=0.55).move_to(DOWN * 0.3)
        with self.voiceover(
                "Next, verify the server is running. The lemonade status command reports the "
                "server's state.") as t:
            self.play(FadeIn(code, shift=UP * 0.2), run_time=0.7)
            b = code_line_box(code, 0)
            self.play(Create(b), run_time=0.5)
        with self.voiceover(
                "Or ask the API directly by calling the health endpoint with curl."):
            self.play(Transform(b, code_line_box(code, 1)), run_time=0.5)
        with self.voiceover(
                "You can also open localhost, port 13305, in your browser. That brings up "
                "Lemonade's web interface, with a chat window and a model manager."):
            self.play(FadeIn(web, shift=UP * 0.2), run_time=0.8)
            self.play(Circumscribe(addr, color=LEMON), run_time=1.0)
        self.clear_body()

    # ------------------------------------------------------------------
    def first_model(self):
        code = code_block('''
            $ lemonade list                    # models you can download or have downloaded
            $ lemonade pull Qwen3-0.6B-GGUF    # download a small model
            $ lemonade run Qwen3-0.6B-GGUF     # load it and open the chat UI
            $ lemonade load Qwen3-0.6B-GGUF --ctx-size 8192   # load with options
        ''', size=21, title="terminal")
        code.move_to(UP * 0.5)
        progress_bg = RoundedRectangle(corner_radius=0.08, width=6, height=0.22, stroke_width=0,
                                       fill_color=GREY_, fill_opacity=0.35)
        progress_bg.next_to(code, DOWN, buff=0.6)
        progress = Rectangle(width=0.01, height=0.22, stroke_width=0,
                                    fill_color=SKY, fill_opacity=1).move_to(progress_bg, aligned_edge=LEFT)
        p_lbl = T("downloading Qwen3-0.6B-GGUF…", 20, GREY_L).next_to(progress_bg, DOWN, buff=0.2)
        with self.voiceover(
                "Now let's run a first model. lemonade list shows the models you can download, "
                "and the ones already on your machine.") as t:
            self.play(FadeIn(code, shift=UP * 0.2), run_time=0.7)
            b = code_line_box(code, 0)
            self.play(Create(b), run_time=0.5)
        with self.voiceover(
                "lemonade pull downloads a model. Qwen3-0.6B-GGUF is a good first choice: it's "
                "small, so it downloads quickly and runs on almost any machine."):
            self.play(Transform(b, code_line_box(code, 1)), run_time=0.5)
            self.add(progress_bg, progress)
            self.play(FadeIn(p_lbl), run_time=0.3)
            self.play(progress.animate.stretch_to_fit_width(6, about_edge=LEFT), run_time=2.5)
            done = T("downloaded ✓", 20, GREEN_).move_to(p_lbl)
            self.play(ReplacementTransform(p_lbl, done), run_time=0.4)
        with self.voiceover(
                "lemonade run loads the model and opens the chat interface, so you can start "
                "talking to it right away."):
            self.play(Transform(b, code_line_box(code, 2)), run_time=0.5)
        with self.voiceover(
                "And lemonade load loads a model with specific options, such as a larger "
                "context size of eight thousand one hundred ninety-two tokens."):
            self.play(Transform(b, code_line_box(code, 3)), run_time=0.5)
        self.clear_body()

    # ------------------------------------------------------------------
    def backends(self):
        code = code_block('''
            $ lemonade backends                           # installed & available backends
            $ lemonade backends install llamacpp:vulkan   # add the Vulkan backend
        ''', size=22, title="terminal")
        code.move_to(UP * 0.6)
        note = T("Backends are downloaded on demand, so you install only what your hardware uses.",
                 22, GREY_L).next_to(code, DOWN, buff=0.6)
        fit(note, 12.5)
        with self.voiceover(
                "Inference backends are managed the same way. lemonade backends lists what's "
                "installed and available, and lemonade backends install adds one, for example "
                "llama.cpp with Vulkan.") as t:
            self.play(FadeIn(code, shift=UP * 0.2), run_time=0.7)
            b = code_line_box(code, 0)
            self.play(Create(b), run_time=0.5)
            self.wait(t(0.2))
            self.play(Transform(b, code_line_box(code, 1)), run_time=0.5)
        with self.voiceover(
                "Backends are downloaded on demand, so you only install what your hardware "
                "actually uses."):
            self.play(FadeIn(note), run_time=0.6)
        self.clear_body()

    # ------------------------------------------------------------------
    def config(self):
        data = [["Setting", "Default", "Meaning"],
                ["port", "13305", "port the server listens on"],
                ["host", "localhost", "network interface to bind"],
                ["ctx_size", "-1 (auto)", "context window size"],
                ["max_loaded_models", "1", "models kept in memory at once"],
                ["llamacpp.backend", "auto", "vulkan, rocm, cpu, …"],
                ["global_timeout", "600", "request timeout in seconds"]]
        tbl = grid_table(data, [3.4, 2.3, 4.9], row_h=0.55, size=21, first_col_color=LEMON)
        tbl.move_to(UP * 0.5)
        paths = VGroup(
            T("config.json location", 22, WHITE_, BOLD),
            Text(r"Windows  %USERPROFILE%\.config\lemonade\config.json", font=MONO, font_size=18,
                 color=GREY_L),
            Text("Linux    /var/lib/lemonade/config.json", font=MONO, font_size=18, color=GREY_L),
            Text("macOS    ~/.config/lemonade/config.json", font=MONO, font_size=18, color=GREY_L),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).next_to(tbl, DOWN, buff=0.4)
        with self.voiceover(
                "Finally, configuration. Lemonade's settings live in a file called config.json. "
                "The most important ones are the port, which defaults to 13305, and the host, "
                "which defaults to localhost.") as t:
            self.play(FadeIn(tbl[0]), run_time=0.4)
            for r in tbl[1:3]:
                self.play(FadeIn(r, shift=UP * 0.1), run_time=0.5)
            self.play(FadeIn(paths), run_time=0.6)
        with self.voiceover(
                "ctx_size sets the context window, with minus one meaning automatic. "
                "max_loaded_models controls how many models stay in memory at once. "
                "llamacpp.backend picks the GPU or CPU backend, and global_timeout limits how "
                "long a request may take.") as t:
            for r in tbl[3:]:
                self.play(FadeIn(r, shift=UP * 0.1), run_time=0.5)
                self.wait(t(0.1))
        self.clear_body()

        code = code_block('''
            $ lemonade config set port=9000 log_level=debug   # change settings from the CLI

            # environment variables for the CLI and scripts
            LEMONADE_HOST=127.0.0.1
            LEMONADE_PORT=13305
            LEMONADE_API_KEY=<your-secret>
        ''', size=22, title="terminal")
        code.move_to(DOWN * 0.1)
        with self.voiceover(
                "You don't have to edit the file by hand. lemonade config set changes settings "
                "from the command line, for example switching the port to nine thousand and "
                "turning on debug logging.") as t:
            self.play(FadeIn(code, shift=UP * 0.2), run_time=0.7)
            b = code_line_box(code, 0)
            self.play(Create(b), run_time=0.5)
        with self.voiceover(
                "Environment variables such as LEMONADE_HOST, LEMONADE_PORT and "
                "LEMONADE_API_KEY tell the CLI and your scripts where the server is, and how to "
                "authenticate."):
            span = SurroundingRectangle(VGroup(code_line_box(code, 3), code_line_box(code, 5)), buff=0, color=LEMON, stroke_width=2.5)
            self.play(Transform(b, span),
                      run_time=0.6)
