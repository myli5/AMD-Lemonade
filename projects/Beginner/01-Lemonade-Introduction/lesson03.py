import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


class Lesson03(NarratedScene):
    LESSON = 3
    SUBTITLE = "How Lemonade is built, and how a request flows through it"

    def construct(self):
        self.intro(
            "Now let's open the box. In this lesson we'll look at how Lemonade is built: its "
            "main components, the key concepts it uses, and how a request flows through it.")
        self.layers()
        self.concepts()
        self.lifecycle()
        self.request_flow()
        self.embeddable()
        self.outro("Let's recap the architecture.", [
            ("Clients: web UI & app, the lemonade CLI, and your own apps",
             "Clients include the web UI and desktop app, the lemonade command line tool, "
             "and your own applications."),
            ("lemond: the C++ server with API, model manager and backend manager",
             "lemond is the C++ server at the core, with the API layer, model manager and "
             "backend manager."),
            ("Engines like llama.cpp, FastFlowLM and whisper.cpp do the inference",
             "Engines like llama.cpp, FastFlowLM and whisper.cpp do the actual inference."),
            ("Model → recipe → backend decides where a model runs",
             "The model, its recipe, and the backend decide where a model runs."),
            ("Models are pulled, loaded on demand, and unloaded to free memory",
             "And models are pulled, loaded on demand, and unloaded to free memory."),
        ])

    # ------------------------------------------------------------------
    def layers(self):
        # Row 1: clients
        clients = VGroup(card("Web UI & desktop app", SKY, 3.6, 0.75, size=24),
                         card("lemonade CLI", SKY, 3.6, 0.75, size=24),
                         card("Your apps & tools", SKY, 3.6, 0.75, size=24)
                         ).arrange(RIGHT, buff=0.45).move_to(UP * 2.25)
        # Row 2: server
        srv = RoundedRectangle(corner_radius=0.2, width=12.2, height=1.35, stroke_color=LEMON,
                               stroke_width=3.5, fill_color=LEMON, fill_opacity=0.08)
        srv.move_to(UP * 0.8)
        srv_title = VGroup(T("lemond", 32, LEMON, BOLD), T("server daemon · C++", 18, GREY_L)
                           ).arrange(DOWN, buff=0.08).move_to(srv.get_left() + RIGHT * 1.35)
        inner = VGroup(card("REST API layer", LEMON, 2.85, 0.85, size=22, fill_opacity=0.15),
                       card("Model manager", LEMON, 2.85, 0.85, size=22, fill_opacity=0.15),
                       card("Backend manager", LEMON, 2.85, 0.85, size=22, fill_opacity=0.15)
                       ).arrange(RIGHT, buff=0.2)
        inner.move_to(srv).align_to(srv, RIGHT).shift(LEFT * 0.25)
        server = VGroup(srv, srv_title, inner)
        # Row 3: engines
        names = ["llama.cpp", "FastFlowLM", "Ryzen AI LLM", "whisper.cpp", "sd.cpp", "Kokoro"]
        subs = ["LLMs (GGUF)", "LLMs on NPU", "LLMs on NPU", "speech-to-text", "images",
                "text-to-speech"]
        engines = VGroup(*[card(n, ORANGE_, 1.88, 0.88, sub=s, size=22, sub_size=16)
                           for n, s in zip(names, subs)]).arrange(RIGHT, buff=0.15)
        engines.move_to(DOWN * 0.85)
        # Row 4: hardware
        hw = VGroup(card("CPU", CPU_C, 3.0, 0.7, size=26), card("GPU", GPU_C, 3.0, 0.7, size=26),
                    card("NPU", NPU_C, 3.0, 0.7, size=26)).arrange(RIGHT, buff=1.0)
        hw.move_to(DOWN * 2.6)

        c_arrows = VGroup(*[arrow(c.get_bottom(), [c.get_x(), srv.get_top()[1], 0], SKY, buff=0.06)
                            for c in clients])
        e_arrows = VGroup(*[arrow([e.get_x(), srv.get_bottom()[1], 0], e.get_top(), LEMON, buff=0.06)
                            for e in engines])
        cpu, gpu, npu = hw
        links = {0: [cpu, gpu], 1: [npu], 2: [npu], 3: [cpu, gpu, npu], 4: [cpu, gpu], 5: [cpu]}
        wires = VGroup()
        for i, targets in links.items():
            for h in targets:
                wires.add(Line(engines[i].get_bottom(), h.get_top(),
                               color=h[0].get_stroke_color(), stroke_width=2).set_opacity(0.6))

        with self.voiceover(
                "At the top are the clients. Lemonade ships with a web interface and desktop app "
                "built in React, a command-line tool called lemonade, and of course any "
                "application of your own that speaks one of the supported APIs."):
            self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.3) for c in clients],
                                  lag_ratio=0.4), run_time=1.8)
        with self.voiceover(
                "At the heart is lemond, the Lemonade server daemon, written in C plus plus. It "
                "exposes the REST API, keeps track of which models are downloaded and loaded, "
                "and manages the inference backends.") as t:
            self.play(FadeIn(srv), FadeIn(srv_title), *[GrowArrow(a) for a in c_arrows],
                      run_time=1.0)
            for box in inner:
                self.play(FadeIn(box, scale=0.9), run_time=0.5)
                self.wait(t(0.1))
        with self.voiceover(
                "Below the server are the inference engines that Lemonade orchestrates. "
                "llama.cpp runs GGUF models on CPUs and GPUs. FastFlowLM and Ryzen AI LLM "
                "target the NPU. whisper.cpp handles speech recognition, stable diffusion dot "
                "C P P generates images, and Kokoro produces speech.") as t:
            self.play(*[GrowArrow(a) for a in e_arrows], run_time=0.6)
            for e in engines:
                self.play(FadeIn(e, shift=DOWN * 0.2), run_time=t(0.09))
        with self.voiceover(
                "Finally, each engine runs on the hardware it's suited for: the CPU, the GPU, "
                "or the NPU. Some engines, like whisper.cpp, support several of them."):
            self.play(LaggedStart(*[FadeIn(h, shift=UP * 0.2) for h in hw], lag_ratio=0.3),
                      run_time=1.2)
            self.play(LaggedStart(*[Create(w) for w in wires], lag_ratio=0.12), run_time=2.0)
            self.play(Indicate(engines[3], color=ORANGE_), run_time=1.0)
        self.clear_body()

    # ------------------------------------------------------------------
    def concepts(self):
        data = [("Model", "The weights you run", "Qwen3-0.6B-GGUF", SKY),
                ("Recipe", "Which engine runs it", "llamacpp · flm", LEMON),
                ("Backend", "The engine flavor for\nyour hardware", "vulkan · rocm · cpu", CORAL)]
        cards = VGroup()
        for name, desc, ex, c in data:
            box = RoundedRectangle(corner_radius=0.2, width=3.9, height=3.0, stroke_color=c,
                                   stroke_width=3, fill_color=c, fill_opacity=0.08)
            content = VGroup(T(name, 36, c, BOLD), T(desc, 24, WHITE_),
                             pill(ex, GREY_L, 20)).arrange(DOWN, buff=0.35)
            fit(content, 3.6)
            cards.add(VGroup(box, content.move_to(box)))
        cards.arrange(RIGHT, buff=0.55).move_to(DOWN * 0.2)
        arrows_ = VGroup(*[arrow(cards[i].get_right(), cards[i + 1].get_left(), GREY_L, buff=0.05)
                           for i in range(2)])
        with self.voiceover(
                "Three terms come up again and again. A model is the set of weights you want to "
                "run, for example Qwen3-0.6B-GGUF.") as t:
            self.play(FadeIn(cards[0], shift=UP * 0.3), run_time=0.8)
        with self.voiceover(
                "A recipe tells Lemonade which engine runs that model, for example llama c p p "
                "for GGUF files, or F L M for FastFlowLM models on the NPU."):
            self.play(GrowArrow(arrows_[0]), FadeIn(cards[1], shift=UP * 0.3), run_time=0.8)
        with self.voiceover(
                "And a backend is the specific flavor of that engine for your hardware, such as "
                "Vulkan or ROCm for GPUs, or plain CPU."):
            self.play(GrowArrow(arrows_[1]), FadeIn(cards[2], shift=UP * 0.3), run_time=0.8)
        self.clear_body()

    # ------------------------------------------------------------------
    def lifecycle(self):
        steps = [("Pull", "download weights", SKY), ("Load", "into memory", LEMON),
                 ("Infer", "serve requests", GREEN_), ("Unload", "free memory", CORAL)]
        nodes = VGroup()
        for name, sub, c in steps:
            circ = Circle(radius=0.85, stroke_color=c, stroke_width=4, fill_color=c,
                          fill_opacity=0.12)
            lab = VGroup(T(name, 30, WHITE_, BOLD), T(sub, 18, GREY_L)).arrange(DOWN, buff=0.08)
            fit(lab, 1.5)
            nodes.add(VGroup(circ, lab.move_to(circ)))
        nodes.arrange(RIGHT, buff=1.2).move_to(UP * 0.5)
        arrs = VGroup(*[arrow(nodes[i].get_right(), nodes[i + 1].get_left(), GREY_L)
                        for i in range(3)])
        back = CurvedArrow(nodes[3].get_bottom() + DOWN * 0.1, nodes[1].get_bottom() + DOWN * 0.1,
                           angle=-PI / 2.6, color=GREY_L, stroke_width=3)
        note = T("Default: max_loaded_models = 1 (configurable)", 24, GREY_L)
        note.next_to(back, DOWN, buff=0.35)
        with self.voiceover(
                "A model goes through a simple life cycle. First it's pulled, meaning "
                "downloaded to your machine.") as t:
            self.play(FadeIn(nodes[0], scale=0.8), run_time=0.7)
        with self.voiceover(
                "Then it's loaded into memory by the right engine, and it can serve inference "
                "requests."):
            self.play(GrowArrow(arrs[0]), FadeIn(nodes[1], scale=0.8), run_time=0.8)
            self.play(GrowArrow(arrs[1]), FadeIn(nodes[2], scale=0.8), run_time=0.8)
        with self.voiceover(
                "When you're done, or another model needs the memory, it's unloaded, and it can "
                "be loaded again later without downloading it a second time. By default, "
                "Lemonade keeps one model loaded at a time, and you can change that setting."):
            self.play(GrowArrow(arrs[2]), FadeIn(nodes[3], scale=0.8), run_time=0.8)
            self.play(Create(back), run_time=1.0)
            self.play(FadeIn(note, shift=UP * 0.2), run_time=0.6)
        self.clear_body()

    # ------------------------------------------------------------------
    def request_flow(self):
        names = [("Client", SKY), ("REST API", LEMON), ("Model manager", LEMON),
                 ("Engine", ORANGE_), ("Hardware", NPU_C)]
        boxes = VGroup(*[card(n, c, 2.25, 1.0, size=24) for n, c in names]
                       ).arrange(RIGHT, buff=0.42).move_to(UP * 0.9)
        arrs = VGroup(*[arrow(boxes[i].get_right(), boxes[i + 1].get_left(), GREY_L, buff=0.04)
                        for i in range(4)])
        notes = ["POST /chat/completions", "validate request", "load model\nif needed",
                 "run the model", "CPU · GPU · NPU"]
        note_m = VGroup(*[T(n, 18, GREY_L).next_to(b, DOWN, buff=0.25)
                          for n, b in zip(notes, boxes)])
        with self.voiceover(
                "Here's what happens when a chat request arrives. The client sends an HTTP "
                "request to the API layer, which validates it.") as t:
            self.play(FadeIn(boxes), *[GrowArrow(a) for a in arrs], run_time=1.0)
            self.play(FadeIn(note_m[0]), run_time=0.4)
            self.send_packets([(arrs[0].get_start(), arrs[0].get_end())], LEMON, 0.8)
            self.play(FadeIn(note_m[1]), Indicate(boxes[1], color=LEMON), run_time=0.8)
        with self.voiceover(
                "The model manager makes sure the requested model is loaded, loading it on "
                "demand if necessary. The engine then runs the model on the hardware."):
            self.send_packets([(arrs[1].get_start(), arrs[1].get_end())], LEMON, 0.7)
            self.play(FadeIn(note_m[2]), Indicate(boxes[2], color=LEMON), run_time=0.8)
            self.send_packets([(arrs[2].get_start(), arrs[2].get_end())], LEMON, 0.7)
            self.play(FadeIn(note_m[3]), run_time=0.4)
            self.send_packets([(arrs[3].get_start(), arrs[3].get_end())], LEMON, 0.7)
            self.play(FadeIn(note_m[4]), Indicate(boxes[4], color=NPU_C), run_time=0.8)

        out_words = ["Sunlight", "is", "scattered", "by", "air", "molecules", "…"]
        stream = VGroup(*[pill(w, GREEN_, 22) for w in out_words]).arrange(RIGHT, buff=0.15)
        stream.next_to(VGroup(boxes, note_m), DOWN, buff=0.8)
        lbl = T("streamed back to the client, token by token", 22, GREEN_)
        lbl.next_to(stream, DOWN, buff=0.3)
        with self.voiceover(
                "Generated tokens stream back to the client one by one, so the user sees the "
                "answer appear as it's being written.") as t:
            self.send_packets([(boxes[4].get_left(), boxes[0].get_right())], GREEN_, 1.0)
            for w in stream:
                self.play(FadeIn(w, shift=LEFT * 0.2), run_time=0.25)
            self.play(FadeIn(lbl), run_time=0.5)
        self.clear_body()

    # ------------------------------------------------------------------
    def embeddable(self):
        app = RoundedRectangle(corner_radius=0.25, width=7.5, height=3.8, stroke_color=SKY,
                               stroke_width=3, fill_color=SKY, fill_opacity=0.06)
        app_lbl = T("Your application", 28, SKY, BOLD).next_to(app.get_top(), DOWN, buff=0.3)
        ui = card("Your UI & logic", SKY, 3.0, 1.6, size=24)
        emb = VGroup(RoundedRectangle(corner_radius=0.2, width=3.0, height=1.6,
                                      stroke_color=LEMON, stroke_width=3, fill_color=LEMON,
                                      fill_opacity=0.12),
                     VGroup(lemon_icon(0.28), T("Embeddable\nLemonade", 22, WHITE_, BOLD)
                            ).arrange(RIGHT, buff=0.2))
        emb[1].move_to(emb[0])
        inside = VGroup(ui, emb).arrange(RIGHT, buff=0.5).move_to(app).shift(DOWN * 0.3)
        g = VGroup(app, app_lbl, inside).move_to(UP * 0.2)
        cap = T("A portable binary you bundle with your app: no separate install for users",
                24, GREY_L).next_to(g, DOWN, buff=0.45)
        fit(cap, 12.5)
        with self.voiceover(
                "Lemonade also comes in an embeddable flavor: a portable binary that developers "
                "can bundle inside their own application, so end users get local AI features "
                "without installing a separate server."):
            self.play(FadeIn(app), FadeIn(app_lbl), run_time=0.7)
            self.play(FadeIn(ui, shift=RIGHT * 0.2), run_time=0.6)
            self.play(FadeIn(emb, scale=0.8), run_time=0.8)
            self.play(FadeIn(cap), run_time=0.6)
