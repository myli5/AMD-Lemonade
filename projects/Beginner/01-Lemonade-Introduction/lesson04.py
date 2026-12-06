import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *


class Lesson04(NarratedScene):
    LESSON = 4
    SUBTITLE = "Endpoints, requests and responses, from curl and Python"

    def construct(self):
        self.intro(
            "Lemonade Server's main interface is a REST API. In this lesson you'll learn "
            "where it lives, which endpoints it offers, and how to call it from the command "
            "line and from Python.")
        self.base_url()
        self.endpoints()
        self.curl_example()
        self.python_example()
        self.management()
        self.security()
        self.outro("Let's recap the API essentials.", [
            ("Base URL: http://localhost:13305/api/v1 (also /v1)",
             "The base URL is localhost, port 13305, under /api/v1, and the shorter slash v1 "
             "prefix works too."),
            ("OpenAI-compatible: chat, completions, embeddings, audio, images, models",
             "OpenAI-compatible endpoints cover chat, completions, embeddings, audio, images "
             "and model listing."),
            ("Lemonade-specific: pull, load, unload, delete, health, stats, system-info",
             "Lemonade-specific endpoints manage models and report health, stats and system info."),
            ("Use any OpenAI client: just change base_url; stream for responsiveness",
             "You can use any OpenAI client library: just change the base URL, and stream for "
             "responsiveness."),
            ("Set LEMONADE_API_KEY before exposing the server beyond localhost",
             "And set LEMONADE_API_KEY before exposing the server beyond localhost."),
        ])

    # ------------------------------------------------------------------
    def base_url(self):
        parts = [("http://", GREY_L, "protocol"), ("localhost", SKY, "host"),
                 (":13305", LEMON, "port"), ("/api/v1", GREEN_, "API prefix")]
        segs = VGroup(*[Text(p, font=MONO, font_size=54, color=c) for p, c, _ in parts]
                      ).arrange(RIGHT, buff=0.05).move_to(UP * 0.9)
        unders = VGroup()
        for s, (_, c, lab) in zip(segs, parts):
            ln = Line(s.get_corner(DL), s.get_corner(DR), color=c, stroke_width=4)
            ln.shift(DOWN * 0.18)
            t = T(lab, 22, c, BOLD).next_to(ln, DOWN, buff=0.2)
            unders.add(VGroup(ln, t))
        alt = T("The shorter prefix /v1 also works:  http://localhost:13305/v1", 24, GREY_L,
                t2c={"/v1": GREEN_}).next_to(unders, DOWN, buff=0.8)
        with self.voiceover(
                "By default the server listens on localhost, port 13305. API routes live "
                "under /api/v1.") as t:
            self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.2) for s in segs], lag_ratio=0.3),
                      run_time=1.4)
            self.play(LaggedStart(*[FadeIn(u) for u in unders], lag_ratio=0.4), run_time=1.6)
        with self.voiceover(
                "The shorter slash v1 prefix works as well, and you'll see both styles in the "
                "documentation."):
            self.play(FadeIn(alt, shift=UP * 0.2), run_time=0.7)
        self.clear_body()

    # ------------------------------------------------------------------
    def endpoints(self):
        oai = [("POST", "/chat/completions", "chat with an LLM"),
               ("POST", "/completions", "raw text completion"),
               ("POST", "/embeddings", "text → vectors"),
               ("POST", "/responses", "Responses API"),
               ("POST", "/audio/transcriptions", "speech → text"),
               ("POST", "/audio/speech", "text → speech"),
               ("POST", "/images/generations", "text → image"),
               ("GET", "/models", "list models")]
        lem = [("POST", "/pull", "download a model"),
               ("POST", "/load", "load into memory"),
               ("POST", "/unload", "free memory"),
               ("POST", "/delete", "remove from disk"),
               ("GET", "/health", "is the server up?"),
               ("GET", "/stats", "TTFT, tokens per second"),
               ("GET", "/system-info", "hardware & devices")]

        def column(title, rows, c):
            head = T(title, 28, c, BOLD)
            items = VGroup()
            for method, path, desc in rows:
                mc = GREEN_ if method == "GET" else ORANGE_
                m = pill(method, mc, 16)
                m.stretch_to_fit_width(1.0)
                p = Text(path, font=MONO, font_size=22, color=WHITE_)
                d = T(desc, 18, GREY_L)
                items.add(VGroup(m, p, d).arrange(RIGHT, buff=0.22))
            items.arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            return VGroup(head, items).arrange(DOWN, aligned_edge=LEFT, buff=0.35)

        left = column("OpenAI-compatible", oai, SKY)
        right = column("Lemonade-specific", lem, LEMON)
        cols = VGroup(left, right).arrange(RIGHT, buff=0.8, aligned_edge=UP)
        fit(cols, 13.2, 5.7).move_to(DOWN * 0.3)
        sep = Line(UP, DOWN, color=GREY_).set_opacity(0.4)
        sep.stretch_to_fit_height(cols.height).move_to(
            [(left.get_right()[0] + right.get_left()[0]) / 2, cols.get_y(), 0])
        prefix = T("all paths relative to  http://localhost:13305/api/v1", 20, GREY_)
        prefix.next_to(cols, DOWN, buff=0.3)

        with self.voiceover(
                "The endpoints fall into two families. The first follows the OpenAI API. It "
                "covers chat completions, plain text completions, embeddings, the responses "
                "API, audio transcription and speech, image generation, and listing the "
                "available models.") as t:
            self.play(FadeIn(left[0]), FadeIn(prefix), run_time=0.5)
            for r in left[1]:
                self.play(FadeIn(r, shift=RIGHT * 0.2), run_time=t(0.07))
        with self.voiceover(
                "The second family is specific to Lemonade. These endpoints manage models: "
                "pull, load, unload and delete. Others report on the server: health, "
                "performance statistics, and system information about your hardware.") as t:
            self.play(Create(sep), FadeIn(right[0]), run_time=0.5)
            for r in right[1]:
                self.play(FadeIn(r, shift=RIGHT * 0.2), run_time=t(0.08))
        with self.voiceover(
                "Lemonade also offers Anthropic and Ollama compatible routes, so tools built "
                "for those ecosystems can connect too."):
            extra = VGroup(pill("+ Anthropic-compatible", VIOLET, 20),
                           pill("+ Ollama-compatible", TEAL, 20)).arrange(RIGHT, buff=0.3)
            extra.move_to(prefix)
            self.play(FadeOut(prefix), FadeIn(extra, shift=UP * 0.2), run_time=0.8)
        self.clear_body()

    # ------------------------------------------------------------------
    def curl_example(self):
        req = code_block('''
            $ curl http://localhost:13305/api/v1/chat/completions \\
                -H "Content-Type: application/json" \\
                -d '{
                      "model": "Qwen3-0.6B-GGUF",
                      "messages": [
                        {"role": "user", "content": "Why is the sky blue?"}
                      ]
                    }'
        ''', size=22, title="terminal")
        req.move_to(UP * 0.4)
        res = code_block('''
            {
              "object": "chat.completion",
              "model": "Qwen3-0.6B-GGUF",
              "choices": [{
                "message": {"role": "assistant",
                            "content": "Sunlight is scattered by air molecules..."}
              }],
              "usage": {"prompt_tokens": 14, "completion_tokens": 96}
            }
        ''', size=22, title="response")
        res.move_to(DOWN * 0.3)
        with self.voiceover(
                "Here's a chat completion request using curl. We send a POST request with a "
                "JSON body.") as t:
            self.play(FadeIn(req, shift=UP * 0.2), run_time=0.8)
            box = code_line_box(req, 0)
            self.play(Create(box), run_time=0.6)
        with self.voiceover(
                "The body names the model to use, and a list of messages. Each message has a "
                "role, such as user, and its content."):
            box2 = code_line_box(req, 3)
            self.play(ReplacementTransform(box, box2), run_time=0.6)
            self.wait(0.8)
            box3 = code_line_box(req, 5)
            self.play(ReplacementTransform(box2, box3), run_time=0.6)
        with self.voiceover(
                "Lemonade replies with a standard chat completion object: the same shape the "
                "OpenAI API returns. The answer is in choices, message, content, and token "
                "usage is reported too.") as t:
            self.play(FadeOut(req), FadeOut(box3), run_time=0.5)
            self.play(FadeIn(res, shift=UP * 0.2), run_time=0.8)
            b = code_line_box(res, 5, GREEN_)
            self.play(Create(b), run_time=0.6)
            self.wait(t(0.2))
            self.play(Transform(b, code_line_box(res, 7, GREEN_)), run_time=0.6)
        self.clear_body()

    # ------------------------------------------------------------------
    def python_example(self):
        code = code_block('''
            from openai import OpenAI

            client = OpenAI(
                base_url="http://localhost:13305/api/v1",
                api_key="lemonade",  # required by the client, ignored by default
            )

            stream = client.chat.completions.create(
                model="Qwen3-0.6B-GGUF",
                messages=[{"role": "user", "content": "Hello!"}],
                stream=True,
            )
            for chunk in stream:
                print(chunk.choices[0].delta.content or "", end="")
        ''', size=21, title="chat.py")
        code.move_to(DOWN * 0.3)
        with self.voiceover(
                "From Python, you can use the official OpenAI client library. Point its base "
                "URL at your Lemonade server.") as t:
            self.play(FadeIn(code, shift=UP * 0.2), run_time=0.8)
            box = code_line_box(code, 3)
            self.play(Create(box), run_time=0.6)
        with self.voiceover(
                "The client insists on an API key, but by default Lemonade ignores it, so any "
                "placeholder value works."):
            self.play(Transform(box, code_line_box(code, 4)), run_time=0.6)
        with self.voiceover(
                "Then call chat completions as usual. Setting stream to true returns tokens as "
                "they're generated, which makes your application feel much more responsive."):
            self.play(Transform(box, code_line_box(code, 7)), run_time=0.6)
            self.wait(1.0)
            self.play(Transform(box, code_line_box(code, 10)), run_time=0.6)
            self.wait(0.8)
            self.play(Transform(box, code_line_box(code, 13)), run_time=0.6)
        self.clear_body()

    # ------------------------------------------------------------------
    def management(self):
        code = code_block('''
            $ curl http://localhost:13305/api/v1/health      # is the server up?
            $ curl http://localhost:13305/api/v1/models      # which models are available?
            $ curl http://localhost:13305/api/v1/stats       # speed of the last request
            $ curl http://localhost:13305/api/v1/system-info  # CPU, GPU and NPU details
        ''', size=22, title="terminal")
        code.move_to(UP * 0.6)
        stats = VGroup(card("Time to first token", TEAL, 4.2, 1.1, sub="how quickly output starts",
                            size=24),
                       card("Tokens per second", LEMON, 4.2, 1.1, sub="how fast output flows",
                            size=24)).arrange(RIGHT, buff=0.5).next_to(code, DOWN, buff=0.55)
        with self.voiceover(
                "The Lemonade-specific endpoints let you check on the server from scripts and "
                "monitoring tools. Health tells you whether it's running, and models lists "
                "what's available.") as t:
            self.play(FadeIn(code, shift=UP * 0.2), run_time=0.8)
            b = code_line_box(code, 0)
            self.play(Create(b), run_time=0.5)
            self.play(Transform(b, code_line_box(code, 1)), run_time=0.5)
        with self.voiceover(
                "Stats reports performance of the most recent request, such as time to first "
                "token and tokens per second, and system info describes your hardware."):
            self.play(Transform(b, code_line_box(code, 2)), run_time=0.5)
            self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.2) for s in stats], lag_ratio=0.5),
                      run_time=1.2)
            self.play(Transform(b, code_line_box(code, 3)), run_time=0.5)
        self.clear_body()

    # ------------------------------------------------------------------
    def security(self):
        lk = lock_icon(LEMON, 1.6).move_to(LEFT * 4.5 + UP * 0.3)
        lines = VGroup(
            T("By default the server listens on localhost only.", 28, WHITE_),
            T("Before exposing it to a network, set an API key:", 28, WHITE_),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        env = code_block('''
            LEMONADE_API_KEY=<your-secret>          # on the server
            Authorization: Bearer <your-secret>     # sent by every client
        ''', size=22, title="security")
        right = VGroup(lines, env).arrange(DOWN, aligned_edge=LEFT, buff=0.5)
        fit(right, 8.4).next_to(lk, RIGHT, buff=0.9)
        with self.voiceover(
                "Finally, security. Out of the box, the server listens only on localhost, so "
                "other machines can't reach it."):
            self.play(FadeIn(lk, scale=0.8), run_time=0.7)
            self.play(FadeIn(lines[0]), run_time=0.6)
        with self.voiceover(
                "If you expose it more widely, set the LEMONADE_API_KEY environment variable. "
                "Clients must then send that key as a bearer token in the Authorization "
                "header."):
            self.play(FadeIn(lines[1]), run_time=0.6)
            self.play(FadeIn(env, shift=UP * 0.2), run_time=0.8)
            self.play(Circumscribe(env, color=LEMON), run_time=1.2)
