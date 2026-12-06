"""End-to-end narrated demo of AMD Lemonade Server, in English, Spanish and French.

    python build.py --demo            # renders DemoEN, DemoES, DemoFR → output/demo/
    manim -pql demo.py DemoES         # silent preview of one language

Every on-screen label and narration line comes from S[lang]; commands, URLs and
code stay identical in all languages (only comments and sample prompts change).
"""
import sys, pathlib, textwrap as _tw; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from common import *

VOICES = {"en": "en-US-AndrewNeural", "es": "es-MX-JorgeNeural", "fr": "fr-FR-YvesNeural"}

MODEL = "Qwen3-0.6B-GGUF"

RULES = {
    "en": [(r"\bbase_url\b", "base U R L")] + PRONOUNCE,
    "es": [
        (r"Qwen3-0\.6B-GGUF", "Qwen 3, cero punto seis B, G G U F"),
        (r"lemonade\.msi", "lemonade punto M S I"),
        (r"lemonade-server\.ai", "lemonade server punto A I"),
        (r"\b13305\b", "uno, tres, tres, cero, cinco"),
        (r"/api/v1", "barra A P I barra V 1"),
        (r"\bLEMONADE_API_KEY\b", "lemonade API key"),
        (r"\bbase_url\b", "base U R L"),
        (r"\bNPU\b", "N P U"),
        (r"\bJSON\b", "yéison"),
    ],
    "fr": [
        (r"Qwen3-0\.6B-GGUF", "Qwen 3, zéro virgule six B, G G U F"),
        (r"lemonade\.msi", "lemonade point M S I"),
        (r"lemonade-server\.ai", "lemonade server point A I"),
        (r"\b13305\b", "un, trois, trois, zéro, cinq"),
        (r"/api/v1", "slash A P I slash V 1"),
        (r"\bLEMONADE_API_KEY\b", "lemonade API key"),
        (r"\bbase_url\b", "base U R L"),
    ],
}

S = {
    # ------------------------------------------------------------------ English
    "en": dict(
        steps=["Install", "Verify", "Get a model", "Chat", "Call the API", "Build an app",
               "Configure"],
        kicker="END-TO-END DEMO",
        subtitle="From install to your first local AI app",
        lang_tag="English",
        brand="LEMONADE SERVER · DEMO",
        step="STEP",
        n_intro="Welcome to this end-to-end demo of AMD Lemonade Server. In the next few "
                "minutes, we'll go from a fresh install to a working AI application, running "
                "entirely on your own PC.",
        plan="The plan",
        n_road="Here's the plan: install the server, verify that it's running, download a "
               "model, chat with it, call it through the API, build a small app, and finally "
               "tune the configuration.",
        n1a="Step one: install. On Windows 11, go to the releases page of the Lemonade GitHub "
            "repository and download lemonade.msi.",
        n1b="Run the installer and follow the prompts.",
        n1c="When it finishes, Lemonade Server starts in the background, and from now on it "
            "starts automatically with Windows. On Linux and macOS, use your platform's "
            "package instead. The install guide at lemonade-server.ai lists the commands.",
        setup_title="Lemonade Server Setup",
        installing="Installing…",
        install_done="Installation complete ✓",
        toast="Lemonade Server is running",
        linux_note="Linux / macOS: see the install guide",
        n2a="Step two: verify. Open a terminal and run lemonade status. It confirms that the "
            "server is running, on port 13305.",
        n2b="You can also ask the API directly. A request to the health endpoint returns "
            "status OK.",
        running_pill="running · port 13305",
        n3a="Step three: get a model. lemonade pull downloads a model from Lemonade's catalog. "
            "We'll use Qwen3-0.6B-GGUF. It's small, so it downloads quickly and runs on almost "
            "any PC.",
        n3b="Then lemonade run loads the model and opens the chat interface in your browser.",
        downloading=f"downloading {MODEL}…",
        downloaded="downloaded ✓",
        loaded="loaded · chat UI opened ✓",
        n4a="Step four: chat. Lemonade's web interface lives at localhost, port 13305. Let's "
            "ask the model a question.",
        n4b="The answer streams back token by token. And nothing left this computer: the "
            "prompt, the model, and the answer all stay local.",
        ask_placeholder="Ask anything…",
        q="Explain what an NPU is in one sentence.",
        a="An NPU is a processor built to run AI workloads efficiently, using far less power "
          "than a CPU or a GPU.",
        local_badge="100% local",
        n5a="Step five: call the API. Lemonade is compatible with the OpenAI API, so a standard "
            "chat completions request just works. Send a POST request to the chat completions "
            "endpoint under /api/v1, with the model name and your messages.",
        n5b="The reply comes back in the same JSON format that OpenAI uses, with the "
            "assistant's message inside choices.",
        hello="Hello!",
        hello_reply="Hello! How can I help you today?",
        n6a="Step six: build an app. Because the API is OpenAI-compatible, you can use the "
            "official OpenAI Python library. Just point base_url at your Lemonade server.",
        n6b="Ask for a streamed response, then print each chunk as soon as it arrives.",
        n6c="Run the script, and the model writes a haiku about lemons, live, on your own "
            "hardware.",
        py_key_comment="any string, unless LEMONADE_API_KEY is set",
        haiku_prompt="Write a haiku about lemons.",
        haiku=["Golden lemons glow,", "sunlight folded into rind,", "sour, bright, and alive."],
        n7a="Step seven: configure. lemonade config set changes settings from the command "
            "line. Here we raise the context size to 8192 tokens, and allow two models in "
            "memory at the same time.",
        n7b="And if you expose the server beyond localhost, set LEMONADE_API_KEY. Every client "
            "then has to send that key as a bearer token.",
        cfg_comment="require this key from every client",
        secret="<your-secret>",
        recap_head="You did it, end to end",
        n_recap="And that's the whole journey: installed, verified, downloaded a model, "
                "chatted with it, called the API, built an app, and configured the server. All "
                "running locally on AMD hardware.",
        thanks="Thanks for watching!",
        n_end="Thanks for watching. To keep learning, take the full Module one course, and "
              "explore the documentation at lemonade-server.ai.",
    ),
    # ------------------------------------------------------------------ Español
    "es": dict(
        steps=["Instalar", "Verificar", "Descargar un modelo", "Chatear", "Llamar a la API",
               "Crear una app", "Configurar"],
        kicker="DEMO DE PRINCIPIO A FIN",
        subtitle="De la instalación a tu primera app de IA local",
        lang_tag="Español",
        brand="LEMONADE SERVER · DEMO",
        step="PASO",
        n_intro="Te damos la bienvenida a esta demostración completa de AMD Lemonade Server. "
                "En los próximos minutos pasaremos de una instalación nueva a una aplicación "
                "de IA funcionando, todo en tu propia PC.",
        plan="El plan",
        n_road="Este es el plan: instalar el servidor, comprobar que está en ejecución, "
               "descargar un modelo, chatear con él, llamarlo a través de la API, crear una "
               "pequeña aplicación y, por último, ajustar la configuración.",
        n1a="Paso uno: la instalación. En Windows 11, ve a la página de versiones del "
            "repositorio de Lemonade en GitHub y descarga lemonade.msi.",
        n1b="Ejecuta el instalador y sigue las instrucciones.",
        n1c="Al terminar, Lemonade Server se inicia en segundo plano y, a partir de ahora, "
            "arranca automáticamente con Windows. En Linux y macOS, usa el paquete de tu "
            "plataforma. La guía de instalación en lemonade-server.ai indica los comandos.",
        setup_title="Instalación de Lemonade Server",
        installing="Instalando…",
        install_done="Instalación completada ✓",
        toast="Lemonade Server está en ejecución",
        linux_note="Linux / macOS: consulta la guía de instalación",
        n2a="Paso dos: la verificación. Abre una terminal y ejecuta lemonade status. El comando "
            "confirma que el servidor está en ejecución, en el puerto 13305.",
        n2b="También puedes consultar directamente la API. Una petición al endpoint de salud "
            "devuelve el estado OK.",
        running_pill="en ejecución · puerto 13305",
        n3a="Paso tres: conseguir un modelo. lemonade pull descarga un modelo del catálogo de "
            "Lemonade. Usaremos Qwen3-0.6B-GGUF. Es pequeño, así que se descarga rápido y "
            "funciona en casi cualquier PC.",
        n3b="Después, lemonade run carga el modelo y abre la interfaz de chat en tu navegador.",
        downloading=f"descargando {MODEL}…",
        downloaded="descargado ✓",
        loaded="cargado · interfaz de chat abierta ✓",
        n4a="Paso cuatro: chatear. La interfaz web de Lemonade está en localhost, puerto 13305. "
            "Hagámosle una pregunta al modelo.",
        n4b="La respuesta llega token a token. Y nada salió de esta computadora: la pregunta, "
            "el modelo y la respuesta se quedan en local.",
        ask_placeholder="Pregunta lo que quieras…",
        q="Explica qué es una NPU en una sola frase.",
        a="Una NPU es un procesador diseñado para ejecutar tareas de IA de forma eficiente, "
          "con un consumo de energía mucho menor que el de una CPU o una GPU.",
        local_badge="100 % local",
        n5a="Paso cinco: llamar a la API. Lemonade es compatible con la API de OpenAI, así que "
            "una petición estándar de chat completions funciona sin cambios. Envía una "
            "petición POST al endpoint de chat completions, bajo /api/v1, con el nombre del "
            "modelo y tus mensajes.",
        n5b="La respuesta llega en el mismo formato JSON que usa OpenAI, con el mensaje del "
            "asistente dentro de choices.",
        hello="¡Hola!",
        hello_reply="¡Hola! ¿En qué puedo ayudarte hoy?",
        n6a="Paso seis: crear una aplicación. Como la API es compatible con OpenAI, puedes "
            "usar la biblioteca oficial de OpenAI para Python. Solo tienes que apuntar "
            "base_url a tu servidor Lemonade.",
        n6b="Pide una respuesta en streaming e imprime cada fragmento en cuanto llega.",
        n6c="Ejecuta el script, y el modelo escribe un haiku sobre limones, en vivo, en tu "
            "propio hardware.",
        py_key_comment="cualquier texto, salvo si LEMONADE_API_KEY está definida",
        haiku_prompt="Escribe un haiku sobre limones.",
        haiku=["Limones dorados,", "el sol guardado en la piel,", "ácidos y vivos."],
        n7a="Paso siete: la configuración. lemonade config set cambia los ajustes desde la "
            "línea de comandos. Aquí aumentamos el tamaño del contexto a 8192 tokens y "
            "permitimos dos modelos en memoria al mismo tiempo.",
        n7b="Y si expones el servidor más allá de localhost, define LEMONADE_API_KEY. Así, "
            "cada cliente tendrá que enviar esa clave como token bearer.",
        cfg_comment="exigir esta clave a cada cliente",
        secret="<tu-secreto>",
        recap_head="Lo lograste, de principio a fin",
        n_recap="Y ese es todo el recorrido: instalaste, verificaste, descargaste un modelo, "
                "chateaste con él, llamaste a la API, creaste una aplicación y configuraste "
                "el servidor. Todo en local, sobre hardware AMD.",
        thanks="¡Gracias por ver!",
        n_end="Gracias por ver este video. Para seguir aprendiendo, toma el curso completo del "
              "Módulo uno y explora la documentación en lemonade-server.ai.",
    ),
    # ------------------------------------------------------------------ Français
    "fr": dict(
        steps=["Installer", "Vérifier", "Télécharger un modèle", "Discuter", "Appeler l'API",
               "Créer une app", "Configurer"],
        kicker="DÉMO DE BOUT EN BOUT",
        subtitle="De l'installation à votre première app d'IA locale",
        lang_tag="Français",
        brand="LEMONADE SERVER · DÉMO",
        step="ÉTAPE",
        n_intro="Bienvenue dans cette démonstration complète d'AMD Lemonade Server. En "
                "quelques minutes, nous allons passer d'une installation toute neuve à une "
                "application d'IA fonctionnelle, entièrement sur votre propre PC.",
        plan="Le programme",
        n_road="Voici le programme : installer le serveur, vérifier qu'il fonctionne, "
               "télécharger un modèle, discuter avec lui, l'appeler via l'API, créer une "
               "petite application et, enfin, ajuster la configuration.",
        n1a="Étape un : l'installation. Sous Windows 11, rendez-vous sur la page des versions "
            "du dépôt GitHub de Lemonade et téléchargez lemonade.msi.",
        n1b="Lancez le programme d'installation et suivez les instructions.",
        n1c="Une fois l'installation terminée, Lemonade Server démarre en arrière-plan, et il "
            "se lancera désormais automatiquement avec Windows. Sous Linux et macOS, utilisez "
            "plutôt le paquet de votre plateforme. Le guide d'installation sur "
            "lemonade-server.ai indique les commandes.",
        setup_title="Installation de Lemonade Server",
        installing="Installation en cours…",
        install_done="Installation terminée ✓",
        toast="Lemonade Server est en cours d'exécution",
        linux_note="Linux / macOS : voir le guide d'installation",
        n2a="Étape deux : la vérification. Ouvrez un terminal et exécutez lemonade status. La "
            "commande confirme que le serveur fonctionne, sur le port 13305.",
        n2b="Vous pouvez aussi interroger directement l'API. Une requête sur le point de "
            "terminaison health renvoie le statut OK.",
        running_pill="en cours d'exécution · port 13305",
        n3a="Étape trois : récupérer un modèle. lemonade pull télécharge un modèle depuis le "
            "catalogue de Lemonade. Nous utiliserons Qwen3-0.6B-GGUF. Il est petit : il se "
            "télécharge vite et fonctionne sur presque n'importe quel PC.",
        n3b="Ensuite, lemonade run charge le modèle et ouvre l'interface de discussion dans "
            "votre navigateur.",
        downloading=f"téléchargement de {MODEL}…",
        downloaded="téléchargé ✓",
        loaded="chargé · interface de discussion ouverte ✓",
        n4a="Étape quatre : discuter. L'interface web de Lemonade se trouve sur localhost, "
            "port 13305. Posons une question au modèle.",
        n4b="La réponse arrive jeton par jeton. Et rien n'a quitté cet ordinateur : la "
            "question, le modèle et la réponse restent en local.",
        ask_placeholder="Posez votre question…",
        q="Explique ce qu'est un NPU en une seule phrase.",
        a="Un NPU est un processeur conçu pour exécuter efficacement des tâches d'IA, en "
          "consommant beaucoup moins d'énergie qu'un CPU ou un GPU.",
        local_badge="100 % local",
        n5a="Étape cinq : appeler l'API. Lemonade est compatible avec l'API d'OpenAI : une "
            "requête chat completions standard fonctionne donc telle quelle. Envoyez une "
            "requête POST au point de terminaison chat completions, sous /api/v1, avec le nom "
            "du modèle et vos messages.",
        n5b="La réponse revient dans le même format JSON que celui d'OpenAI, avec le message de "
            "l'assistant dans choices.",
        hello="Bonjour !",
        hello_reply="Bonjour ! Comment puis-je vous aider ?",
        n6a="Étape six : créer une application. Comme l'API est compatible avec OpenAI, vous "
            "pouvez utiliser la bibliothèque Python officielle d'OpenAI. Il suffit de faire "
            "pointer base_url vers votre serveur Lemonade.",
        n6b="Demandez une réponse en streaming, puis affichez chaque fragment dès qu'il arrive.",
        n6c="Lancez le script : le modèle écrit un haïku sur les citrons, en direct, sur votre "
            "propre matériel.",
        py_key_comment="n'importe quelle valeur, sauf si LEMONADE_API_KEY est définie",
        haiku_prompt="Écris un haïku sur les citrons.",
        haiku=["Citrons dorés,", "le soleil dans l'écorce,", "acides et vivants."],
        n7a="Étape sept : la configuration. lemonade config set modifie les réglages depuis la "
            "ligne de commande. Ici, nous portons la taille du contexte à 8192 jetons, et nous "
            "autorisons deux modèles en mémoire en même temps.",
        n7b="Et si vous exposez le serveur au-delà de localhost, définissez LEMONADE_API_KEY. "
            "Chaque client devra alors envoyer cette clé comme jeton bearer.",
        cfg_comment="exiger cette clé de chaque client",
        secret="<votre-secret>",
        recap_head="Mission accomplie, de bout en bout",
        n_recap="Et voilà tout le parcours : installation, vérification, téléchargement d'un "
                "modèle, discussion, appel de l'API, création d'une application et "
                "configuration du serveur. Le tout en local, sur du matériel AMD.",
        thanks="Merci d'avoir regardé !",
        n_end="Merci d'avoir regardé. Pour aller plus loin, suivez le cours complet du module "
              "un, et explorez la documentation sur lemonade-server.ai.",
    ),
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def glyphs(block, i: int) -> VGroup:
    """The glyphs of line i of a code_block."""
    a, b = block.spans[i]
    return VGroup(*block[2][a:b])


def frame_of(block) -> VGroup:
    """Background + title bar of a code_block (without its text)."""
    return VGroup(block[0], block[1])


def flat_glyphs(m) -> VGroup:
    """Character glyphs of a T() result (single Text or VGroup of line Texts)."""
    if isinstance(m, Text):
        return VGroup(*m)
    return VGroup(*[g for line in m for g in line])


def wrapped(s: str, width: int, size: float, color=WHITE_):
    return T("\n".join(_tw.wrap(s, width)), size, color, align="left")


def browser(w: float, h: float, url: str):
    frame = RoundedRectangle(corner_radius=0.18, width=w, height=h, stroke_color=GREY_L,
                             stroke_width=2, fill_color=PANEL, fill_opacity=1)
    dots = VGroup(*[Dot(radius=0.06, color=c) for c in (CORAL, LEMON, GREEN_)]
                  ).arrange(RIGHT, buff=0.12)
    dots.move_to(frame.get_corner(UL) + RIGHT * 0.42 + DOWN * 0.3)
    bar = RoundedRectangle(corner_radius=0.13, width=w - 1.5, height=0.36, stroke_width=0,
                           fill_color=CODE_BG, fill_opacity=1)
    bar.move_to(frame.get_top() + DOWN * 0.3).align_to(dots, LEFT).shift(RIGHT * 0.7)
    addr = Text(url, font=MONO, font_size=18, color=LEMON)
    fit(addr, bar.width - 0.4)
    addr.move_to(bar).align_to(bar, LEFT).shift(RIGHT * 0.2)
    return VGroup(frame, dots, bar, addr)


def progress_bar(w: float, color=SKY, h: float = 0.18):
    bg = RoundedRectangle(corner_radius=h / 2, width=w, height=h, stroke_width=0,
                          fill_color=GREY_, fill_opacity=0.35)
    fg = Rectangle(width=0.01, height=h, stroke_width=0, fill_color=color, fill_opacity=1)
    fg.move_to(bg, aligned_edge=LEFT)
    return bg, fg


def bubble(text: str, color, wrap: int, size: float = 22, max_w: float = 7.4):
    txt = wrapped(text, wrap, size)
    fit(txt, max_w)
    rect = RoundedRectangle(corner_radius=0.2, width=txt.width + 0.5, height=txt.height + 0.4,
                            stroke_color=color, stroke_width=1.5, fill_color=color,
                            fill_opacity=0.16)
    txt.move_to(rect)
    return VGroup(rect, txt)


# --------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------
class Demo(NarratedScene):
    LANG = "en"

    def setup(self):
        super().setup()
        self.s = S[self.LANG]
        self.chrome: list = []

    def body(self):
        keep = {id(m) for m in self.chrome}
        return [m for m in self.mobjects if id(m) not in keep]

    # ---- step header -----------------------------------------------------
    def step(self, k: int):
        s = self.s
        tag = pill(f"{s['step']} {k}/7", LEMON, size=18, text_color=BG, fill_opacity=1)
        title = T(s["steps"][k - 1], 26, WHITE_, BOLD)
        grp = VGroup(tag, title).arrange(RIGHT, buff=0.3).to_corner(UL, buff=0.42)
        if not self.chrome:
            brand = T(s["brand"], 18, GREY_, BOLD).to_corner(UR, buff=0.5).set_y(grp.get_y())
            line = Line(LEFT * 6.7, RIGHT * 6.7, stroke_width=1.5, color=GREY_)
            line.set_opacity(0.4).next_to(grp, DOWN, buff=0.22).set_x(0)
            hdr = VGroup(grp, brand, line)
            self.play(FadeIn(hdr, shift=DOWN * 0.2), run_time=0.6)
            self.remove(hdr)
            self.add(grp, brand, line)
            self.chrome = [grp, brand, line]
        else:
            old = self.chrome[0]
            self.play(FadeOut(old, shift=UP * 0.25), FadeIn(grp, shift=UP * 0.25), run_time=0.5)
            self.chrome[0] = grp

    def type_line(self, block, i: int, rt: float | None = None):
        g = glyphs(block, i)
        self.play(ShowIncreasingSubsets(g), run_time=rt or max(0.4, 0.03 * len(g)),
                  rate_func=linear)

    def show_line(self, block, i: int, rt: float = 0.4):
        self.play(FadeIn(glyphs(block, i), shift=UP * 0.05), run_time=rt)

    # ---- construct ---------------------------------------------------------
    def construct(self):
        self.title_card()
        self.roadmap()
        self.install()
        self.verify()
        self.model()
        self.chat()
        self.api()
        self.app()
        self.configure()
        self.recap()

    # ------------------------------------------------------------------
    def title_card(self):
        s = self.s
        icon = lemon_icon(0.8)
        kicker = T(s["kicker"], 22, LEMON, BOLD)
        title = T("AMD Lemonade Server", 60, WHITE_, BOLD)
        bar = Line(LEFT * 1.5, RIGHT * 1.5, color=LEMON, stroke_width=4)
        sub = fit(T(s["subtitle"], 30, GREY_L), 12)
        lang = pill(s["lang_tag"], SKY, size=18)
        g = VGroup(icon, kicker, title, bar, sub, lang).arrange(DOWN, buff=0.32)
        with self.voiceover(s["n_intro"]):
            self.play(GrowFromCenter(icon), run_time=0.8)
            self.play(Rotate(icon, PI / 4), FadeIn(kicker, shift=UP * 0.2), run_time=0.8)
            self.play(FadeIn(title, shift=UP * 0.3), Create(bar), run_time=1.0)
            self.play(FadeIn(sub), FadeIn(lang), run_time=0.6)
        self.play(FadeOut(g), run_time=0.6)

    # ------------------------------------------------------------------
    def roadmap(self):
        s = self.s
        head = T(s["plan"], 40, LEMON, BOLD)
        nodes = VGroup()
        for i, name in enumerate(s["steps"], 1):
            c = Circle(radius=0.4, stroke_color=LEMON, stroke_width=3, fill_color=LEMON,
                       fill_opacity=0.12)
            n = T(str(i), 28, LEMON, BOLD).move_to(c)
            lbl = T("\n".join(_tw.wrap(name, 12)), 20, WHITE_)
            lbl.next_to(c, DOWN, buff=0.28)
            nodes.add(VGroup(c, n, lbl))
        nodes.arrange(RIGHT, buff=0.45, aligned_edge=UP)
        fit(nodes, 13)
        links = VGroup(*[Line(nodes[i][0].get_right(), nodes[i + 1][0].get_left(),
                              color=GREY_, stroke_width=3) for i in range(len(nodes) - 1)])
        g = VGroup(head, VGroup(nodes, links)).arrange(DOWN, buff=0.9).move_to(UP * 0.2)
        with self.voiceover(s["n_road"]) as t:
            self.play(FadeIn(head, shift=DOWN * 0.2), run_time=0.5)
            for i, nd in enumerate(nodes):
                anims = [FadeIn(nd, shift=UP * 0.2)]
                if i:
                    anims.append(Create(links[i - 1]))
                self.play(*anims, run_time=t(0.09))
        self.play(FadeOut(g), run_time=0.6)

    # ------------------------------------------------------------------
    def install(self):
        s = self.s
        self.step(1)
        win = browser(10.5, 4.9, "github.com/lemonade-sdk/lemonade/releases").move_to(DOWN * 0.4)
        left_x = win[0].get_left()[0] + 0.55
        rel = T("Lemonade Server", 30, WHITE_, BOLD)
        rel.next_to(win[2], DOWN, buff=0.45).set_x(left_x, direction=LEFT)
        assets = T("Assets", 22, GREY_L, BOLD).next_to(rel, DOWN, buff=0.35, aligned_edge=LEFT)
        rows = VGroup()
        for name in ("lemonade.msi", "Source code (zip)", "Source code (tar.gz)"):
            r = Rectangle(width=win[0].width - 1.1, height=0.55, stroke_color=GREY_,
                          stroke_width=1, stroke_opacity=0.5, fill_color=BG, fill_opacity=1)
            icon = Rectangle(width=0.22, height=0.28, stroke_color=GREY_L, stroke_width=1.5)
            lbl = Text(name, font=MONO, font_size=20,
                       color=LEMON if name.endswith(".msi") else GREY_L)
            VGroup(icon, lbl).arrange(RIGHT, buff=0.25).move_to(r).align_to(r, LEFT).shift(RIGHT * 0.25)
            rows.add(VGroup(r, icon, lbl))
        rows.arrange(DOWN, buff=0).next_to(assets, DOWN, buff=0.25, aligned_edge=LEFT)
        dl_bg, dl_fg = progress_bar(2.6, SKY)
        dl_bg.move_to(rows[0][0]).align_to(rows[0][0], RIGHT).shift(LEFT * 0.35)
        dl_fg.move_to(dl_bg, aligned_edge=LEFT)
        page = VGroup(win, rel, assets, rows)

        with self.voiceover(s["n1a"]) as t:
            self.play(FadeIn(win, shift=UP * 0.2), run_time=0.7)
            self.play(FadeIn(rel), FadeIn(assets), FadeIn(rows, lag_ratio=0.2), run_time=0.8)
            self.play(Indicate(rows[0][2], color=LEMON, scale_factor=1.08), run_time=0.8)
            self.add(dl_bg, dl_fg)
            self.play(dl_fg.animate.stretch_to_fit_width(2.6, about_edge=LEFT),
                      run_time=t(0.3), rate_func=linear)
            ok = T("✓", 26, GREEN_, BOLD).next_to(dl_bg, LEFT, buff=0.2)
            self.play(FadeIn(ok, scale=1.5), run_time=0.3)
        self.play(FadeOut(VGroup(page, dl_bg, dl_fg, ok)), run_time=0.5)

        inst = RoundedRectangle(corner_radius=0.18, width=7.6, height=3.9, stroke_color=GREY_L,
                                stroke_width=2, fill_color=PANEL, fill_opacity=1).move_to(UP * 0.35)
        strip = Rectangle(width=7.6 - 0.04, height=0.5, stroke_width=0, fill_color=CODE_BG,
                          fill_opacity=1).move_to(inst.get_top() + DOWN * 0.27)
        strip_t = fit(T(s["setup_title"], 19, GREY_L), 6.8).move_to(strip).align_to(strip, LEFT).shift(RIGHT * 0.3)
        brand = VGroup(lemon_icon(0.42), T("Lemonade Server", 34, WHITE_, BOLD)).arrange(RIGHT, buff=0.35)
        brand.move_to(inst).shift(UP * 0.35)
        pb_bg, pb_fg = progress_bar(6.2, GREEN_, 0.22)
        pb_bg.next_to(brand, DOWN, buff=0.55)
        pb_fg.move_to(pb_bg, aligned_edge=LEFT)
        status = T(s["installing"], 22, GREY_L).next_to(pb_bg, DOWN, buff=0.25)
        window = VGroup(inst, strip, strip_t, brand)
        with self.voiceover(s["n1b"]) as t:
            self.play(FadeIn(window, shift=UP * 0.2), run_time=0.6)
            self.add(pb_bg, pb_fg)
            self.play(FadeIn(status), run_time=0.3)
            self.play(pb_fg.animate.stretch_to_fit_width(6.2, about_edge=LEFT),
                      run_time=max(1.2, t(0.6)), rate_func=smooth)
        done = T(s["install_done"], 22, GREEN_, BOLD).move_to(status)

        toast_box = RoundedRectangle(corner_radius=0.16, width=5.4, height=1.05,
                                     stroke_color=LEMON, stroke_width=2, fill_color=PANEL,
                                     fill_opacity=1)
        toast_txt = fit(T(s["toast"], 21, WHITE_, BOLD), 4.2)
        toast_c = VGroup(lemon_icon(0.26), toast_txt).arrange(RIGHT, buff=0.3).move_to(toast_box)
        toast = VGroup(toast_box, toast_c).to_corner(DR, buff=0.45)
        note = VGroup(T(s["linux_note"], 20, GREY_L),
                      Text("lemonade-server.ai/docs", font=MONO, font_size=20, color=LEMON)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        fit(note, 6.3).to_corner(DL, buff=0.5)
        with self.voiceover(s["n1c"]) as t:
            self.play(ReplacementTransform(status, done), run_time=0.5)
            self.wait(t(0.1))
            self.play(FadeIn(toast, shift=UP * 0.3), run_time=0.6)
            self.wait(t(0.3))
            self.play(FadeIn(note, shift=RIGHT * 0.2), run_time=0.6)
        self.clear_body()

    # ------------------------------------------------------------------
    def verify(self):
        s = self.s
        self.step(2)
        code = code_block('''
            $ lemonade status
            $ curl http://localhost:13305/api/v1/health
            {"status": "ok"}
        ''', size=26, title="terminal")
        code.move_to(UP * 0.6)
        st = pill("● " + s["running_pill"], GREEN_, size=22)
        st.next_to(code, DOWN, buff=0.55)
        with self.voiceover(s["n2a"]) as t:
            self.play(FadeIn(frame_of(code), shift=UP * 0.2), run_time=0.5)
            self.type_line(code, 0)
            b = code_line_box(code, 0)
            self.play(Create(b), run_time=0.4)
            self.wait(t(0.25))
            self.play(FadeIn(st, shift=UP * 0.2), run_time=0.5)
        with self.voiceover(s["n2b"]) as t:
            self.play(FadeOut(b), run_time=0.3)
            self.type_line(code, 1, rt=t(0.35))
            self.show_line(code, 2)
            self.play(Create(b2 := code_line_box(code, 2, GREEN_)), run_time=0.4)
        self.clear_body()

    # ------------------------------------------------------------------
    def model(self):
        s = self.s
        self.step(3)
        code = code_block(f'''
            $ lemonade pull {MODEL}
            $ lemonade run {MODEL}
        ''', size=28, title="terminal")
        code.move_to(UP * 0.9)
        pb_bg, pb_fg = progress_bar(7, SKY, 0.22)
        pb_bg.next_to(code, DOWN, buff=0.7)
        pb_fg.move_to(pb_bg, aligned_edge=LEFT)
        lbl = T(s["downloading"], 21, GREY_L).next_to(pb_bg, DOWN, buff=0.22)
        with self.voiceover(s["n3a"]) as t:
            self.play(FadeIn(frame_of(code), shift=UP * 0.2), run_time=0.5)
            self.type_line(code, 0)
            self.add(pb_bg, pb_fg)
            self.play(FadeIn(lbl), run_time=0.3)
            self.play(pb_fg.animate.stretch_to_fit_width(7, about_edge=LEFT),
                      run_time=t(0.55), rate_func=linear)
            done = T(s["downloaded"], 21, GREEN_, BOLD).move_to(lbl)
            self.play(ReplacementTransform(lbl, done), run_time=0.4)
        loaded = pill(s["loaded"], GREEN_, size=20).next_to(done, DOWN, buff=0.45)
        with self.voiceover(s["n3b"]) as t:
            self.type_line(code, 1)
            self.wait(t(0.15))
            self.play(FadeIn(loaded, shift=UP * 0.2), run_time=0.5)
        self.clear_body()

    # ------------------------------------------------------------------
    def chat(self):
        s = self.s
        self.step(4)
        win = browser(12.6, 6.0, "http://localhost:13305").move_to(DOWN * 0.45)
        f = win[0]
        top_y = win[2].get_bottom()[1] - 0.2
        side = Rectangle(width=2.9, height=top_y - f.get_bottom()[1] - 0.15, stroke_width=0,
                         fill_color=CODE_BG, fill_opacity=0.8)
        side.move_to([f.get_left()[0] + 0.15 + 1.45, (top_y + f.get_bottom()[1] + 0.15) / 2, 0])
        side_c = VGroup(
            VGroup(lemon_icon(0.2), T("Lemonade", 22, LEMON, BOLD)).arrange(RIGHT, buff=0.2),
            fit(pill(MODEL, GREEN_, size=15), 2.6),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        side_c.move_to(side.get_top() + DOWN * 0.3, aligned_edge=UP).align_to(side, LEFT).shift(RIGHT * 0.2)
        main_l = side.get_right()[0] + 0.35
        main_r = f.get_right()[0] - 0.35
        main_x = (main_l + main_r) / 2
        inp = RoundedRectangle(corner_radius=0.2, width=main_r - main_l, height=0.62,
                               stroke_color=GREY_, stroke_width=1.5, fill_color=CODE_BG,
                               fill_opacity=1)
        inp.move_to([main_x, f.get_bottom()[1] + 0.55, 0])
        ph = T(s["ask_placeholder"], 20, GREY_).move_to(inp).align_to(inp, LEFT).shift(RIGHT * 0.3)
        q_typed = fit(T(s["q"], 20, WHITE_), inp.width - 0.6)
        q_typed.move_to(inp).align_to(inp, LEFT).shift(RIGHT * 0.3)
        q_b = bubble(s["q"], LEMON, 60, size=21)
        q_b.move_to([0, top_y - 0.3, 0], aligned_edge=UP).set_x(main_r, direction=RIGHT)
        a_b = bubble(s["a"], SKY, 56, size=21)
        avatar = lemon_icon(0.2)
        a_b.next_to(q_b, DOWN, buff=0.4).set_x(main_l + 0.55, direction=LEFT)
        avatar.next_to(a_b, LEFT, buff=0.15).align_to(a_b, UP)
        badge = VGroup(lock_icon(GREEN_, 0.45), T(s["local_badge"], 22, GREEN_, BOLD)
                       ).arrange(RIGHT, buff=0.2)
        badge.next_to(inp, UP, buff=0.3).align_to(inp, RIGHT)
        ui = VGroup(win, side, side_c, inp)

        with self.voiceover(s["n4a"]) as t:
            self.play(FadeIn(ui, shift=UP * 0.2), FadeIn(ph), run_time=0.8)
            self.play(Circumscribe(win[3], color=LEMON), run_time=0.9)
            self.remove(ph)
            g = flat_glyphs(q_typed)
            self.play(ShowIncreasingSubsets(g), run_time=max(1.0, t(0.3)), rate_func=linear)
        with self.voiceover(s["n4b"]) as t:
            self.play(FadeOut(g), FadeIn(q_b, shift=UP * 0.3), run_time=0.5)
            self.add(ph)
            self.play(FadeIn(avatar), FadeIn(a_b[0]), run_time=0.4)
            self.play(ShowIncreasingSubsets(flat_glyphs(a_b[1])), run_time=t(0.5),
                      rate_func=linear)
            self.play(FadeIn(badge, scale=1.2), run_time=0.5)
        self.clear_body()

    # ------------------------------------------------------------------
    def api(self):
        s = self.s
        self.step(5)
        req = code_block(f'''
            $ curl http://localhost:13305/api/v1/chat/completions \\
                -H "Content-Type: application/json" \\
                -d '{{"model": "{MODEL}",
                     "messages": [{{"role": "user", "content": "{s['hello']}"}}]}}'
        ''', size=21, title="terminal")
        resp = code_block(f'''
            {{"model": "{MODEL}",
             "choices": [{{"message": {{"role": "assistant",
                           "content": "{s['hello_reply']}"}}}}]}}
        ''', size=21, title="response · JSON")
        g = VGroup(req, resp).arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        fit(g, 12.8, 6.1).move_to(DOWN * 0.4)
        with self.voiceover(s["n5a"]) as t:
            self.play(FadeIn(frame_of(req), shift=UP * 0.2), run_time=0.5)
            for i in range(4):
                self.type_line(req, i, rt=t(0.1))
            b = code_line_box(req, 0)
            self.play(Create(b), run_time=0.4)
            self.wait(t(0.1))
            self.play(Transform(b, SurroundingRectangle(
                VGroup(code_line_box(req, 2), code_line_box(req, 3)), buff=0,
                color=LEMON, stroke_width=2.5)), run_time=0.5)
        with self.voiceover(s["n5b"]) as t:
            self.play(FadeOut(b), FadeIn(resp, shift=UP * 0.2), run_time=0.6)
            self.wait(t(0.25))
            self.play(Create(code_line_box(resp, 2, GREEN_)), run_time=0.5)
        self.clear_body()

    # ------------------------------------------------------------------
    def app(self):
        s = self.s
        self.step(6)
        code = code_block(f'''
            from openai import OpenAI

            client = OpenAI(
                base_url="http://localhost:13305/api/v1",
                # {s['py_key_comment']}
                api_key="lemonade")
            stream = client.chat.completions.create(
                model="{MODEL}",
                messages=[{{"role": "user", "content": "{s['haiku_prompt']}"}}],
                stream=True)
            for chunk in stream:
                print(chunk.choices[0].delta.content or "", end="")
        ''', size=21, title="app.py", extra_t2c={"from ": VIOLET, " import ": VIOLET,
                                                  "for ": VIOLET, " in ": VIOLET})
        fit(code, 12.8, 6.1).move_to(DOWN * 0.4)

        def span(a, b, color=LEMON):
            return SurroundingRectangle(VGroup(code_line_box(code, a), code_line_box(code, b)),
                                        buff=0, color=color, stroke_width=2.5)

        with self.voiceover(s["n6a"]) as t:
            self.play(FadeIn(code, shift=UP * 0.2), run_time=0.7)
            b = code_line_box(code, 0)
            self.play(Create(b), run_time=0.4)
            self.wait(t(0.25))
            self.play(Transform(b, span(2, 5)), run_time=0.5)
        with self.voiceover(s["n6b"]) as t:
            self.play(Transform(b, span(6, 9)), run_time=0.5)
            self.wait(t(0.3))
            self.play(Transform(b, span(10, 11)), run_time=0.5)

        run = code_block("$ python app.py\n" + "\n".join(s["haiku"]), size=30, title="terminal")
        run.move_to(DOWN * 0.3)
        with self.voiceover(s["n6c"]) as t:
            self.play(FadeOut(b), FadeOut(code, shift=UP * 0.3), run_time=0.5)
            self.play(FadeIn(frame_of(run), shift=UP * 0.2), run_time=0.4)
            self.type_line(run, 0)
            for i in range(1, 4):
                self.play(ShowIncreasingSubsets(glyphs(run, i)), run_time=t(0.12),
                          rate_func=linear)
        self.clear_body()

    # ------------------------------------------------------------------
    def configure(self):
        s = self.s
        self.step(7)
        code = code_block(f'''
            $ lemonade config set ctx_size=8192
            $ lemonade config set max_loaded_models=2
            # {s['cfg_comment']}
            LEMONADE_API_KEY={s['secret']}
        ''', size=26, title="terminal")
        code.move_to(DOWN * 0.3)
        lock = lock_icon(LEMON, 0.9).next_to(code, RIGHT, buff=0.4)
        if lock.get_right()[0] > 6.9:
            VGroup(code, lock).arrange(RIGHT, buff=0.4).move_to(DOWN * 0.3)
            fit(VGroup(code, lock), 13.2)
        with self.voiceover(s["n7a"]) as t:
            self.play(FadeIn(frame_of(code), shift=UP * 0.2), run_time=0.5)
            self.type_line(code, 0)
            b = code_line_box(code, 0)
            self.play(Create(b), run_time=0.4)
            self.wait(t(0.15))
            self.type_line(code, 1)
            self.play(Transform(b, code_line_box(code, 1)), run_time=0.4)
        with self.voiceover(s["n7b"]) as t:
            self.show_line(code, 2)
            self.type_line(code, 3)
            self.play(Transform(b, code_line_box(code, 3)), FadeIn(lock, scale=1.3), run_time=0.5)
        self.clear_body()

    # ------------------------------------------------------------------
    def recap(self):
        s = self.s
        self.play(*[FadeOut(m) for m in self.chrome], run_time=0.5)
        self.chrome = []
        head = T(s["recap_head"], 40, LEMON, BOLD)
        rows = VGroup()
        for i, name in enumerate(s["steps"], 1):
            mark = VGroup(Circle(radius=0.22, stroke_width=0, fill_color=GREEN_, fill_opacity=1),
                          T("✓", 20, BG, BOLD))
            rows.add(VGroup(mark, T(f"{i}.  {name}", 28, WHITE_)).arrange(RIGHT, buff=0.3))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        g = VGroup(head, rows).arrange(DOWN, buff=0.5)
        fit(g, 12.5, 6.8).move_to(ORIGIN)
        with self.voiceover(s["n_recap"]) as t:
            self.play(FadeIn(head, shift=DOWN * 0.2), run_time=0.5)
            for r in rows:
                self.play(FadeIn(r[1], shift=RIGHT * 0.2), GrowFromCenter(r[0]), run_time=t(0.09))
        self.play(FadeOut(g), run_time=0.6)

        icon = lemon_icon(0.6)
        thanks = T(s["thanks"], 50, WHITE_, BOLD)
        links = VGroup(Text("lemonade-server.ai/docs", font=MONO, font_size=26, color=LEMON),
                       Text("github.com/lemonade-sdk/lemonade", font=MONO, font_size=22,
                            color=GREY_L)).arrange(DOWN, buff=0.2)
        end = VGroup(icon, thanks, links).arrange(DOWN, buff=0.45)
        with self.voiceover(s["n_end"]):
            self.play(GrowFromCenter(icon), FadeIn(thanks, shift=UP * 0.2), run_time=0.8)
            self.play(FadeIn(links, shift=UP * 0.2), run_time=0.6)
        self.wait(0.8)
        self.play(FadeOut(end), run_time=0.8)
        self.wait(0.4)


class DemoEN(Demo):
    LANG = "en"
    VOICE_NAME = VOICES["en"]
    RULES = RULES["en"]


class DemoES(Demo):
    LANG = "es"
    VOICE_NAME = VOICES["es"]
    RULES = RULES["es"]


class DemoFR(Demo):
    LANG = "fr"
    VOICE_NAME = VOICES["fr"]
    RULES = RULES["fr"]
