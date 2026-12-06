import unittest

from podcast_gen.audio import split_text, _ts
from podcast_gen.script import clean_text, parse_dialogue, parse_numbered

HOSTS = {"A": "Alex", "B": "Sam"}


class ParseDialogueTests(unittest.TestCase):
    def test_letters_names_and_markdown(self):
        raw = """Here is the dialogue:
A: "Welcome to the show!"
**Sam:** Thanks, Alex. (laughs) Great to be here.
- B: It continues
on the next line.
Alex： 日本語のコロンも大丈夫。"""
        lines = parse_dialogue(raw, HOSTS)
        self.assertEqual([ln.speaker for ln in lines], ["A", "B", "B", "A"])
        self.assertEqual(lines[0].text, "Welcome to the show!")
        self.assertEqual(lines[1].text, "Thanks, Alex. Great to be here.")
        self.assertEqual(lines[2].text, "It continues on the next line.")
        self.assertEqual(lines[3].text, "日本語のコロンも大丈夫。")

    def test_ignores_preamble(self):
        self.assertEqual(parse_dialogue("Sure! Here you go.\n", HOSTS), [])


class ParseNumberedTests(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(parse_numbered("[1] Hola\n[2] Adiós\n", 2), ["Hola", "Adiós"])
        self.assertEqual(parse_numbered("1. Intro\n2) Outro", 2), ["Intro", "Outro"])

    def test_missing_line(self):
        self.assertIsNone(parse_numbered("[1] Hola\n", 2))


class TextTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean_text("  “Hello *there*” [music swells] "), "Hello there")

    def test_split(self):
        text = "First sentence here. " * 30
        chunks = split_text(text, 100)
        self.assertTrue(all(len(c) <= 100 for c in chunks))
        self.assertEqual(" ".join(chunks), text.strip())
        self.assertEqual(split_text("短い。"), ["短い。"])

    def test_timestamp(self):
        self.assertEqual(_ts(3723.456), "01:02:03,456")


class ValidateHelperTests(unittest.TestCase):
    def test_cer(self):
        from podcast_gen.validate import cer
        self.assertEqual(cer("Hello, world!", "hello world"), 0.0)
        self.assertAlmostEqual(cer("abcd", "abxd"), 0.25)
        self.assertEqual(cer("こんにちは", "こんにちは。"), 0.0)

    def test_script_ratio(self):
        from podcast_gen.validate import script_ratio
        self.assertEqual(script_ratio("こんにちは世界", "ja")[1], 1.0)
        self.assertLess(script_ratio("hello there", "zh")[1], 0.1)
        self.assertEqual(script_ratio("¿Qué tal, señor?", "es")[1], 1.0)


if __name__ == "__main__":
    unittest.main()
