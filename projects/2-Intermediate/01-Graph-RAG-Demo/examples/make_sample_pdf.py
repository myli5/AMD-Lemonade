"""Writes data/upload_demo/chien_shiung_wu.pdf: a small text PDF built by hand (no extra dependencies)."""
from pathlib import Path

FILENAME = "chien_shiung_wu.pdf"
TITLE = "Chien-Shiung Wu and the Fall of Parity"
PARAGRAPHS = [
    "Chien-Shiung Wu was a Chinese-American experimental physicist born in 1912 in Liuhe, Jiangsu, China. "
    "She graduated in physics from National Central University in Nanjing in 1934.",
    "In 1936 Wu moved to the United States to study at the University of California, Berkeley. She completed "
    "her PhD in 1940, working with Emilio Segre in Ernest Lawrence's Radiation Laboratory.",
    "In 1944 Wu joined the Manhattan Project at Columbia University in New York, where she worked on radiation "
    "detectors and on enriching uranium by gaseous diffusion. She remained at Columbia for the rest of her career.",
    "In 1956 the theorists Tsung-Dao Lee and Chen-Ning Yang suggested that parity might not be conserved in weak "
    "interactions. Wu designed the experiment to test this, using cobalt-60 nuclei cooled to near absolute zero "
    "at the National Bureau of Standards in Washington, D.C.",
    "The Wu experiment showed that parity is violated in beta decay. Lee and Yang received the 1957 Nobel Prize "
    "in Physics, but Wu was not included. In 1975 she became the first woman president of the American Physical "
    "Society, and in 1978 she received the first Wolf Prize in Physics.",
]


def wrap(text: str, width: int = 88) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    return lines + [cur]


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build() -> bytes:
    ops = ["BT", "/F2 16 Tf", "72 760 Td", f"({esc(TITLE)}) Tj", "/F1 11 Tf", "15 TL", "T*"]
    for p in PARAGRAPHS:
        ops.append("T*")
        ops += [f"({esc(line)}) '" for line in wrap(p)]
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "data" / "upload_demo" / FILENAME
    target.write_bytes(build())
    print(f"wrote {target}")
