"""Generate the fictional demo document: 'Helios Microgrid Co. — 2026 Annual Report'.

Contains text, tables, raster charts and one *scanned* page (image only, no text
layer) so every extraction path of the ROCm worker is exercised.
"""
import io
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).parent / "assets" / "helios_annual_report_2026.pdf"
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=colors.HexColor("#0b3d5c"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=colors.HexColor("#0b3d5c"))
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=10.5, leading=15)

# ----------------------------------------------------------------------------- data
REGIONS = [("North America", 182.4, 231.7), ("Europe", 148.9, 176.2),
           ("Asia-Pacific", 96.3, 141.8), ("Latin America", 31.5, 42.6)]
QUARTERS = [("Q1", 128.4), ("Q2", 141.9), ("Q3", 152.6), ("Q4", 169.4)]
MIX = [("Solar", 46), ("Battery storage", 27), ("Wind", 15), ("Gas backup", 12)]


def fig_png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def quarterly_chart():
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bars = ax.bar([q for q, _ in QUARTERS], [v for _, v in QUARTERS], color=["#7fb3d5", "#5499c7", "#2e86c1", "#e67e22"])
    ax.bar_label(bars, labels=[f"${v}M" for _, v in QUARTERS], padding=3)
    ax.set_title("Quarterly revenue 2026 (USD millions)")
    ax.set_ylim(0, 195)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_png(fig)


def mix_chart():
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.pie([v for _, v in MIX], labels=[f"{k} {v}%" for k, v in MIX], startangle=90,
           colors=["#f4d03f", "#2e86c1", "#48c9b0", "#aab7b8"], wedgeprops={"linewidth": 1, "edgecolor": "white"})
    ax.set_title("Energy delivered by source, 2026")
    return fig_png(fig)


def uptime_chart():
    fig, ax = plt.subplots(figsize=(6.5, 3))
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    up = [99.91, 99.93, 99.95, 99.94, 99.96, 99.97, 99.89, 99.95, 99.97, 99.98, 99.98, 99.99]
    ax.plot(months, up, marker="o", color="#2e86c1")
    ax.set_title("Fleet uptime by month, 2026 (%)")
    ax.set_ylim(99.85, 100)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_png(fig)


def scanned_letter() -> io.BytesIO:
    """Render the CEO letter as a slightly skewed, noisy 'scan' (no PDF text layer)."""
    W, H = 1700, 2200
    img = Image.new("L", (W, H), 246)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("georgia.ttf", 38)
        bold = ImageFont.truetype("georgiab.ttf", 46)
    except OSError:
        font = bold = ImageFont.load_default()
    y = 170
    d.text((150, y), "A letter from our Chief Executive", font=bold, fill=20)
    y += 120
    lines = [
        "Dear shareholders,",
        "",
        "2026 was the year Helios crossed half a billion dollars in revenue.",
        "We brought 64 new microgrids online and our fleet uptime reached",
        "99.96 percent, the best in our history.",
        "",
        "Our biggest risk for 2027 is the supply of lithium carbonate for",
        "battery storage. Prices rose 38 percent in the second half of the",
        "year. A second risk is grid-interconnection delays in Europe, where",
        "permits now take an average of 14 months.",
        "",
        "To reduce these risks we signed a five-year sodium-ion battery",
        "agreement and opened a permitting team in Madrid.",
        "",
        "Thank you for your trust.",
        "",
        "Maya Okafor",
        "Chief Executive Officer, March 2027",
    ]
    for line in lines:
        d.text((150, y), line, font=font, fill=25)
        y += 62
    random.seed(7)
    for _ in range(4000):  # scanner speckle
        d.point((random.randrange(W), random.randrange(H)), fill=random.randrange(150, 220))
    img = img.rotate(0.8, expand=False, fillcolor=246).filter(ImageFilter.GaussianBlur(0.6))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    return buf


def table(rows, col_widths, highlight_last=False):
    t = Table(rows, colWidths=col_widths)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d5c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#95a5a6")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef4f8")]),
    ]
    if highlight_last:
        style.append(("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"))
    t.setStyle(TableStyle(style))
    return t


# ----------------------------------------------------------------------------- pages
def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    s = []
    # 1 cover
    s += [Spacer(1, 2 * inch), Paragraph("Helios Microgrid Co.", ParagraphStyle("T", parent=H1, fontSize=34, leading=40)),
          Spacer(1, 12), Paragraph("2026 Annual Report", ParagraphStyle("S", parent=H2, fontSize=22)),
          Spacer(1, 24), Paragraph("Clean, resilient power for hospitals, ports and campuses in 19 countries.", P),
          Spacer(1, 200), Paragraph("Fictional sample document generated for a software demo.", ss["Italic"]), PageBreak()]
    # 2 scanned CEO letter (image only)
    s += [RLImage(scanned_letter(), width=6.9 * inch, height=8.93 * inch), PageBreak()]
    # 3 executive summary
    s += [Paragraph("Executive summary", H1),
          Paragraph("Helios designs, builds and operates solar-plus-storage microgrids. In 2026 total revenue grew "
                    "29.0 percent to $592.3 million, driven by strong demand from hospitals and data centers. "
                    "Asia-Pacific was our fastest-growing region, up 47.2 percent year over year.", P),
          Spacer(1, 8),
          Paragraph("Operating margin improved from 11.4 percent to 14.8 percent as installation costs per "
                    "megawatt fell 9 percent. Free cash flow was $61.7 million. We ended the year with 412 "
                    "microgrids in operation and a contracted backlog of $1.08 billion.", P),
          Spacer(1, 8),
          Paragraph("Our Helios OS control software now manages 2.3 gigawatt-hours of storage and uses "
                    "on-site forecasting to cut diesel and gas backup usage by 31 percent.", P), PageBreak()]
    # 4 revenue table
    rows = [["Region", "2025 ($M)", "2026 ($M)", "Change"]]
    for r, a, b in REGIONS:
        rows.append([r, f"{a:.1f}", f"{b:.1f}", f"+{(b / a - 1) * 100:.1f}%"])
    rows.append(["Total", "459.1", "592.3", "+29.0%"])
    s += [Paragraph("Financial highlights", H1), Paragraph("Table 1. Revenue by region", H2),
          table(rows, [2.2 * inch, 1.2 * inch, 1.2 * inch, 1 * inch], highlight_last=True), Spacer(1, 14),
          Paragraph("Table 2. Key financial metrics", H2),
          table([["Metric", "2025", "2026"], ["Operating margin", "11.4%", "14.8%"], ["Free cash flow ($M)", "38.2", "61.7"],
                 ["Backlog ($B)", "0.84", "1.08"], ["R&D spend ($M)", "27.5", "36.9"]],
                [2.6 * inch, 1.2 * inch, 1.2 * inch]), PageBreak()]
    # 5 quarterly chart
    s += [Paragraph("Quarterly performance", H1), RLImage(quarterly_chart(), width=6.5 * inch, height=3.4 * inch), Spacer(1, 10),
          Paragraph("Revenue increased every quarter. The fourth quarter was the strongest, helped by the "
                    "completion of the Port of Rotterdam project.", P), PageBreak()]
    # 6 energy mix
    s += [Paragraph("Energy mix", H1), RLImage(mix_chart(), width=5 * inch, height=3.6 * inch), Spacer(1, 10),
          Paragraph("Solar remained our largest source of delivered energy. Gas backup fell to 12 percent of "
                    "delivered energy, from 19 percent in 2025.", P), PageBreak()]
    # 7 operations
    s += [Paragraph("Operations", H1),
          table([["Segment", "Sites", "Capacity (MW)", "Uptime"], ["Hospitals", "138", "412", "99.98%"],
                 ["Ports & logistics", "61", "388", "99.95%"], ["Universities", "97", "205", "99.96%"],
                 ["Data centers", "44", "530", "99.99%"], ["Municipal", "72", "164", "99.93%"]],
                [2 * inch, 1 * inch, 1.3 * inch, 1 * inch]), Spacer(1, 12),
          RLImage(uptime_chart(), width=6.5 * inch, height=3 * inch), PageBreak()]
    # 8-12 text sections
    sections = [
        ("Sustainability", "Our microgrids avoided 41,200 tonnes of CO2 emissions in 2026, equivalent to taking about "
         "9,000 cars off the road. 96 percent of decommissioned batteries were sent to certified recyclers. "
         "We target net-zero operations, including our own vehicle fleet, by 2030."),
        ("Research and development", "R&D spend rose to $36.9 million. Key programs: sodium-ion storage pilots in "
         "Spain and Chile, an AI-based outage predictor that flags inverter faults 72 hours in advance, and a "
         "modular 2 MW skid that reduces on-site installation time from 11 weeks to 6 weeks."),
        ("Workforce", "Helios employed 1,840 people at year end, up from 1,410. Women make up 34 percent of "
         "engineering roles. Our safety record improved to a total recordable incident rate of 0.41."),
        ("Outlook for 2027", "We expect 2027 revenue between $680 million and $720 million and an operating margin "
         "of about 16 percent. We plan to bring 80 to 90 new microgrids online, with half in Asia-Pacific. "
         "Key risks are lithium carbonate prices and European permitting timelines."),
        ("Glossary", "Microgrid: a local energy system that can run connected to or independent from the main grid. "
         "Backlog: signed contracts not yet recognized as revenue. Uptime: share of hours a site delivered "
         "contracted power."),
    ]
    for i, (title, body) in enumerate(sections):
        s += [Paragraph(title, H1), Paragraph(body, P)]
        if i < len(sections) - 1:
            s.append(PageBreak())

    SimpleDocTemplate(str(OUT), pagesize=letter, title="Helios Microgrid Co. 2026 Annual Report",
                      leftMargin=0.7 * inch, rightMargin=0.7 * inch, topMargin=0.7 * inch, bottomMargin=0.7 * inch).build(s)
    print(OUT)


if __name__ == "__main__":
    build()
