"""Makes the downloadable PDF report."""
import io
from datetime import date
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import config

INK, TEAL = colors.HexColor("#17302C"), colors.HexColor("#0F6E63")
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=15, textColor=INK, spaceAfter=5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=9.5, leading=12, spaceAfter=0)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=18, leading=23, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=TEAL,
                    spaceBefore=10, spaceAfter=4)


def p(text, style=BODY):
    # The built-in PDF fonts only know Latin letters, so replace anything else.
    text = str(text).replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    return Paragraph(escape(text.encode("cp1252", "replace").decode("cp1252")), style)


def make_pdf(result, original=None):
    r, v = result["report"], result["verification"]
    story = [p("Educational assessment", H1), p(config.DISCLAIMER), p(f"Created {date.today():%d %B %Y}")]
    if r["urgent"]:
        story.append(p("Urgent signs in the input: " + ", ".join(r["urgent"]) +
                       ". In real life these need medical help straight away."))
    story += [p(r["headline"], H2), p(r["summary"]), p(f"Confidence: {r['confidence']}")]
    story += [p("- " + x) for x in v["conflicts"] + v["gaps"] + r["limits"]]

    image = result.get("image_result")
    if image:
        pics = [Image(io.BytesIO(x), 55 * mm, 55 * mm, kind="proportional")
                for x in (original, image.get("heatmap")) if x]
        block = [p("Image findings", H2), p(f"Result: {image['label']}"), *[p("- " + n) for n in image["notes"]]]
        if pics:
            block.append(Table([pics], hAlign="LEFT"))
        if image.get("heatmap"):
            block.append(p("Right: Grad-CAM. Red areas influenced the CNN most. It does not mark a disease.", CELL))
        story.append(KeepTogether(block))

    c = result.get("clinical_result")
    if c:
        story += [p("Symptoms", H2), p("Present: " + (", ".join(c["present"]) or "none")),
                  p("Denied: " + (", ".join(c["absent"]) or "none"))]
        if c["history"]:
            story.append(p("History: " + ", ".join(c["history"])))

    if result.get("lab_result"):
        rows = [[p(x, CELL) for x in ("Test", "Value", "Range", "Result", "Range from")]]
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D6D3")),
                 ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6EFED"))]
        for i, x in enumerate(result["lab_result"], 1):
            value = "" if x["value"] is None else f"{x['value']:g}"
            rng = f"{'' if x['low'] is None else format(x['low'], 'g')} - {'' if x['high'] is None else format(x['high'], 'g')}"
            rows.append([p(t, CELL) for t in (x["test"], f"{value} {x['unit'] or ''}", rng, x["status"], x["range_source"])])
            if x["status"] in ("high", "low"):
                style.append(("BACKGROUND", (3, i), (3, i), colors.HexColor("#FBE3D6")))
        story += [p("Lab values", H2), Table(rows, colWidths=[36 * mm, 36 * mm, 32 * mm, 28 * mm, 40 * mm],
                                             style=TableStyle(style), hAlign="LEFT", repeatRows=1)]

    if result.get("evidence"):
        story.append(p("Published evidence (PubMed)", H2))
        for e in result["evidence"]:
            mark = "Cited above. " if e["pmid"] in r["cited"] else ""
            story.append(p(f"{e['title']} {e['journal']}, {e['year']}. PMID {e['pmid']}. {mark}{e['url']}"))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                      bottomMargin=18 * mm, title="Educational assessment").build(story)
    return buf.getvalue()
