"""The tools the agents can call. Each one is counted in the metrics."""
import io
import re
import xml.etree.ElementTree as ET

import pandas as pd
from pypdf import PdfReader

from . import cnn, config, llm
from .metrics import tool


# ---------- 1. image classifier ----------
def label_for(p):
    if p >= config.UNCERTAIN_HIGH:
        return "pneumonia"
    if p <= config.UNCERTAIN_LOW:
        return "normal"
    return "uncertain"


@tool("classify_image")
def classify_image(data, careful=False):
    p, spread = cnn.predict(cnn.open_image(data), careful)
    return {"label": label_for(p), "p_pneumonia": round(p, 3), "spread": round(spread, 3),
            "method": "CNN, averaged over 9 varied copies" if careful else "CNN, single look"}


@tool("grad_cam")
def grad_cam(data, label):
    return cnn.grad_cam(cnn.open_image(data), label)


# ---------- 2. lab range checker ----------
def _default_ranges():
    table = pd.read_csv(config.DATA / "reference_ranges.csv")
    lookup = {}
    for row in table.to_dict("records"):
        for name in [row["test"], *str(row["aliases"]).split("|")]:
            lookup[name.strip().lower()] = row
    return lookup


def _unit(text):
    """Make different spellings of the same unit equal."""
    u = str(text or "").lower().replace(" ", "").replace("µ", "u").replace("μ", "u").replace("×", "x")
    u = re.sub(r"^x10", "10", u)
    return {"10^3/ul": "10^9/l", "k/ul": "10^9/l", "10*9/l": "10^9/l", "10e9/l": "10^9/l",
            "109/l": "10^9/l"}.get(u, u)


@tool("check_lab_ranges")
def check_lab_ranges(rows):
    """rows: list of {test, value, unit, low, high}. Adds a status to each row.

    The range written on the patient's own report always wins. Our default table is
    only used when no range was supplied, and only when the unit matches.
    """
    out, defaults = [], _default_ranges()
    df = pd.DataFrame(rows, columns=["test", "value", "unit", "low", "high"])
    for col in ("value", "low", "high"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.astype(object).where(df.notna(), None)
    for r in df.to_dict("records"):
        name = str(r["test"] or "").strip()
        if not name:
            continue
        known = defaults.get(name.lower())
        r["test"] = known["test"] if known else name
        r["range_source"] = "supplied"
        if r["low"] is None and r["high"] is None:
            r["range_source"] = "none"
            if known:
                if not r["unit"]:
                    r["range_source"] = "unit missing"
                elif _unit(r["unit"]) != _unit(known["unit"]):
                    r["range_source"] = "unit does not match"
                else:
                    r.update(low=known["low"], high=known["high"], range_source="default table")
        if r["value"] is None or (r["low"] is None and r["high"] is None):
            r["status"] = "not checked"
        elif r["low"] is not None and r["value"] < r["low"]:
            r["status"] = "low"
        elif r["high"] is not None and r["value"] > r["high"]:
            r["status"] = "high"
        else:
            r["status"] = "in range"
        out.append(r)
    return out


# ---------- 3. PDF report reader ----------
NUM = r"(\d+(?:\.\d+)?)"
LAB_LINE = re.compile(
    rf"^\s*(?P<test>[A-Za-z][A-Za-z0-9 \-]*?)\s*[:|]?\s+{NUM}\s*(?P<unit>%|[A-Za-z0-9^*µμ]+/[A-Za-z0-9]+)?"
    rf"(?:\s*\(?\s*(?:ref(?:erence)?\.?:?\s*)?{NUM}\s*(?:-|–|to)\s*{NUM}\)?)?\s*$", re.I)


@tool("read_pdf_report")
def read_pdf_report(data):
    """Pull the text and the lab rows out of a PDF. Scanned PDFs have no text to read."""
    reader = PdfReader(io.BytesIO(data))
    text = "\n".join((page.extract_text() or "") for page in reader.pages[:10])
    if len(text.strip()) < 20:
        raise ValueError("no readable text in this PDF (it may be a scan)")
    known, labs, other = _default_ranges(), [], []
    for line in text.splitlines():
        m = LAB_LINE.match(line)
        # Accept the line if the test is one we know, or if it has its own range.
        if m and (m["test"].strip().lower() in known or m.group(4)):
            labs.append({"test": m["test"].strip(), "value": float(m.group(2)), "unit": m["unit"] or "",
                         "low": float(m.group(4)) if m.group(4) else None,
                         "high": float(m.group(5)) if m.group(5) else None})
        else:
            other.append(line)
    return {"text": "\n".join(other).strip()[:4000], "labs": labs}


# ---------- 4. PubMed search ----------
@tool("search_pubmed")
def search_pubmed(query, limit=4):
    """Search PubMed through the official E-utilities. Returns real records only."""
    common = {"tool": "student_medical_assistant", "db": "pubmed"}
    if config.env("NCBI_EMAIL"):
        common["email"] = config.env("NCBI_EMAIL")

    def call():
        ids = llm.http("GET", config.PUBMED_URL + "/esearch.fcgi", timeout=30, params={
            **common, "term": f"({query}) AND english[la] AND hasabstract", "retmode": "json",
            "retmax": limit, "sort": "relevance"}).json()["esearchresult"].get("idlist", [])
        if not ids:
            return []
        xml = llm.http("GET", config.PUBMED_URL + "/efetch.fcgi", timeout=30, params={
            **common, "id": ",".join(ids), "retmode": "xml"}).text
        return _parse_pubmed(xml)

    records, _ = llm.cached({"pubmed": query, "limit": limit}, call)
    return records


def _parse_pubmed(xml):
    records = []
    for art in ET.fromstring(xml).iter("PubmedArticle"):
        def text(path):
            node = art.find(path)
            return "".join(node.itertext()).strip() if node is not None else ""
        pmid = text("MedlineCitation/PMID")
        abstract = " ".join("".join(a.itertext()) for a in art.iter("AbstractText"))
        date = text(".//JournalIssue/PubDate/Year") or text(".//JournalIssue/PubDate/MedlineDate")[:4]
        records.append({"pmid": pmid, "title": text(".//ArticleTitle"), "journal": text(".//Journal/Title"),
                        "year": date, "abstract": abstract[:900],
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"})
    return records


# ---------- symptom rules (used when no LLM is available) ----------
SYMPTOMS = {
    "fever": r"fever|febrile|high temperature", "chills": r"chills|rigors",
    "cough": r"cough\w*", "sputum": r"sputum|phlegm|productive cough",
    "shortness of breath": r"short(?:ness)? of breath|breathless\w*|dyspn\w+|difficulty breathing",
    "chest pain": r"chest pain|pleuritic", "crackles": r"crackles|rales",
    "fatigue": r"fatigue|tired\w*", "wheeze": r"wheez\w+", "headache": r"headache",
    "confusion": r"confus\w+", "blue lips": r"blue lips|cyanosis",
    "coughing blood": r"h(?:a)?emoptysis|coughing(?: up)? blood",
}
_NEGATION = r"\b(?:no|not|denies|denied|without|never)\b"
_RESTART = r"\b(?:but|however|has|have|reports|complains|presents|with)\b"


def find_symptoms(text):
    """Keyword search that understands 'no fever or cough'. Returns (present, absent)."""
    present, absent = [], []
    for sentence in re.split(r"[.;\n]", (text or "").lower()):
        for name, pattern in SYMPTOMS.items():
            for m in re.finditer(rf"\b(?:{pattern})\b", sentence):
                before = sentence[:m.start()]
                neg = [n.end() for n in re.finditer(_NEGATION, before)]
                restart = [n.end() for n in re.finditer(_RESTART, before)]
                denied = bool(neg) and (not restart or restart[-1] < neg[-1])
                (absent if denied else present).append(name)
    present = list(dict.fromkeys(present))
    return present, [a for a in dict.fromkeys(absent) if a not in present]
