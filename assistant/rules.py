"""Fixed safety checks in plain Python. The LLM cannot switch these off."""
import re

RESPIRATORY = {"cough", "sputum", "shortness of breath", "chest pain", "crackles", "coughing blood"}
SYSTEMIC = {"fever", "chills"}
INFECTION_LABS = {"WBC", "Neutrophils", "CRP", "Procalcitonin"}
URGENT = {"confusion", "blue lips", "coughing blood"}


def symptom_signal(clinical):
    """Do the symptoms fit a lung infection? supports / against / unclear / missing"""
    if not clinical or not (clinical["present"] or clinical["absent"] or clinical.get("no_symptoms")):
        return "missing"
    present = set(clinical["present"])
    resp, sysm = present & RESPIRATORY, present & SYSTEMIC
    if (resp and sysm) or len(resp) >= 3:
        return "supports"
    return "unclear" if resp or sysm else "against"


def lab_signal(labs):
    checked = [r for r in labs or [] if r["status"] != "not checked"]
    if not checked:
        return "missing"
    markers = [r for r in checked if r["test"] in INFECTION_LABS]
    if not markers:
        return "unclear"
    return "supports" if any(r["status"] == "high" for r in markers) else "against"


def check_agreement(image, clinical, labs, evidence):
    """Compare all findings. Returns signals, conflicts and what is missing."""
    img = (image or {}).get("label", "unavailable")
    sym, lab = symptom_signal(clinical), lab_signal(labs)
    clear = {s for s in (sym, lab) if s in ("supports", "against")}

    conflicts, gaps = [], []
    if img == "pneumonia" and clear == {"against"}:
        conflicts.append("The image suggests pneumonia, but the symptoms and labs do not fit an infection.")
    if img == "normal" and clear == {"supports"}:
        conflicts.append("The image looks normal, but the symptoms and labs fit an infection.")
    if img == "unavailable":
        gaps.append("No usable image finding.")
    if img == "uncertain":
        gaps.append("The image finding is uncertain.")
    if sym == "missing":
        gaps.append("No symptom information.")
    if lab == "missing":
        gaps.append("No lab value could be checked against a range.")
    if not evidence:
        gaps.append("No published evidence was retrieved.")
    return {"signals": {"image": img, "symptoms": sym, "labs": lab},
            "conflicts": conflicts, "gaps": gaps, "mixed": len(clear) == 2}


def urgent_signs(clinical, labs):
    found = sorted(URGENT & set((clinical or {}).get("present", [])))
    for r in labs or []:
        if r["test"] == "SpO2" and r["value"] is not None and r["value"] < 92:
            found.append(f"oxygen saturation {r['value']:g}%")
    return found


def bad_wording(text):
    """True if the text sounds like a diagnosis or a treatment order."""
    return bool(re.search(
        r"\b(?:you have|the patient has|patient is suffering|is diagnosed|diagnosis is|confirms? (?:the )?"
        r"(?:diagnosis|pneumonia)|prescribe|should take|start (?:antibiotic|treatment)\w*)\b", text or "", re.I))


def split_citations(text, evidence):
    """Return (PMIDs that we really retrieved, invented PMIDs)."""
    real = {e["pmid"] for e in evidence or []}
    places = re.findall(r"\[([^\]]*)\]|PMID:?\s*(\d+)", text or "")
    cited = dict.fromkeys(re.findall(r"\b\d{6,9}\b", " ".join(a or b for a, b in places)))
    return [c for c in cited if c in real], [c for c in cited if c not in real]


def on_topic(paper):
    """Keep only papers that are really about lungs, chest images or respiratory infection."""
    return bool(re.search(r"pneumonia|chest|lung|pulmonary|respiratory", paper["title"] + " " + paper["abstract"], re.I))
