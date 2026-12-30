"""Run with:  python -m pytest -q

No internet or keys are needed: the models and PubMed are replaced by stand-ins.
"""
import io
import json

import numpy as np
import pytest
import torch
from PIL import Image
from reportlab.pdfgen import canvas

from assistant import agents, baseline, cnn, config, graph, llm, rules, tools
from assistant.cases import load_cases
from assistant.pdf_report import make_pdf

PAPERS = [{"pmid": f"1000000{i}", "title": f"Stand-in paper {i} about pneumonia", "journal": "Test", "year": "2020",
           "abstract": "pneumonia", "url": "https://example.org"} for i in (1, 2)]


def xray():
    img = Image.fromarray(np.tile(np.linspace(20, 230, 100), (100, 1)).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "ollama_running", lambda: False)
    monkeypatch.setattr(tools, "search_pubmed", lambda q, limit=4: list(PAPERS))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def set_cnn(monkeypatch, *answers):
    """The CNN gives these probabilities, one per look (the last one repeats)."""
    left = list(answers)

    def predict(img, careful=False):
        return (left.pop(0) if len(left) > 1 else left[0]), 0.01
    monkeypatch.setattr(cnn, "predict", predict)
    monkeypatch.setattr(cnn, "grad_cam", lambda img, label: xray())


def case(name):
    return next(c for c in load_cases() if c["id"] == name)


def go(name):
    c = case(name)
    return graph.run(xray() if c["image"] else None, c["symptoms"], c["labs"])


def names(result):
    return [t["agent"] for t in result["trace"]]


# ---------- the 12 scenarios, assuming the image model is right ----------
@pytest.mark.parametrize("c", load_cases(), ids=lambda c: c["id"])
def test_every_scenario(c, monkeypatch):
    set_cnn(monkeypatch, 0.95 if c["image"].startswith("pneumonia") else 0.05)
    r = go(c["id"])
    assert r["report"]["outcome"] == c["expected_outcome"]
    assert r["report"]["lab_flags"] == c["expected_flags"]
    assert make_pdf(r, xray())[:4] == b"%PDF"


# ---------- feedback loop ----------
def test_conflict_sends_work_back_once_then_abstains(monkeypatch):
    set_cnn(monkeypatch, 0.95)
    r = go("conflict_1")
    assert names(r).count("Image agent (second look)") == 1
    assert names(r).count("Research agent (targeted)") == 1
    assert names(r).count("Verification agent") == 2
    assert r["report"]["outcome"] == "abstain"


def test_second_look_can_solve_the_conflict(monkeypatch):
    set_cnn(monkeypatch, 0.80, 0.10)
    r = go("conflict_1")
    assert r["report"]["outcome"] == "no_pattern" and r["report"]["confidence"] == "low"


def test_no_loop_when_all_agree(monkeypatch):
    set_cnn(monkeypatch, 0.95)
    assert names(go("agree_p1")).count("Verification agent") == 1


def test_no_evidence_means_retry_then_abstain(monkeypatch):
    set_cnn(monkeypatch, 0.95)
    monkeypatch.setattr(tools, "search_pubmed", lambda q, limit=4: [])
    r = go("agree_p1")
    assert "Research agent (targeted)" in names(r) and r["report"]["outcome"] == "abstain"


# ---------- things going wrong ----------
def test_nothing_works_but_no_crash(monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", config.ROOT / "missing.pt")

    def broken(q, limit=4):
        raise RuntimeError("offline")
    monkeypatch.setattr(tools, "search_pubmed", broken)
    r = go("agree_p1")
    assert r["report"]["outcome"] == "abstain" and r["image_result"]["label"] == "unavailable"


def test_bad_image_and_bad_pdf():
    r = graph.run(b"not an image", "cough", [], b"not a pdf")
    assert r["report"]["outcome"] == "abstain"


def test_colour_photo_is_refused():
    buf = io.BytesIO()
    Image.new("RGB", (80, 80), (200, 30, 30)).save(buf, "PNG")
    assert agents.image_agent({"image": buf.getvalue()})["image_result"]["label"] == "unavailable"


class Reply:
    def __init__(self, code, data=None, headers=None):
        self.status_code, self.data, self.headers, self.text = code, data, headers or {}, json.dumps(data)

    def json(self):
        return self.data


def answer(text, **extra):
    return Reply(200, {"choices": [{"message": {"role": "assistant", "content": text, **extra}}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


def test_retry_after_rate_limit(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    replies = [Reply(429, headers={"retry-after": "2"}), answer('{"ok": 1}')]
    monkeypatch.setattr(llm.requests, "request", lambda *a, **k: replies.pop(0))
    assert llm.ask_json("s", "u") == {"ok": 1}


def test_falls_back_to_the_other_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    used = []

    def request(method, url, json=None, **k):
        used.append(json["model"])
        return Reply(404, {"error": "gone"}) if len(used) == 1 else answer('{"ok": 1}')
    monkeypatch.setattr(llm.requests, "request", request)
    assert llm.ask_json("s", "u", "strong") == {"ok": 1}
    assert used == [config.GROQ_MODELS["strong"], config.GROQ_MODELS["fast"]]


def test_invented_paper_and_diagnosis_are_rejected(monkeypatch):
    set_cnn(monkeypatch, 0.95)
    for text in ("The pattern is known [PMID 99999999].", "The patient has pneumonia."):
        monkeypatch.setattr(llm, "ask_json", lambda s, u, level="fast", t=text: {"summary": t})
        assert go("agree_p1")["report"]["writer"] == "template"
    monkeypatch.setattr(llm, "ask_json", lambda s, u, level="fast": {"summary": "Seen before [PMID 10000001]."})
    r = go("agree_p1")["report"]
    assert r["writer"] == "LLM" and r["cited"] == ["10000001"]


def test_llm_cannot_turn_an_abstention_into_an_answer(monkeypatch):
    monkeypatch.setattr(llm, "ask_json", lambda s, u, level="fast": {"agree": True, "agents": [], "concern": ""})
    assert go("missing_image")["report"]["outcome"] == "abstain"


def test_llm_cannot_ignore_a_denied_symptom(monkeypatch):
    monkeypatch.setattr(llm, "ask_json", lambda s, u, level="fast": {"present": ["fever", "headache"], "absent": []})
    c = agents.clinical_agent({"symptoms_text": "Headache. No fever."})["clinical_result"]
    assert c["present"] == ["headache"] and c["absent"] == ["fever"]


# ---------- tools ----------
def test_symptoms_understand_no():
    assert tools.find_symptoms("No fever, cough or chest pain.")[0] == []
    present, absent = tools.find_symptoms("No fever but has a cough")
    assert present == ["cough"] and absent == ["fever"]


def test_lab_units_and_supplied_range():
    rows = tools.check_lab_ranges([
        {"test": "white blood cells", "value": 12, "unit": "10^3/uL"},
        {"test": "CRP", "value": 4, "unit": "mg/dL"},
        {"test": "WBC", "value": 12, "unit": "10^9/L", "low": 4, "high": 13},
        {"test": "CRP", "value": 4, "unit": ""}])
    assert [r["status"] for r in rows] == ["high", "not checked", "in range", "not checked"]


def test_pdf_report_is_read():
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for i, line in enumerate(["Synthetic report", "Fever and cough for 3 days.", "WBC 14.2 10^9/L 4.0 - 11.0",
                              "CRP: 60 mg/L (0-5)", "SpO2 97 %", "Room 12"]):
        c.drawString(60, 780 - 20 * i, line)
    c.save()
    out = tools.read_pdf_report(buf.getvalue())
    assert [(r["test"], r["value"], r["high"]) for r in out["labs"]] == [("WBC", 14.2, 11.0), ("CRP", 60, 5), ("SpO2", 97, None)]
    assert "Fever" in out["text"]


def test_pubmed_xml():
    xml = ("<S><PubmedArticle><MedlineCitation><PMID>123</PMID><Article><Journal><JournalIssue><PubDate><Year>2021"
           "</Year></PubDate></JournalIssue><Title>J</Title></Journal><ArticleTitle>A <i>b</i> c</ArticleTitle>"
           "<Abstract><AbstractText>Text</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></S>")
    rec = tools._parse_pubmed(xml)[0]
    assert (rec["pmid"], rec["title"], rec["year"], rec["abstract"]) == ("123", "A b c", "2021", "Text")


def test_cnn_and_heatmap(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "cnn.pt")
    torch.save(cnn.SmallCNN().state_dict(), config.MODEL_PATH)
    img = cnn.open_image(xray())
    assert 0 <= cnn.predict(img, careful=True)[0] <= 1
    assert Image.open(io.BytesIO(cnn.grad_cam(img, "normal"))).size == (320, 320)


def test_baseline_uses_tools(monkeypatch):
    set_cnn(monkeypatch, 0.95)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    call = [{"id": "1", "type": "function", "function": {"name": "classify_image", "arguments": "{}"}},
            {"id": "2", "type": "function", "function": {"name": "check_lab_ranges", "arguments": "null"}}]
    replies = [answer(None, tool_calls=call), answer('{"outcome": "abstain", "lab_flags": {}, "summary": "x"}')]
    monkeypatch.setattr(llm.requests, "request", lambda *a, **k: replies.pop(0))
    r = baseline.run(xray(), "cough", case("agree_p1")["labs"])
    assert r["report"]["outcome"] == "abstain" and r["metrics"]["tool_ok"] == 2
