"""The single-agent baseline: ONE model, the same tools, no verifier, no second look.

We compare the multi-agent system against this one.
"""
import json

from . import agents, llm, metrics, tools

TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": p, "required": list(p)}}} for n, d, p in [
    ("classify_image", "Classify the uploaded chest X-ray (normal / pneumonia / uncertain).", {}),
    ("check_lab_ranges", "Flag the supplied lab values that are outside their ranges.", {}),
    ("read_pdf_report", "Read the uploaded PDF report.", {}),
    ("search_pubmed", "Search PubMed for papers.", {"query": {"type": "string"}})]]

PROMPT = (
    "You are an educational medical assistant (not for diagnosis). Use the tools to study the chest X-ray, "
    "symptoms and labs, and to find published evidence. If the information is incomplete or contradictory you "
    "may abstain. When finished, answer with one JSON object only: "
    '{"outcome": "pneumonia_pattern" | "no_pattern" | "abstain", '
    '"lab_flags": {"test name": "high" | "low" | "in range" | "not checked"}, '
    '"summary": "3 to 5 simple sentences that cite papers like [PMID 12345678]"}')


def run(image=None, symptoms="", labs=None, pdf=None, max_steps=6):
    m = metrics.new_run()
    labs, evidence = list(labs or []), []

    def use(name, args):
        if name == "classify_image":
            if not image:
                return "No image was supplied."
            return tools.classify_image(image)
        if name == "check_lab_ranges":
            return tools.check_lab_ranges(labs) if labs else "No labs were supplied."
        if name == "read_pdf_report":
            if not pdf:
                return "No PDF was supplied."
            report = tools.read_pdf_report(pdf)
            labs.extend(r for r in report["labs"] if r not in labs)
            return report
        if name == "search_pubmed":
            found = tools.search_pubmed(str(args.get("query", "pneumonia chest radiograph")))
            evidence.extend(e for e in found if e["pmid"] not in {x["pmid"] for x in evidence})
            return [{**e, "abstract": e["abstract"][:400]} for e in found]
        return f"Unknown tool: {name}"

    supplied = [n for n, x in [("image", image), ("symptoms", symptoms), ("labs", labs), ("pdf", pdf)] if x]
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": f"Supplied inputs: {', '.join(supplied)}.\n"
                                            f"Symptoms: {symptoms or 'none given'}\nLabs: {json.dumps(labs)}"}]
    answer = {}
    for step in range(max_steps):
        last = step == max_steps - 1
        if last:
            messages.append({"role": "user", "content": "Stop using tools and give the final JSON now."})
        reply = llm.chat(messages, level="strong", tools=None if last else TOOLS)
        calls = reply.get("tool_calls")
        if not calls or last:
            try:
                answer = llm.parse_json(reply.get("content"))
            except ValueError:
                answer = {}
            break
        messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": calls})
        for c in calls:
            try:
                result = use(c["function"]["name"], json.loads(c["function"].get("arguments") or "{}") or {})
            except Exception as e:
                result = f"Tool error: {e}"
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)[:5000]})

    outcome = answer.get("outcome")
    flags = answer.get("lab_flags")
    return {"report": {"outcome": outcome if outcome in agents.OUTCOMES else "no valid answer",
                       "summary": str(answer.get("summary", "")),
                       "lab_flags": flags if isinstance(flags, dict) else {}},
            "evidence": evidence, "metrics": m.summary()}
