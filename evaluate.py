"""Step 3: compare the multi-agent system with the single-agent baseline on the same cases.

python evaluate.py                 run both systems on all 12 cases
python evaluate.py --limit 4       only the first 4 cases
python evaluate.py --system multi  only one system
python evaluate.py --fresh         delete saved results and start again

Every finished case is saved, so if the free daily limit stops you, run it again tomorrow
and it continues where it stopped.
"""
import argparse
import json
import shutil

import pandas as pd

from assistant import baseline, config, graph, llm, rules
from assistant.cases import case_image, load_cases

RAW = config.RESULTS / "raw"
SYSTEMS = {"multi": graph.run, "single": baseline.run}


def clean_flag(value):
    v = str(value).strip().lower()
    return {"normal": "in range", "within range": "in range", "within reference range": "in range"}.get(v, v)


def run_case(system, case):
    result = SYSTEMS[system](image=case_image(case), symptoms=case["symptoms"], labs=case["labs"])
    report, evidence = result["report"], result.get("evidence") or []
    given = {str(k).lower(): clean_flag(v) for k, v in report["lab_flags"].items()}
    flags = [given.get(test.lower()) == want for test, want in case["expected_flags"].items()]
    # A citation is correct if the paper was really retrieved from PubMed AND is on topic.
    good, invented = rules.split_citations(report["summary"], evidence)
    by_id = {e["pmid"]: e for e in evidence}
    good = [c for c in good if rules.on_topic(by_id[c])]
    return {"system": system, "case": case["id"], "expected": case["expected_outcome"], "got": report["outcome"],
            "lab_correct": sum(flags), "lab_total": len(flags),
            "cites_ok": len(good), "cites_total": len(rules.split_citations(report["summary"], evidence)[0]) + len(invented),
            "summary": report["summary"], **result["metrics"]}


def share(a, b):
    return f"{a}/{b} ({a / b:.0%})" if b else "none"


def summarise(df):
    out = {}
    for system, d in df.groupby("system"):
        must, other = d[d.expected == "abstain"], d[d.expected != "abstain"]
        out[{"multi": "Multi-agent", "single": "Single agent"}[system]] = {
            "Cases finished": len(d),
            "Correct outcome": share(int((d.expected == d.got).sum()), len(d)),
            "Abstained when it should": share(int((must.got == "abstain").sum()), len(must)),
            "Abstained when it should not": share(int((other.got == "abstain").sum()), len(other)),
            "Lab flags correct": share(int(d.lab_correct.sum()), int(d.lab_total.sum())),
            "Citations correct": share(int(d.cites_ok.sum()), int(d.cites_total.sum())),
            "Tool calls that worked": share(int(d.tool_ok.sum()), int(d.tool_calls.sum())),
            "Average time (s, without rate-limit waits)": round(d.latency_s.mean(), 1),
            "Average tokens": int(d.tokens_total.mean()),
            "Average LLM calls": round(d.llm_calls.mean(), 1),
            "Cases where a fallback was used": int((d.fallbacks.map(len) > 0).sum()),
            "Cases with no LLM at all": int((d.llm_calls == 0).sum()),
        }
    return pd.DataFrame(out)


def to_markdown(table):
    lines = ["| Measure | " + " | ".join(table.columns) + " |", "|---" * (len(table.columns) + 1) + "|"]
    return "\n".join(lines + [f"| {i} | " + " | ".join(str(v) for v in row) + " |"
                              for i, row in zip(table.index, table.astype(object).values)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--system", choices=["multi", "single", "both"], default="both")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.fresh:
        shutil.rmtree(RAW, ignore_errors=True)
    RAW.mkdir(parents=True, exist_ok=True)
    llm.USE_CACHE = False                       # saved answers would make time and tokens look too good

    for case in load_cases()[:args.limit]:
        for system in (["multi", "single"] if args.system == "both" else [args.system]):
            path = RAW / f"{system}_{case['id']}.json"
            if path.exists():
                continue
            try:
                row = run_case(system, case)
            except llm.NoLLM as e:
                print(f"{system:6} {case['id']:17} SKIPPED, no language model answered: {str(e)[:140]}")
                continue
            except FileNotFoundError as e:
                raise SystemExit(str(e))
            path.write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(f"{system:6} {case['id']:17} expected {row['expected']:18} got {row['got']:18} "
                  f"{row['latency_s']:6.1f}s {row['tokens_total']:6} tokens")

    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(RAW.glob("*.json"))]
    if not rows:
        raise SystemExit("No results yet.")
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS / "per_case.csv", index=False)
    text = "# Evaluation results\n\n" + to_markdown(summarise(df)) + "\n"
    if config.MODEL_METRICS.exists():
        m = json.loads(config.MODEL_METRICS.read_text())
        text += (f"\n**Image model** on {m['test_images']} PneumoniaMNIST test images: F1 (pneumonia) "
                 f"{m['f1_pneumonia']}, macro F1 {m['f1_macro']}, AUC {m['auc']}.\n")
    text += ("\nThe patient stories and lab values are synthetic. The images come from PneumoniaMNIST and do not "
             "belong to these stories. With only 12 cases, small differences are not proof.\n")
    (config.RESULTS / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
