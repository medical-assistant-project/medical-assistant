"""Step 2: the interface.   Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from assistant import config, graph, llm
from assistant.cases import case_image, load_cases
from assistant.pdf_report import make_pdf

st.set_page_config(page_title="Medical Assistant", page_icon="🩻", layout="wide")
EMPTY = pd.DataFrame([{"test": "", "value": None, "unit": "", "low": None, "high": None}])
COLUMNS = {"test": "Test", "value": st.column_config.NumberColumn("Value"), "unit": "Unit",
           "low": st.column_config.NumberColumn("Range low"), "high": st.column_config.NumberColumn("Range high")}

with st.sidebar:
    st.header("What is ready")
    for name, ready, hint in [
            ("Groq (text agents)", bool(config.env("GROQ_API_KEY")), "add GROQ_API_KEY to .env"),
            ("Gemini (image opinion)", bool(config.env("GEMINI_API_KEY")), "add GEMINI_API_KEY to .env"),
            ("Local image model (CNN)", config.MODEL_PATH.exists(), "run python train_cnn.py"),
            ("Ollama (optional backup)", llm.ollama_running(), "not running, that is fine")]:
        st.markdown(f"{'✅' if ready else '⚪'} **{name}**" + ("" if ready else f"  \n{hint}"))
    st.caption("Without any language model, the agents use simple built-in rules.")

st.title("Medical Assistant")
st.warning(config.DISCLAIMER, icon="⚠️")

# ---------------- inputs ----------------
cases = {c["title"]: c for c in load_cases()}
pick = st.selectbox("Start from a synthetic example, or enter your own", ["My own input", *cases])
case, sample = cases.get(pick), None
if case:
    try:
        sample = case_image(case)
    except FileNotFoundError as e:
        st.info(str(e))
    st.caption("The story and labs are invented. The image is from PneumoniaMNIST and is not this person's image.")

left, right = st.columns([1, 2], gap="large")
with left:
    st.subheader("1. Chest X-ray")
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"], key=f"img{pick}")
    image = upload.getvalue() if upload else sample
    if image:
        st.image(image, width=220)
with right:
    st.subheader("2. Symptoms")
    symptoms = st.text_area("Describe the symptoms", case["symptoms"] if case else "", key=f"sym{pick}", height=90,
                            placeholder="Example: fever and cough for 3 days, no chest pain")
    st.subheader("3. Lab results")
    table = pd.DataFrame(case["labs"]) if case and case["labs"] else EMPTY
    labs = st.data_editor(table, column_config=COLUMNS, num_rows="dynamic", key=f"lab{pick}", width="stretch",
                          hide_index=True)
    pdf = st.file_uploader("Or add a PDF report (text and lab rows are read from it)", type="pdf", key=f"pdf{pick}")
st.caption("Use only public or invented data. Text and images are sent to Groq and Gemini when their keys are set.")

if st.button("Analyse", type="primary"):
    rows = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in labs.to_dict("records")]
    rows = [r for r in rows if str(r["test"] or "").strip()]
    if not (image or symptoms.strip() or rows or pdf):
        st.error("Add at least one input first.")
        st.stop()
    with st.status("The agents are working...", expanded=True) as status:
        result = graph.run(image, symptoms, rows, pdf.getvalue() if pdf else None,
                           on_step=lambda e: st.markdown(f"**{e['agent']}**: {e['text']}"))
        status.update(label="Finished", state="complete", expanded=False)
    st.session_state.done = {"result": result, "image": image, "for": pick}

# ---------------- results ----------------
done = st.session_state.get("done")
if done and done["for"] == pick:
    result = done["result"]
    r, v, img = result["report"], result["verification"], result.get("image_result")
    st.divider()
    if r["urgent"]:
        st.error("Urgent signs in the input: " + ", ".join(r["urgent"]) +
                 ". In real life these need medical help straight away.", icon="🚨")
    st.header(r["headline"])
    st.write(r["summary"])
    if r["confidence"] != "none":
        st.write(f"**Confidence:** {r['confidence']}")
    for line in v["conflicts"] + v["gaps"] + r["limits"]:
        st.markdown(f"- {line}")
    st.download_button("Download PDF report", make_pdf(result, done["image"]), "educational_report.pdf", "application/pdf")

    t_find, t_evid, t_steps, t_num = st.tabs(["Findings", "Evidence", "What the agents did", "Numbers"])
    with t_find:
        a, b = st.columns([2, 3], gap="large")
        with a:
            st.subheader("Image")
            if img:
                st.write(f"**Result:** {img['label']}")
                for n in img["notes"]:
                    st.markdown(f"- {n}")
                if img.get("heatmap"):
                    st.image(img["heatmap"], width=260,
                             caption=f"Grad-CAM: red areas pushed the CNN towards \"{img['heatmap_label']}\". "
                                     "It does not mark a disease.")
            else:
                st.write("No image was given.")
        with b:
            st.subheader("Symptoms")
            c = result.get("clinical_result")
            if c:
                st.write("**Present:** " + (", ".join(c["present"]) or "none"))
                st.write("**Denied:** " + (", ".join(c["absent"]) or "none"))
                if c["history"]:
                    st.write("**History:** " + ", ".join(c["history"]))
            else:
                st.write("No symptoms were given.")
            st.subheader("Labs")
            if result.get("lab_result"):
                d = pd.DataFrame(result["lab_result"])[["test", "value", "unit", "low", "high", "status", "range_source"]]
                d.columns = ["Test", "Value", "Unit", "Low", "High", "Result", "Range from"]
                st.dataframe(d.style.format({"Value": "{:g}", "Low": "{:g}", "High": "{:g}"}, na_rep="").map(
                    lambda x: "background-color:#FBE3D6;color:#7A2E0E" if x in ("high", "low") else "", subset=["Result"]),
                    hide_index=True, width="stretch")
            else:
                st.write("No labs were given.")
    with t_evid:
        if not result.get("evidence"):
            st.write("No papers were retrieved.")
        for e in result.get("evidence", []):
            tag = " (cited in the summary)" if e["pmid"] in r["cited"] else ""
            st.markdown(f"**[{e['title']}]({e['url']})**{tag}  \n{e['journal']}, {e['year']}. PMID {e['pmid']}")
    with t_steps:
        for i, e in enumerate(result["trace"], 1):
            st.markdown(f"{i}. **{e['agent']}**: {e['text']}")
    with t_num:
        m = result["metrics"]
        cols = st.columns(4)
        cols[0].metric("Time", f"{m['latency_s']} s")
        cols[1].metric("Tokens", f"{m['tokens_total']:,}")
        cols[2].metric("LLM calls", m["llm_calls"])
        cols[3].metric("Tool calls that worked", f"{m['tool_ok']} of {m['tool_calls']}")
        for f in m["fallbacks"]:
            st.markdown(f"- Fallback used: {f}")
