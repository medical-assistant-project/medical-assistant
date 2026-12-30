# Intelligent Medical Assistant

**Team**
- Wafaa Hussein, 231000517
- Mariam Rauf, 231000552

A team of AI agents studies a chest X-ray, symptoms and lab results, then writes an **educational** report with evidence and uncertainty. It is not a diagnosis tool. Use public or invented data only.

## How it works

```
X-ray + symptoms + labs (or PDF)
        |
   Orchestrator
        |
Image agent | Clinical agent | Lab agent      (at the same time)
        |
  Research agent (PubMed)
        |
 Verification agent ---- conflict? ----> second image look + targeted search ----> back to verification
        |
   Report agent  ->  answer, or "abstained" when the evidence is not enough
```

Built with LangGraph, Groq (GPT-OSS), Gemini Flash, PyTorch, PubMed E-utilities, Streamlit and ReportLab.

## Results

Both systems ran on the same 12 synthetic cases, with the same tools.

| Measure | Multi-agent | Single agent |
|---|---|---|
| Correct outcome | 11/12 (92%) | 6/12 (50%) |
| Abstained when it should | 6/6 | 1/6 |
| Abstained when it should not | 1/6 | 1/6 |
| Lab flags correct | 30/30 | 30/30 |
| Citations real and on topic | 15/15 | 5/14 |
| Tool calls that worked | 62/62 | 27/27 |
| Average time (without rate-limit waits) | 74.5 s | 5.0 s |
| Average tokens | 4455 | 2366 |

Image model on the 624 PneumoniaMNIST test images: F1 (pneumonia) 0.882, macro F1 0.798, AUC 0.983.

Checking costs more time and tokens, but the multi-agent system knows when to say "I don't know".

**Limits**
- The CNN gives many false alarms: about 104 of the 234 normal test images were called pneumonia.
- Gemini 3.8 Flash was busy or over its free quota in the evaluation, so the backup, Gemini 3.5 Flash-Lite, answered. This also made some cases slow.
- We wrote the 12 cases and the abstention rules ourselves, which favours our system. 12 cases is a small test.
- The citation check confirms that a paper is real and on topic, not that it supports the sentence.
- The patient stories and labs are invented. The images are from PneumoniaMNIST and do not belong to these stories.

## Set it up (once)

You need Python 3.10 or newer. Open a terminal **inside this folder**.

1. Make a private Python environment.
   - Windows: `python -m venv .venv` then `.venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
2. Install the libraries: `pip install -r requirements.txt`
3. Copy `.env.example`, name the copy `.env`, and paste your two free keys:
   - Groq: https://console.groq.com/keys
   - Gemini: https://aistudio.google.com/apikey
4. Train the image model: `python train_cnn.py`
   This downloads the X-ray dataset, trains, prints the test F1 score, and saves 12 sample images. You can skip it if `models/cnn.pt` is already there.

## Use it

| What | Command |
|---|---|
| Open the app | `streamlit run app.py` |
| Compare with the single agent | `python evaluate.py` |
| Run the automatic tests | `python -m pytest -q` |

In the app, pick an example from the list and press **Analyse**. To try a PDF, choose "My own input" and upload `data/sample_report.pdf`.

`evaluate.py` writes `results/summary.md` and `results/per_case.csv`. It saves each finished case, so if the free daily limit stops you, run the same command the next day and it continues. After changing code, use `--fresh`.

## If something goes wrong

| You see | Do this |
|---|---|
| `python` is not found (Windows) | Use `py` instead of `python` |
| Activating is blocked in PowerShell | Use the Command Prompt (cmd) instead |
| "model not found" or 404 in the Numbers tab | The free model changed. Put the new name in `.env` |
| "daily free limit reached" | Wait until tomorrow, or start Ollama. The app still works with simple rules |
| Dataset download fails | Check the internet connection and run `python train_cnn.py` again |
| "No published evidence was retrieved" | PubMed was unreachable, so the system abstains on purpose |

## Files

| File | Job |
|---|---|
| `app.py` | The interface |
| `train_cnn.py` | Trains the image model and measures F1 |
| `evaluate.py` | Multi-agent against single-agent comparison |
| `assistant/graph.py` | The workflow, shared state and routing |
| `assistant/agents.py` | The orchestrator and the six agents |
| `assistant/tools.py` | Image classifier, lab checker, PDF reader, PubMed search |
| `assistant/rules.py` | Safety checks the LLM cannot switch off |
| `assistant/llm.py` | Groq, Gemini and Ollama, with retries and fallbacks |
| `assistant/cnn.py` | The CNN and Grad-CAM |
| `assistant/baseline.py` | The single agent we compare against |
| `data/cases.json` | 12 synthetic scenarios with expected answers |

Read `GUIDE.md` to understand and explain the project.

## Data

X-ray images: [MedMNIST](https://medmnist.com/) (PneumoniaMNIST). Papers: [PubMed](https://pubmed.ncbi.nlm.nih.gov/).
