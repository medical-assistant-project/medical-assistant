# How to explain this project

## In one sentence

Several small agents each study one part of a case, a verifier checks if they agree, and the system says "I don't know" when they don't.

## Follow one example

Use the example **"Image and patient disagree"**. The X-ray looks like pneumonia, but the person feels well and the labs are fine.

1. **Orchestrator** sees an image, symptoms and labs, so it starts three agents.
2. **Image agent** asks our CNN and Gemini. Result: pneumonia.
3. **Clinical agent** reads the text. Result: no fever, no cough.
4. **Lab agent** compares the numbers with their ranges. Result: all in range.
5. **Research agent** searches PubMed for papers.
6. **Verifier** compares everything. The image says yes, the person and the labs say no. That is a **conflict**.
7. The verifier **sends the work back**: a second, more careful look at the image, and a new search about this exact problem.
8. **Verifier** checks again. If the image now looks normal, the conflict is solved. If not, the report **abstains**.
9. **Report agent** writes the result.

Steps 7 and 8 are the "agentic" part: the path changes because of what was found.
(This is what happens if the CNN reads that image as pneumonia. After training, run it once yourself before a demo.)

## Where each requirement is

| The brief asks for | Where it is |
|---|---|
| Orchestrator + at least 4 agents | `agents.py`: orchestrator + 6 agents |
| 3 data types | Image, text, lab values (and PDF) |
| 4 callable tools | `tools.py`: `classify_image`, `check_lab_ranges`, `read_pdf_report`, `search_pubmed` (and `grad_cam`) |
| Shared state | `State` in `graph.py` |
| Conditional routing | `after_orchestrator` and `after_verifier` in `graph.py` |
| Verification loop | `verifier` -> `second_look` -> `research` -> `verifier` |
| Retry | `http` in `llm.py`: up to 3 tries, waits if the limit is reached |
| Fallback | Groq -> other Groq model -> Ollama -> simple rules |
| Interactive UI | `app.py` |
| Baseline, time, tokens, tool success | `baseline.py`, `metrics.py`, `evaluate.py` |

## Questions your doctor may ask

**Why not use one agent?**
We test exactly that. The single agent has the same tools but nobody checks its work. `results/summary.md` shows the difference on the same 12 cases. Our system uses more calls and more tokens, and that is the price of checking.

**Why does the lab agent have no LLM?**
Comparing 15.2 with 11.0 is simple maths. Python never gets it wrong, and an LLM might.

**Can the LLM make something up?**
It can try. Three checks stop the main risks: a paper number that did not come from our PubMed search is rejected, wording that sounds like a diagnosis is rejected, and the outcome is decided by fixed rules before the LLM writes. The checks do not catch every possible wrong sentence.

**What does "abstain" mean, and when does it happen?**
The system refuses to give an overall answer. It happens when the image, symptoms or labs are missing, when the image is uncertain, when the findings still conflict after the second look, or when no paper was found.

**What is different in the second look?**
The first look uses the image once. The second one uses 9 slightly changed copies (moved, brighter, darker) and averages the answers. Gemini also gets a question about the conflict.

**What is Grad-CAM?**
A heatmap that shows which part of the image pushed the CNN to its answer. It explains the model. It does not mark a disease.

**What is F1, and why not only accuracy?**
The dataset has many more pneumonia images than normal ones, so a lazy model that always says "pneumonia" still gets good accuracy. F1 combines two things: how many alarms were right, and how many pneumonia images were found. **Macro F1** averages this over both classes, so a lazy model is exposed.

**How did you avoid cheating in training?**
We train on the training images, choose the best epoch on the validation images, and use the test images only once, for the final score.

**Is the confidence a real probability?**
No. "Low" and "moderate" come from simple rules: do all parts agree, did both image models answer, are there at least two papers. We never say "high".

## Be honest about the limits

- The patient stories and labs are invented. The images are from PneumoniaMNIST and do not belong to those stories.
- The images are only 64 x 64 pixels, and all come from one dataset of children's X-rays. Results on other X-rays can be much worse, and our stories mostly describe adults.
- 12 cases is a small test. It shows how the system behaves, but it does not prove it is better in general.
- We wrote the 12 cases and the rules ourselves, which favours our system in the comparison.
- The default lab ranges are typical adult values. Real ranges differ between labs, so the range on the report always wins.
- The system only knows one question: does this look like pneumonia or not?
