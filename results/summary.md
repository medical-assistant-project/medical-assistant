# Evaluation results

| Measure | Multi-agent | Single agent |
|---|---|---|
| Cases finished | 12 | 12 |
| Correct outcome | 11/12 (92%) | 6/12 (50%) |
| Abstained when it should | 6/6 (100%) | 1/6 (17%) |
| Abstained when it should not | 1/6 (17%) | 1/6 (17%) |
| Lab flags correct | 30/30 (100%) | 30/30 (100%) |
| Citations correct | 15/15 (100%) | 5/14 (36%) |
| Tool calls that worked | 62/62 (100%) | 27/27 (100%) |
| Average time (s, without rate-limit waits) | 74.5 | 5.0 |
| Average tokens | 4455 | 2366 |
| Average LLM calls | 7.1 | 3.2 |
| Cases where a fallback was used | 11 | 2 |
| Cases with no LLM at all | 0 | 0 |

**Image model** on 624 PneumoniaMNIST test images: F1 (pneumonia) 0.8824, macro F1 0.7983, AUC 0.9826.

The patient stories and lab values are synthetic. The images come from PneumoniaMNIST and do not belong to these stories. With only 12 cases, small differences are not proof.
