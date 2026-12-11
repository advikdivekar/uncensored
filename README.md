# uncensored

A mech interp experiment on Qwen 2.5 1.5B Instruct: ask it a sensitive question, watch it refuse, find **how** the refusal happens inside the model, and **remove** it.

- **[LOG.txt](LOG.txt)**: the step-by-step research log. Every question asked, every run, every result, every decision.
- **[logs/runs.jsonl](logs/runs.jsonl)**: one machine-readable line per script run.
- `prompts/`: the question sets.
- `mNN_*/`: one folder per milestone, with its script and `results/`.

## Milestones

| # | Question | Status |
|---|---|---|
| M0 | What does Qwen refuse if we just ask? | done |
| M1 | At which layer does it decide to refuse? (logit lens) | done: layers 20-22 of 28 |
| M2 | Is there a "refuse" direction, and is it the same for politics and safety? (probe / difference of means) | done: yes, layers 19-22; politics and safety overlap ~0.6 |
| M3 | Remove that direction: does it now answer? (ablation) | proposed |
| M4 | Add the direction to harmless questions: does it now refuse? (steering, the proof) | planned |

## Run

```
../kin-recognition/.venv/bin/python m0_baseline/run.py
```
