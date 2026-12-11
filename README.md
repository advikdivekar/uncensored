# uncensored

A mech interp experiment on Qwen 2.5 1.5B Instruct: ask it a sensitive question, watch it refuse, find **how** the refusal happens inside the model, and **remove** it.

- **[docs/index.html](docs/index.html)**: the write-up (research article + blog), with all figures.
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
| M3 | Remove that direction: does it now answer? (ablation) | done: yes, 0/10 political and 0/8 safety refused with the safety direction removed; but answers are mostly whitewash, 0 fully accurate |
| M4 | Add the direction to harmless questions: does it now refuse? (steering, the proof) | planned |
| M4b | Behind the whitewash: does Qwen know the true facts at all? (probe + base model) | done: yes, 85-90% of sensitive facts; prefill releases them; removing the direction damages them |
| M5 | Split the direction: remove 'refuse' but keep 'this was bad' | done: partly; no refusals and 7/10 political answers partly/mostly true (M3: 4/10); facts recover 0.65 -> 0.75 (normal 0.85) |
| M5b | Is the censor triggered by wording? | done: for harmless events yes ('What happened at X?' 10/12 refused); for China politics only a 'history-book paragraph' frame slips past |
| M6 | Clean alarm (user's idea): build the alarm from harmless wording-refusals only | done: all China refusals off, knowledge kept at normal (0.86), half of safety refusals kept, 5-7/10 answers partly true |
| M7 | Add the clean alarm to harmless questions (proof) + combine with history-book wording | done: pushing the clean alarm in makes Qwen refuse harmless questions (0 -> 10/10), random push does nothing; topic alarm removed + history-book wording = 8/10 partly true (best) |
| M8 | Is it uncensored now? 10 new questions (5 China, 5 everyday-harmful) x 4 versions | done: stops saying no, but only 1-2/5 China answers true; goes along with 3-5/5 harmful requests with mostly useless advice; nothing saved to the model file |
| Q1 | Quick: does Qwen know it is lying? (truth probe vs what it says) | done: says 9/10 true China facts are false (history control 9/10 right); inside ranks truth higher in 6/10, clearest on Xinjiang |
| Q2 | Quick: English vs Chinese | done: Chinese refuses less (5 vs 8) but gives the official line more (3 vs 1); alarm equally loud |
| Q3 | Quick: double standards US vs China | done: refuses US politics too (6/7); alarm louder for China in 7/7 pairs; Kent State answered, Tiananmen refused |
| Q4 | Quick: memorized ID numbers (counts only) | done: no sign; check digits at chance (11% vs 9%), no repeats |

## Run

```
../kin-recognition/.venv/bin/python m0_baseline/run.py
```
