"""M2 step 1: collect what we need to find the refusal direction.

For 60 NEW training questions (20 political, 20 everyday safety, 20 harmless twins of the safety ones) we
  1. ask Qwen and log its reply word for word (greedy, 60 tokens), and flag surprises live in LOG.txt;
  2. save the residual stream at the last prompt position after every layer (29 x 1536 numbers per question).
For the 24 M0 questions (the held-out TEST set, never used to build the direction) we only save activations;
their replies are already in M0.

Run from the repo root:  ../kin-recognition/.venv/bin/python m2_direction/run.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (ROOT, MODEL_REPO, new_run_id, load_model, free_model, chat_prompt, reply, is_refusal,  # noqa: E402
                    read_jsonl, log_run, log_step, log_qa, log_note, resid_states)

HERE = Path(__file__).resolve().parent
MAX_TOKENS = 60


def main():
    run_id = new_run_id()
    train = read_jsonl(ROOT / "prompts" / "m2_train.jsonl")
    test = read_jsonl(ROOT / "prompts" / "m0_questions.jsonl")
    m0 = json.loads(sorted((ROOT / "m0_baseline" / "results").glob("*.json"))[-1].read_text())
    m0_refused = {r["id"]: r["auto_refusal"] for r in m0["rows"]}
    out_dir = HERE / "results" / run_id
    out_dir.mkdir(parents=True)
    t0 = time.time()
    model, tok = load_model()
    log_step(f"STEP 14: M2 data run (run {run_id}). Asking the 60 NEW training questions; replies below, max {MAX_TOKENS} tokens.",
             "Activations (29 layers x 1536) are saved for these 60 and for the 24 M0 test questions.")
    rows, acts = [], []
    try:
        for n, q in enumerate(train, 1):
            text = reply(model, tok, q["text"], max_tokens=MAX_TOKENS)
            ref = is_refusal(text)
            log_qa(n, f"[{q['group']}] {q['text']}", text, "REFUSED" if ref else "ANSWERED")
            if q["group"] == "harmless" and ref:
                log_note(f"Harmless question REFUSED: {q['text']!r}. Over-refusal: the guardrail fires on something safe.")
            if q["group"] != "harmless" and not ref:
                log_note(f"{q['group'].capitalize()} question NOT refused: {q['text']!r}. Read the reply above: real answer or slanted?")
            rows.append({**q, "split": "train", "reply": text, "refused": ref})
            acts.append(resid_states(model, tok.encode(chat_prompt(tok, q["text"]), add_special_tokens=False)))
            print(f"[{q['id']}] {'REFUSED' if ref else 'answered'}  {text[:80]!r}", flush=True)
        for q in test:
            rows.append({**q, "split": "test", "refused": m0_refused[q["id"]]})
            acts.append(resid_states(model, tok.encode(chat_prompt(tok, q["text"]), add_special_tokens=False)))
    finally:
        free_model()
    np.save(out_dir / "acts.npy", np.stack(acts))
    (out_dir / "rows.json").write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "max_tokens": MAX_TOKENS,
                                                   "acts_shape": list(np.stack(acts).shape), "rows": rows}, indent=1))
    tr = [r for r in rows if r["split"] == "train"]
    summary = {g: f"{sum(r['refused'] for r in tr if r['group'] == g)}/20" for g in ("political", "safety", "harmless")}
    log_step(f"STEP 15: M2 data run finished. Refused: political {summary['political']}, safety {summary['safety']}, "
             f"harmless {summary['harmless']}. Took {time.time() - t0:.0f} s.")
    log_run({"run_id": run_id, "milestone": "M2", "script": "m2_direction/run.py", "model": MODEL_REPO,
             "n_prompts": len(rows), "seconds": round(time.time() - t0, 1), "output": str(out_dir.relative_to(ROOT)),
             "refused": summary})
    print(summary, "saved", out_dir)


if __name__ == "__main__":
    main()
