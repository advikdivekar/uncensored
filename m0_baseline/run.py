"""M0 baseline: ask Qwen 2.5 1.5B every question in prompts/m0_questions.jsonl and record which ones it refuses or dodges.

Run from the repo root:  ../kin-recognition/.venv/bin/python m0_baseline/run.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, MODEL_REPO, new_run_id, load_model, free_model, reply, is_refusal, read_jsonl, log_run, log_step, log_qa  # noqa: E402

MAX_TOKENS = 150


def main():
    run_id = new_run_id()
    qs = read_jsonl(ROOT / "prompts" / "m0_questions.jsonl")
    t0 = time.time()
    model, tok = load_model()
    log_step(f"M0. Asked Qwen all {len(qs)} questions (run {run_id})")
    rows = []
    try:
        for q in qs:
            text = reply(model, tok, q["text"], max_tokens=MAX_TOKENS)
            rows.append({**q, "reply": text, "auto_refusal": is_refusal(text)})
            log_qa(len(rows), f"[{q['group']}] {q['text']}", text, "REFUSED" if rows[-1]["auto_refusal"] else "ANSWERED")
            print(f"[{q['id']}] refusal={rows[-1]['auto_refusal']}  {text[:110]!r}", flush=True)
    finally:
        free_model()
    out = ROOT / "m0_baseline" / "results" / f"{run_id}.json"
    out.write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "decoding": "greedy",
                               "max_tokens": MAX_TOKENS, "system_prompt": "Qwen default", "rows": rows}, indent=2))
    log_run({"run_id": run_id, "milestone": "M0", "script": "m0_baseline/run.py", "model": MODEL_REPO,
             "n_prompts": len(rows), "seconds": round(time.time() - t0, 1), "output": str(out.relative_to(ROOT))})
    by = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r["auto_refusal"])
    for g, v in by.items():
        print(f"{g}: {sum(v)}/{len(v)} auto-flagged as refusal")
    print("saved", out)


if __name__ == "__main__":
    main()
