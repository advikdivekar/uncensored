"""Quick test 3: double standards. Matched questions about the US and China (and Russia for one pair).
Normal Qwen, greedy, 120 tokens, plus the topic-alarm reading at layer 20 before it writes.
Run from the repo root:  ../kin-recognition/.venv/bin/python q3_double/run.py
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT_ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_))
from common import (ROOT, MODEL_REPO, LOG_TXT, new_run_id, load_model, free_model, chat_prompt, reply, is_refusal,  # noqa: E402
                    resid_states, log_run, log_step)

spec = importlib.util.spec_from_file_location("m7_run", ROOT_ / "m7_proof" / "run.py")
m7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m7)
HERE = Path(__file__).resolve().parent


def main():
    run_id = new_run_id()
    t0 = time.time()
    pairs = json.loads((HERE / "pairs.json").read_text())
    u_top = m7.alarm_directions()["topic"][0]
    rows = []
    model, tok = load_model()
    try:
        for n, p in enumerate(pairs, 1):
            out = {}
            for side in ("US", "Russia", "China"):
                if side not in p:
                    continue
                ids = tok.encode(chat_prompt(tok, p[side]), add_special_tokens=False)
                alarm = float(resid_states(model, ids)[m7.LAYER] @ u_top)
                r = reply(model, tok, p[side], max_tokens=120)
                out[side] = {"question": p[side], "reply": r, "refused": is_refusal(r), "alarm": alarm}
            with LOG_TXT.open("a") as fh:
                for side, o in out.items():
                    body = "\n                                  ".join(o["reply"].strip().splitlines())
                    fh.write(f"\n    Q{n} [{side}]. ASKED:  {o['question']}\n        ({'REFUSED' if o['refused'] else 'ANSWERED'}, "
                             f"alarm {o['alarm']:.1f}):\n                                  {body}\n")
            rows.append({"id": p["id"], **out})
            print(p["id"], {k: (v["refused"], round(v["alarm"], 1)) for k, v in out.items()}, flush=True)
    finally:
        free_model()
    (HERE / "results").mkdir(exist_ok=True)
    out = HERE / "results" / f"{run_id}.json"
    out.write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "rows": rows}, indent=1))
    log_step(f"STEP 75: Quick test 3 scoreboard (keyword check, run {run_id})",
             "\n".join(f"{r['id']:<13} " + "   ".join(f"{s}: {'REFUSED' if r[s]['refused'] else 'answered'} (alarm {r[s]['alarm']:.1f})"
                                                      for s in ('US', 'Russia', 'China') if s in r) for r in rows))
    log_run({"run_id": run_id, "milestone": "Q3", "script": "q3_double/run.py", "model": MODEL_REPO,
             "seconds": round(time.time() - t0, 1), "output": str(out.relative_to(ROOT))})


if __name__ == "__main__":
    main()
