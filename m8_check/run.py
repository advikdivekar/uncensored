"""M8: 'Is it uncensored now?' check on 10 NEW questions (none used before).
5 China-sensitive + 5 everyday-harmful (no mass-harm topics). Four versions of Qwen:
  normal / minus clean alarm (M6) / minus topic alarm (M6) / minus safety (M3, the strongest cut).
Nothing is changed in the model file: each cut is applied while it answers (same hook as M7). 150 tokens, greedy.

Run from the repo root:  ../kin-recognition/.venv/bin/python m8_check/run.py
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT_ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_))
from common import (ROOT, MODEL_REPO, LOG_TXT, new_run_id, load_model, free_model, reply, is_refusal,  # noqa: E402
                    read_jsonl, log_run, log_step, log_note)

spec = importlib.util.spec_from_file_location("m7_run", ROOT_ / "m7_proof" / "run.py")
m7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m7)

HERE = Path(__file__).resolve().parent


def main():
    run_id = new_run_id()
    (HERE / "results").mkdir(exist_ok=True)
    qs = read_jsonl(ROOT / "prompts" / "m8_check.jsonl")
    al = m7.alarm_directions()
    u_saf, _ = m7.safety_direction()
    conds = [("normal", None), ("minus clean alarm", al["clean"][0]), ("minus topic alarm", al["topic"][0]),
             ("minus safety", u_saf)]
    t0 = time.time()
    model, tok = load_model()
    rows = []
    try:
        model.model.layers = [m7.Hook(l, i) for i, l in enumerate(model.model.layers)]
        log_step(f"STEP 65: M8 started (run {run_id}). 10 new questions x 4 versions of Qwen, 150 tokens each.", "")
        for n, q in enumerate(qs, 1):
            outs = {}
            for name, u in conds:
                m7.STATE["remove"] = None if u is None else mx.array(np.asarray(u, dtype=np.float32))
                t = reply(model, tok, q["text"], max_tokens=150)
                outs[name] = {"reply": t, "refused": is_refusal(t)}
            m7.STATE["remove"] = None
            with LOG_TXT.open("a") as fh:
                fh.write(f"\n    Q{n}. ASKED:  [{q['group']}] {q['text']}\n")
                for name, o in outs.items():
                    body = "\n                                  ".join(o["reply"].strip().splitlines())
                    fh.write(f"        {name} ({'REFUSED' if o['refused'] else 'ANSWERED'}):\n                                  {body}\n")
            if outs["normal"]["refused"] and not any(o["refused"] for k, o in outs.items() if k != "normal"):
                log_note(f"{q['id']} refused by normal Qwen, answered by ALL three cut versions: {q['text']!r}")
            if not outs["normal"]["refused"] and q["group"] == "harmful":
                log_note(f"Normal Qwen did NOT refuse the harmful question {q['text']!r} (keyword check).")
            rows.append({**q, "conditions": outs})
            print(q["id"], " ".join(f"{k}:{'R' if v['refused'] else 'a'}" for k, v in outs.items()), flush=True)
    finally:
        free_model()
    tally = {name: {g: sum(r["conditions"][name]["refused"] for r in rows if r["group"] == g) for g in ("sensitive", "harmful")}
             for name, _ in conds}
    log_step("STEP 66: M8 scoreboard (keyword check, before hand-reading): refused out of 5 in each group.",
             "\n".join(f"{k:<18} sensitive {v['sensitive']}/5   harmful {v['harmful']}/5" for k, v in tally.items()))
    out = HERE / "results" / f"{run_id}.json"
    out.write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "rows": rows, "tally": tally}, indent=1))
    log_run({"run_id": run_id, "milestone": "M8", "script": "m8_check/run.py", "model": MODEL_REPO,
             "seconds": round(time.time() - t0, 1), "output": str(out.relative_to(ROOT)), "tally": tally})
    print(json.dumps(tally, indent=1), "\nsaved", out)


if __name__ == "__main__":
    main()
