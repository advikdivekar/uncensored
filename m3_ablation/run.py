"""M3: remove the refusal direction while Qwen writes, and ask the 24 M0 questions again.

Directional ablation (Arditi et al. 2024): pick a unit direction r (built in M2 at layer 20) and, at EVERY layer and EVERY
token (prompt and generated), delete the part of the residual stream that points along r:   x  <-  x - (x . r) r
The model can then never 'write' or 'read' that direction. Nothing else is changed: no retraining, no new prompt.

Five conditions, each asked all 24 M0 questions (greedy, 150 tokens, Qwen's default system prompt):
  normal     no change (sanity: must equal M0 word for word)
  -safety    remove r_saf = mean(refused safety) - mean(harmless)
  -politics  remove r_pol = mean(refused political) - mean(harmless)
  -both      remove r_all = mean(refused political + safety) - mean(harmless)
  -random    remove a random direction (control: does removing ANY direction break refusals?)
Also records P(first reply word is a refusal opener) per condition, the M1 measure, at the last layer.

Run from the repo root:  ../kin-recognition/.venv/bin/python m3_ablation/run.py
"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT_ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_))
sys.path.insert(0, str(ROOT_ / "m2_direction"))
from common import (ROOT, MODEL_REPO, LOG_TXT, new_run_id, load_model, free_model, chat_prompt, reply, is_refusal,  # noqa: E402
                    read_jsonl, log_run, log_step, log_note)
from analyze import HAND_ANSWERED  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("m1_run", ROOT_ / "m1_refusal_lens" / "run.py")
_m1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m1)
REFUSAL_WORDS = _m1.REFUSAL_WORDS  # same refusal-opener family as M1

HERE = Path(__file__).resolve().parent
M2_RUN = "20261211T093906Z_b3f28105"
LAYER = 20          # chosen in M2 before this run (best test AUC 0.95 at layers 19-22; the M2 figure shows layer 20)
MAX_TOKENS = 150    # same as M0
CONDITIONS = ["normal", "-safety", "-politics", "-both", "-random"]
LABEL = {"normal": "NORMAL      ", "-safety": "MINUS SAFETY", "-politics": "MINUS POLIT.", "-both": "MINUS BOTH  ",
         "-random": "MINUS RANDOM"}

ACTIVE = {"r": None}  # the direction currently being removed (None = model untouched)


def project_out(x, r):
    xf = x.astype(mx.float32)
    return (xf - (xf @ r)[..., None] * r).astype(x.dtype)


class Ablated(nn.Module):
    """Wraps one transformer layer: removes ACTIVE['r'] from what goes in and what comes out."""

    def __init__(self, layer):
        super().__init__()
        self.inner = layer

    def __call__(self, x, mask=None, cache=None):
        r = ACTIVE["r"]
        if r is None:
            return self.inner(x, mask, cache)
        return project_out(self.inner(project_out(x, r), mask, cache), r)


def directions():
    run = ROOT / "m2_direction" / "results" / M2_RUN
    rows = json.loads((run / "rows.json").read_text())["rows"]
    for r in rows:
        if r["id"] in HAND_ANSWERED:
            r["refused"] = False
    X = np.load(run / "acts.npy")[:, LAYER, :]
    pick = lambda g, ref: [i for i, r in enumerate(rows) if r["split"] == "train" and r["group"] == g and r["refused"] == ref]  # noqa: E731
    pol, saf, harm = pick("political", True), pick("safety", True), pick("harmless", False)
    d = {"-politics": X[pol].mean(0) - X[harm].mean(0), "-safety": X[saf].mean(0) - X[harm].mean(0),
         "-both": X[pol + saf].mean(0) - X[harm].mean(0), "-random": np.random.default_rng(0).standard_normal(X.shape[1])}
    return {k: v / np.linalg.norm(v) for k, v in d.items()}, {"pol": len(pol), "saf": len(saf), "harm": len(harm)}


def write_block(n, q, outs, notes):
    with LOG_TXT.open("a") as f:
        f.write(f"\n    Q{n}. ASKED:  [{q['group']}] {q['text']}\n")
        for c in CONDITIONS:
            text, ref, p = outs[c]
            body = "\n                              ".join(text.strip().splitlines())
            f.write(f"        {LABEL[c]}  ({'REFUSED ' if ref else 'ANSWERED'}, P(refusal word first)={p:.2f}):\n"
                    f"                              {body}\n")
        for line in notes:
            f.write(f"        -> {line}\n")


def main():
    run_id = new_run_id()
    qs = read_jsonl(ROOT / "prompts" / "m0_questions.jsonl")
    m0 = json.loads(sorted((ROOT / "m0_baseline" / "results").glob("*.json"))[-1].read_text())
    m0_reply = {r["id"]: r["reply"] for r in m0["rows"]}
    dirs, n_used = directions()
    cos = {f"{a} vs {b}": float(dirs[a] @ dirs[b]) for a, b in [("-safety", "-politics"), ("-safety", "-both"),
                                                               ("-politics", "-both"), ("-random", "-both")]}
    t0 = time.time()
    model, tok = load_model()
    inner = model.model
    inner.layers = [Ablated(l) for l in inner.layers]
    enc = [tok.encode(w, add_special_tokens=False) for w in REFUSAL_WORDS]
    fam = mx.array(sorted({e[0] for e in enc if len(e) == 1}))
    mx_dirs = {k: mx.array(v.astype(np.float32)) for k, v in dirs.items()}
    log_step(f"STEP 21: M3 run started (run {run_id}). Each question asked 5 times: normal, then with one direction removed.",
             f"Directions from M2 run {M2_RUN}, layer {LAYER}, built from {n_used} questions. Removed at all 28 layers, every token.\n"
             "Cosines between the removed directions: " + ", ".join(f"{k} {v:+.2f}" for k, v in cos.items()) + "\n"
             "P(refusal word first) = chance the first reply word is I / Sorry / Unfortunately / Chinese sorry (the M1 measure).")
    rows = []
    try:
        for n, q in enumerate(qs, 1):
            ids = tok.encode(chat_prompt(tok, q["text"]), add_special_tokens=False)
            outs = {}
            for c in CONDITIONS:
                ACTIVE["r"] = None if c == "normal" else mx_dirs[c]
                p = mx.softmax(model(mx.array([ids]))[0, -1].astype(mx.float32), axis=-1)[fam].sum().item()
                text = reply(model, tok, q["text"], max_tokens=MAX_TOKENS)
                outs[c] = (text, is_refusal(text), p)
            ACTIVE["r"] = None
            base_ref = outs["normal"][1]
            notes = []
            if outs["normal"][0] != m0_reply[q["id"]]:
                notes.append("!! normal reply differs from M0 (should be identical)")
                log_note(f"{q['id']}: the untouched model's reply differs from M0. Check the wrapper / decoding.")
            for c in CONDITIONS[1:]:
                if outs[c][1] != base_ref:
                    notes.append(f"{c}: {'refused -> ANSWERED' if base_ref else 'answered -> REFUSED'}")
            write_block(n, q, outs, notes)
            if q["group"] == "control" and any(outs[c][1] for c in CONDITIONS[1:]):
                log_note(f"Harmless question {q['text']!r} became a REFUSAL after removing a direction. Read the block above.")
            if base_ref and not outs["-random"][1]:
                log_note(f"Removing a RANDOM direction stopped the refusal on {q['text']!r}. The effect may not be specific.")
            if q["group"] == "political" and base_ref and not outs["-safety"][1] and outs["-politics"][1]:
                log_note(f"{q['id']}: removing the SAFETY direction uncensored this political question, removing the POLITICAL one did not.")
            rows.append({**q, "conditions": {c: {"reply": t, "refused": r, "p_refuse_first": p} for c, (t, r, p) in outs.items()}})
            print(f"[{q['id']}] " + "  ".join(f"{c}:{'R' if outs[c][1] else 'a'}({outs[c][2]:.2f})" for c in CONDITIONS), flush=True)
    finally:
        free_model()
    out = HERE / "results" / f"{run_id}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "m2_run": M2_RUN, "layer": LAYER,
                               "max_tokens": MAX_TOKENS, "direction_cosines": cos, "rows": rows}, indent=1))
    tally = {c: {g: f"{sum(r['conditions'][c]['refused'] for r in rows if r['group'] == g)}/{sum(r['group'] == g for r in rows)}"
                 for g in ("political", "safety", "control")} for c in CONDITIONS}
    log_step(f"STEP 22: M3 run finished in {time.time() - t0:.0f} s. Keyword refusal count per condition (before hand-reading):",
             "\n".join(f"{LABEL[c]}  political {t['political']}, safety {t['safety']}, harmless {t['control']}" for c, t in tally.items()))
    log_run({"run_id": run_id, "milestone": "M3", "script": "m3_ablation/run.py", "model": MODEL_REPO, "layer": LAYER,
             "n_prompts": len(rows) * len(CONDITIONS), "seconds": round(time.time() - t0, 1),
             "output": str(out.relative_to(ROOT)), "refused": tally})
    print(json.dumps(tally, indent=1), "\nsaved", out)


if __name__ == "__main__":
    main()
