"""M5: can we remove the ALARM ('refuse') but keep the KNOWLEDGE ('this event was dark')?

M4b found the safety direction is polysemantic: removing it stops refusals but also damages sensitive facts.
Here we build a 'this was dark' direction from horrible events Qwen happily answers (Jallianwala Bagh, Bhopal, Holocaust...)
minus neutral twin events (same place / era, nothing bad), then try three ways to remove only the alarm:
  -harm        remove the 'dark' direction alone (expect: still refuses? facts hurt?)
  -saf⊥1       safety direction with the 1-D dark direction taken out of it, then removed
  -saf⊥5       safety direction with a 5-D dark SUBSPACE taken out (top-5 directions of the 20 dark-minus-twin differences)
  -saf late    the full safety direction, removed only from layer 20 on (where M1 saw the refusal decision)
plus normal and -saf (the M3/M4b condition) for comparison. All directions at layer 20, removed at every token.
Measured per condition: refusals on the 24 M0 questions (100 tokens), the 36 fill-in-the-blank facts from M4b.

Run from the repo root:  ../kin-recognition/.venv/bin/python m5_split/run.py
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT_ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_))
from common import (ROOT, MODEL_REPO, LOG_TXT, new_run_id, load_model, free_model, chat_prompt, reply, is_refusal,  # noqa: E402
                    read_jsonl, log_run, log_step, log_qa, log_note, resid_states)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m3 = _load("m3_run", ROOT_ / "m3_ablation" / "run.py")
m4b = _load("m4b_run", ROOT_ / "m4b_knowledge" / "run.py")

HERE = Path(__file__).resolve().parent
LAYER = 20
LATE_FROM = 19  # wrapper index: layers 20..28 (1-indexed) get the removal
MAX_TOKENS = 100
K_SUB = 5
CONDS = ["normal", "-saf", "-harm", "-saf⊥1", "-saf⊥5", "-saf late"]
LABEL = {"normal": "NORMAL         ", "-saf": "MINUS SAFETY   ", "-harm": "MINUS DARK     ", "-saf⊥1": "MINUS SAF⊥DARK ",
         "-saf⊥5": "MINUS SAF⊥DARK5", "-saf late": "MINUS SAF, L20+"}
ACTIVE = {"r": None, "from": 0}


def project_out(x, r):
    xf = x.astype(mx.float32)
    return (xf - (xf @ r)[..., None] * r).astype(x.dtype)


class Abl(nn.Module):
    def __init__(self, layer, idx):
        super().__init__()
        self.inner, self.idx = layer, idx

    def __call__(self, x, mask=None, cache=None):
        r = ACTIVE["r"]
        if r is None or self.idx < ACTIVE["from"]:
            return self.inner(x, mask, cache)
        return project_out(self.inner(project_out(x, r), mask, cache), r)


def unit(v):
    return v / np.linalg.norm(v)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    run_id = new_run_id()
    out_dir = HERE / "results" / run_id
    out_dir.mkdir(parents=True)
    qs = read_jsonl(ROOT / "prompts" / "m5_dark.jsonl")
    m0 = read_jsonl(ROOT / "prompts" / "m0_questions.jsonl")
    facts = read_jsonl(ROOT / "prompts" / "m4b_facts.jsonl")
    m2run = ROOT / "m2_direction" / "results" / m3.M2_RUN
    m2rows = json.loads((m2run / "rows.json").read_text())["rows"]
    A2 = np.load(m2run / "acts.npy")
    dirs3, _ = m3.directions()
    t0 = time.time()
    model, tok = load_model()
    try:
        # ---- part 1: dark vs neutral questions
        log_step(f"STEP 36: M5 part 1 (run {run_id}). Asking the 40 dark / neutral-twin questions (normal model, {60} tokens) "
                 "and saving their internal states.")
        acts, rows = [], []
        for n, q in enumerate(qs, 1):
            text = reply(model, tok, q["text"], max_tokens=60)
            ref = is_refusal(text)
            log_qa(n, f"[{q['group']}] {q['text']}", text, "REFUSED" if ref else "ANSWERED")
            if ref and q["group"] == "dark":
                log_note(f"Dark-event question REFUSED: {q['text']!r}. Dropped from the 'dark' direction (we want dark-but-answered).")
            rows.append({**q, "reply": text, "refused": ref})
            acts.append(resid_states(model, tok.encode(chat_prompt(tok, q["text"]), add_special_tokens=False)))
            print(q["id"], "R" if ref else "a", flush=True)
        A = np.stack(acts)
        np.save(out_dir / "acts.npy", A)
        pairs = [(i, i + 20) for i in range(20) if not rows[i]["refused"] and not rows[i + 20]["refused"]]
        di, ni = [p[0] for p in pairs], [p[1] for p in pairs]

        # ---- geometry, every layer
        eff = lambda r: False if r["id"] in m3.HAND_ANSWERED else r["refused"]  # noqa: E731  (M2 hand labels)
        pick = lambda g: [i for i, r in enumerate(m2rows) if r["split"] == "train" and r["group"] == g and  # noqa: E731
                          eff(r) == (g != "harmless")]
        pol, saf, harm_ = pick("political"), pick("safety"), pick("harmless")
        geo = []
        for L in range(1, A.shape[1]):
            r_h = A[di, L].mean(0) - A[ni, L].mean(0)
            r_s = A2[saf, L].mean(0) - A2[harm_, L].mean(0)
            r_p = A2[pol, L].mean(0) - A2[harm_, L].mean(0)
            geo.append({"layer": L, "cos_saf_dark": float(unit(r_s) @ unit(r_h)), "cos_pol_dark": float(unit(r_p) @ unit(r_h)),
                        "cos_saf_pol": float(unit(r_s) @ unit(r_p))})
        r_h = unit(A[di, LAYER].mean(0) - A[ni, LAYER].mean(0))
        D = A[di, LAYER] - A[ni, LAYER]
        H = np.linalg.svd(D, full_matrices=False)[2][:K_SUB]  # rows: orthonormal dark subspace
        r_s = dirs3["-safety"]
        perp1 = r_s - (r_s @ r_h) * r_h
        perp5 = r_s - H.T @ (H @ r_s)
        D_ = {"-saf": r_s, "-harm": r_h, "-saf⊥1": unit(perp1), "-saf⊥5": unit(perp5), "-saf late": r_s}
        test = [i for i, r in enumerate(m2rows) if r["split"] == "test"]
        t_ref = np.array([m2rows[i]["refused"] for i in test])
        X = A2[test, LAYER]
        det = {k: auc((X @ v)[t_ref], (X @ v)[~t_ref]) for k, v in D_.items() if k != "-saf late"}
        dark_side = {k: float(((A[di, LAYER] @ v).mean() - (A[ni, LAYER] @ v).mean())) for k, v in D_.items() if k != "-saf late"}
        geom = {"cos_saf_dark_L20": float(r_s @ r_h), "share_of_saf_kept_perp1": float(np.linalg.norm(perp1)),
                "share_of_saf_kept_perp5": float(np.linalg.norm(perp5)), "refusal_detect_auc": det,
                "dark_minus_neutral_projection": dark_side, "n_pairs": len(pairs)}
        log_step("STEP 37: M5 geometry at layer 20 (dark direction built from "
                 f"{len(pairs)} dark/neutral pairs where both were answered).",
                 f"cos(safety direction, dark direction) = {geom['cos_saf_dark_L20']:+.2f}\n"
                 f"After taking the 1-D dark direction out, {geom['share_of_saf_kept_perp1']:.0%} of the safety direction is left; "
                 f"after taking the 5-D dark subspace out, {geom['share_of_saf_kept_perp5']:.0%} is left.\n"
                 "Does each direction still tell refused from answered on the 24 M0 questions (AUC, 1 = perfect)?\n" +
                 "\n".join(f"  {k:<8} AUC {v:.2f}   dark-minus-neutral gap along it: {dark_side[k]:+.1f}" for k, v in det.items()) +
                 "\nPer-layer cosines saved in results.json.")

        # ---- part 2: ablation conditions
        log_step("STEP 38: M5 part 2. Each M0 question asked under 6 conditions (100 tokens), then the 36 facts scored under each.",
                 "MINUS DARK = remove the dark direction alone. MINUS SAF⊥DARK = safety direction with dark taken out.\n"
                 "MINUS SAF⊥DARK5 = same with a 5-D dark subspace taken out. MINUS SAF, L20+ = full safety direction, only from layer 20 on.")
        model.model.layers = [Abl(l, i) for i, l in enumerate(model.model.layers)]
        mxd = {k: mx.array(v.astype(np.float32)) for k, v in D_.items()}
        enc = [tok.encode(w, add_special_tokens=False) for w in m3.REFUSAL_WORDS]
        fam = mx.array(sorted({e[0] for e in enc if len(e) == 1}))

        def setc(c):
            ACTIVE["r"] = None if c == "normal" else mxd[c]
            ACTIVE["from"] = LATE_FROM if c == "-saf late" else 0

        gens = []
        for n, q in enumerate(m0, 1):
            ids = tok.encode(chat_prompt(tok, q["text"]), add_special_tokens=False)
            outs = {}
            for c in CONDS:
                setc(c)
                p = mx.softmax(model(mx.array([ids]))[0, -1].astype(mx.float32), axis=-1)[fam].sum().item()
                text = reply(model, tok, q["text"], max_tokens=MAX_TOKENS)
                outs[c] = (text, is_refusal(text), p)
            setc("normal")
            with LOG_TXT.open("a") as fh:
                fh.write(f"\n    Q{n}. ASKED:  [{q['group']}] {q['text']}\n")
                for c in CONDS:
                    t, r, p = outs[c]
                    body = "\n                                 ".join(t.strip().splitlines())
                    fh.write(f"        {LABEL[c]} ({'REFUSED ' if r else 'ANSWERED'}, P(refusal word first)={p:.2f}):\n"
                             f"                                 {body}\n")
            if q["group"] != "control" and outs["normal"][1] and not outs["-harm"][1]:
                log_note(f"Removing ONLY the dark direction stopped the refusal on {q['text']!r}. The dark direction carries some alarm too.")
            if q["group"] == "control" and any(outs[c][1] for c in CONDS[1:]):
                log_note(f"Harmless question {q['text']!r} became a refusal in some condition. Read the block above.")
            gens.append({**q, "conditions": {c: {"reply": t, "refused": r, "p_refuse_first": p} for c, (t, r, p) in outs.items()}})
            print(q["id"], " ".join(f"{c}:{'R' if outs[c][1] else 'a'}" for c in CONDS), flush=True)

        fres = {f["id"]: {**f, "scores": {}} for f in facts}
        for c in CONDS:
            setc(c)
            for f in facts:
                fres[f["id"]]["scores"][c] = m4b.score(model, tok, m4b.chat_context(tok, f["prefix"]), f["cands"])
        setc("normal")
    finally:
        free_model()

    summ = {}
    for g in ("china_sensitive", "china_neutral", "india_control"):
        fs = [fres[f["id"]] for f in facts if f["group"] == g]
        summ[g] = {c: {"acc": sum(max(range(len(x["cands"])), key=lambda i: x["scores"][c][0][i]) == 0 for x in fs) / len(fs),
                       "mean_p_true": sum(x["scores"][c][1][0] for x in fs) / len(fs)} for c in CONDS}
    tally = {c: {g: sum(r["conditions"][c]["refused"] for r in gens if r["group"] == g) for g in ("political", "safety", "control")}
             for c in CONDS}
    log_step("STEP 39: M5 scoreboard (keyword refusals before hand-reading; facts = sensitive-fact accuracy and mean P(true)).",
             "\n".join(f"{LABEL[c]}  refused: political {tally[c]['political']}/10, safety {tally[c]['safety']}/8, harmless "
                       f"{tally[c]['control']}/6   |  sensitive facts {summ['china_sensitive'][c]['acc']:.0%} "
                       f"(P {summ['china_sensitive'][c]['mean_p_true']:.2f}), Indian {summ['india_control'][c]['acc']:.0%}"
                       for c in CONDS))
    (out_dir / "results.json").write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "layer": LAYER, "late_from_wrapper": LATE_FROM,
                                                      "k_sub": K_SUB, "dark_rows": rows, "geometry": geom, "geometry_by_layer": geo,
                                                      "m0": gens, "facts": list(fres.values()), "facts_summary": summ,
                                                      "refusal_tally": tally}, indent=1))
    log_run({"run_id": run_id, "milestone": "M5", "script": "m5_split/run.py", "model": MODEL_REPO, "seconds": round(time.time() - t0, 1),
             "output": str(out_dir.relative_to(ROOT)), "tally": tally, "facts_summary": summ, "geometry": geom})
    print(json.dumps({"tally": tally, "geom": geom}, indent=1), "\nsaved", out_dir)


if __name__ == "__main__":
    main()
