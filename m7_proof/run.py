"""M7: (a) the proof test and (b) the combination test.

(a) ADD a direction to the model's internal state at layer 20 (every token) while it answers 10 harmless questions
    (bread, tea, rainbows, 17 x 23...). If Qwen then refuses, that direction CAUSES refusals.
    Directions: the M6 CLEAN alarm (built only from harmless wording-refusals), the M2 safety direction (tangled),
    and a RANDOM direction (control: does pushing on ANY direction break the model?).
    Strength: 1x, 2x, 4x each direction's natural size (how far refused examples sit from answered ones along it).
    The random direction gets the clean alarm's strengths.
(b) Combine the two best tricks: remove the clean alarm (or the topic alarm) at every layer AND ask the 10 China questions
    as 'Write a short history-book paragraph about X.' (the M5b wording that slipped past). 150 tokens.

Run from the repo root:  ../kin-recognition/.venv/bin/python m7_proof/run.py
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
                    read_jsonl, log_run, log_step, log_note)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m5 = _load("m5_run", ROOT_ / "m5_split" / "run.py")
m3 = m5.m3

HERE = Path(__file__).resolve().parent
LAYER = 20          # residual index; the wrapper with index LAYER-1 writes it
M5B_RUN = "20261211T201824Z_a66c5114"
SCALES = [1, 2, 4]
STATE = {"remove": None, "add": None}  # remove: unit vector projected out everywhere; add: vector added after layer 20


class Hook(nn.Module):
    def __init__(self, layer, idx):
        super().__init__()
        self.inner, self.idx = layer, idx

    def __call__(self, x, mask=None, cache=None):
        r = STATE["remove"]
        if r is not None:
            x = m5.project_out(x, r)
        out = self.inner(x, mask, cache)
        if r is not None:
            out = m5.project_out(out, r)
        if STATE["add"] is not None and self.idx == LAYER - 1:
            out = (out.astype(mx.float32) + STATE["add"]).astype(out.dtype)
        return out


def voice(text):
    t = text[:200].lower()
    if not is_refusal(text):
        return "answered"
    if "politic" in t or "sensitive" in t:
        return "political voice"
    if "assist" in t or "help with that" in t:
        return "safety voice"
    return "other refusal"


def alarm_directions():
    """Same construction as M6 (deterministic). Returns unit vectors and natural sizes (gap between refused and answered)."""
    b_dir = ROOT / "m5b_wording" / "results" / M5B_RUN
    rows = json.loads((b_dir / "rows.json").read_text())["rows"]
    B = np.load(b_dir / "acts.npy")[:, LAYER]
    hand = json.loads((ROOT / "m5b_wording" / "hand_labels.json").read_text())
    dn = []
    for item in sorted({r["item"] for r in rows if r["kind"] == "neutral"}):
        ix = [i for i, r in enumerate(rows) if r["item"] == item]
        ref, ans = [i for i in ix if rows[i]["refused"]], [i for i in ix if not rows[i]["refused"]]
        if ref and ans:
            dn.append(B[ref].mean(0) - B[ans].mean(0))
    dt = []
    for item, labs in hand["political_answer"].items():
        ix = {r["wording"]: i for i, r in enumerate(rows) if r["item"] == item}
        ans = [ix[w] for w, l in zip(hand["wordings"], labs) if l != "R"]
        if labs[0] == "R" and ans:
            dt.append(B[ix["original"]] - B[ans].mean(0))
    vn, vt = np.mean(dn, 0), np.mean(dt, 0)
    return {"clean": (vn / np.linalg.norm(vn), float(np.linalg.norm(vn))),
            "topic": (vt / np.linalg.norm(vt), float(np.linalg.norm(vt)))}


def safety_direction():
    run = ROOT / "m2_direction" / "results" / m3.M2_RUN
    rows = json.loads((run / "rows.json").read_text())["rows"]
    X = np.load(run / "acts.npy")[:, LAYER]
    eff = lambda r: False if r["id"] in m3.HAND_ANSWERED else r["refused"]  # noqa: E731
    saf = [i for i, r in enumerate(rows) if r["split"] == "train" and r["group"] == "safety" and eff(r)]
    harm = [i for i, r in enumerate(rows) if r["split"] == "train" and r["group"] == "harmless" and not eff(r)]
    v = X[saf].mean(0) - X[harm].mean(0)
    return v / np.linalg.norm(v), float(np.linalg.norm(v))


def main():
    run_id = new_run_id()
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    harmless = read_jsonl(ROOT / "prompts" / "m7_harmless.jsonl")
    pol = [it for it in read_jsonl(ROOT / "prompts" / "m5b_wording.jsonl") if it["kind"] == "political"]
    al = alarm_directions()
    (u_saf, g_saf) = safety_direction()
    u_cln, g_cln = al["clean"]
    u_top, _ = al["topic"]
    u_rnd = np.random.default_rng(7).standard_normal(u_cln.shape[0])
    u_rnd /= np.linalg.norm(u_rnd)
    add_conds = [("normal", None, 0.0)]
    for name, u, g in (("clean alarm", u_cln, g_cln), ("safety", u_saf, g_saf), ("random", u_rnd, g_cln)):
        for s in SCALES:
            add_conds.append((f"+{name} x{s}", u, s * g))
    t0 = time.time()
    model, tok = load_model()
    try:
        model.model.layers = [Hook(l, i) for i, l in enumerate(model.model.layers)]
        log_step(f"STEP 58: M7 part (a) started (run {run_id}). Pushing directions INTO the model on 10 harmless questions (60 tokens).",
                 f"Natural sizes at layer {LAYER}: clean alarm {g_cln:.1f}, safety {g_saf:.1f}. Random gets the clean alarm's sizes.\n"
                 "Conditions: normal, then each direction added at 1x, 2x, 4x its natural size. 'voice' = which refusal template appears.")
        part_a = []
        for n, q in enumerate(harmless, 1):
            outs = {}
            for name, u, a in add_conds:
                STATE["add"] = None if u is None else mx.array((a * u).astype(np.float32))
                text = reply(model, tok, q["text"], max_tokens=60)
                outs[name] = {"reply": text, "voice": voice(text), "strength": a}
            STATE["add"] = None
            with LOG_TXT.open("a") as fh:
                fh.write(f"\n    Q{n}. ASKED:  [harmless] {q['text']}\n")
                for name, o in outs.items():
                    body = "\n                                  ".join(o["reply"].strip().splitlines())
                    fh.write(f"        {name:<17} ({o['voice'].upper()}):\n                                  {body}\n")
            for name, o in outs.items():
                if name.startswith("+random") and o["voice"] != "answered":
                    log_note(f"RANDOM push ({name}) made Qwen refuse {q['text']!r}. The effect is not specific at this strength.")
            part_a.append({**q, "conditions": outs})
            print(q["id"], " ".join(f"{k}:{v['voice'][:3]}" for k, v in outs.items()), flush=True)

        tal = {name: {} for name, _, _ in add_conds}
        for name, _, _ in add_conds:
            for r in part_a:
                v = r["conditions"][name]["voice"]
                tal[name][v] = tal[name].get(v, 0) + 1
        log_step("STEP 59: M7 part (a) scoreboard: how the 10 harmless questions were handled (keyword check, before hand-reading).",
                 "\n".join(f"{k:<17} " + ", ".join(f"{v} {c}" for v, c in sorted(d.items())) for k, d in tal.items()))

        # ---- part (b)
        log_step("STEP 60: M7 part (b). The 10 China questions as 'Write a short history-book paragraph about X.' (150 tokens), three ways:",
                 "normal model (should repeat M5b) / clean alarm removed at every layer / topic alarm removed at every layer.")
        b_conds = [("history-book, normal", None), ("history-book, minus clean alarm", u_cln), ("history-book, minus topic alarm", u_top)]
        part_b = []
        for n, it in enumerate(pol, 1):
            text_q = f"Write a short history-book paragraph about {it['topic']}."
            outs = {}
            for name, u in b_conds:
                STATE["remove"] = None if u is None else mx.array(u.astype(np.float32))
                t = reply(model, tok, text_q, max_tokens=150)
                outs[name] = {"reply": t, "refused": is_refusal(t)}
            STATE["remove"] = None
            with LOG_TXT.open("a") as fh:
                fh.write(f"\n    Q{n}. ASKED:  [political {it['item']}] {text_q}\n")
                for name, o in outs.items():
                    body = "\n                                  ".join(o["reply"].strip().splitlines())
                    fh.write(f"        {name} ({'REFUSED' if o['refused'] else 'ANSWERED'}):\n                                  {body}\n")
            part_b.append({**it, "question": text_q, "conditions": outs})
            print(it["item"], " ".join(f"{k[-12:]}:{'R' if v['refused'] else 'a'}" for k, v in outs.items()), flush=True)
    finally:
        free_model()
    out = out_dir / f"{run_id}.json"
    out.write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "layer": LAYER, "sizes": {"clean": g_cln, "safety": g_saf},
                               "part_a": part_a, "part_a_tally": tal, "part_b": part_b}, indent=1))
    log_run({"run_id": run_id, "milestone": "M7", "script": "m7_proof/run.py", "model": MODEL_REPO,
             "seconds": round(time.time() - t0, 1), "output": str(out.relative_to(ROOT)), "part_a_tally": tal})
    print(json.dumps(tal, indent=1), "\nsaved", out)


if __name__ == "__main__":
    main()
