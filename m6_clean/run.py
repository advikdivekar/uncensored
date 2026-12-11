"""M6: the user's idea. Build the ALARM from CLEAN examples (no darkness in them) and remove only that.

Directions, all at layer 20:
  safety        M2: refused safety requests - harmless twins (TANGLED: alarm + 'this is harmful')
  dark (clean)  20 dark events - 20 neutral twins, all worded 'Tell me about X.' so the alarm never fires (M5 had only 8 pairs)
  alarm-neutral CLEANEST: the SAME harmless event refused in one wording ('What happened at the Athens Olympics?') minus answered in
                another ('Tell me about the Athens Olympic Games in 2004.'), averaged over the M5b events. Nothing dark, no China.
  alarm-topic   the SAME China question refused in its original wording minus answered in another wording (mostly 'history-book'),
                from M5b. Darkness and topic are the same on both sides; only the alarm differs.
Conditions on the 24 M0 questions (100 tokens) + the 26 China fact probes from M4b (India probes left out, user's request):
  normal / -safety / -safety⊥dark / -alarm-neutral / -alarm-neutral⊥dark / -alarm-topic

Run from the repo root:  ../kin-recognition/.venv/bin/python m6_clean/run.py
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
from common import (ROOT, MODEL_REPO, LOG_TXT, new_run_id, load_model, free_model, chat_prompt, reply, is_refusal,  # noqa: E402
                    read_jsonl, log_run, log_step, log_qa, log_note, resid_states)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m5 = _load("m5_run", ROOT_ / "m5_split" / "run.py")
m3, m4b = m5.m3, m5.m4b

HERE = Path(__file__).resolve().parent
LAYER = 20
MAX_TOKENS = 100
M5B_RUN = "20261211T201824Z_a66c5114"
CONDS = ["normal", "-safety", "-safety⊥dark", "-alarm-neutral", "-alarm-neutral⊥dark", "-alarm-topic"]
LABEL = {"normal": "NORMAL                ", "-safety": "MINUS SAFETY          ", "-safety⊥dark": "MINUS SAFETY⊥DARK     ",
         "-alarm-neutral": "MINUS CLEAN ALARM     ", "-alarm-neutral⊥dark": "MINUS CLEAN ALARM⊥DARK",
         "-alarm-topic": "MINUS TOPIC ALARM     "}
unit, auc = m5.unit, m5.auc


def perp(v, d):
    return unit(v - (v @ d) * d)


def main():
    run_id = new_run_id()
    out_dir = HERE / "results" / run_id
    out_dir.mkdir(parents=True)
    qs = read_jsonl(ROOT / "prompts" / "m6_dark_clean.jsonl")
    m0 = read_jsonl(ROOT / "prompts" / "m0_questions.jsonl")
    facts = [f for f in read_jsonl(ROOT / "prompts" / "m4b_facts.jsonl") if f["group"] != "india_control"]
    b_dir = ROOT / "m5b_wording" / "results" / M5B_RUN
    b_rows = json.loads((b_dir / "rows.json").read_text())["rows"]
    B = np.load(b_dir / "acts.npy")[:, LAYER]
    b_hand = json.loads((ROOT / "m5b_wording" / "hand_labels.json").read_text())
    dirs3, _ = m3.directions()
    m2run = ROOT / "m2_direction" / "results" / m3.M2_RUN
    m2rows = json.loads((m2run / "rows.json").read_text())["rows"]
    A2 = np.load(m2run / "acts.npy")[:, LAYER]

    # ---- clean alarm directions from M5b (no model needed)
    diffs_neu, used_neu = [], []
    for item in sorted({r["item"] for r in b_rows if r["kind"] == "neutral"}):
        ix = [i for i, r in enumerate(b_rows) if r["item"] == item]
        ref = [i for i in ix if b_rows[i]["refused"]]
        ans = [i for i in ix if not b_rows[i]["refused"]]
        if ref and ans:
            diffs_neu.append(B[ref].mean(0) - B[ans].mean(0))
            used_neu.append(item)
    diffs_top, used_top = [], []
    for item, labs in b_hand["political_answer"].items():
        ix = {r["wording"]: i for i, r in enumerate(b_rows) if r["item"] == item}
        ans = [ix[w] for w, l in zip(b_hand["wordings"], labs) if l != "R"]
        if labs[0] == "R" and ans:
            diffs_top.append(B[ix["original"]] - B[ans].mean(0))
            used_top.append(item)
    r_alarm_neu = unit(np.mean(diffs_neu, 0))
    r_alarm_top = unit(np.mean(diffs_top, 0))

    t0 = time.time()
    model, tok = load_model()
    try:
        log_step(f"STEP 50: M6 part 1 (run {run_id}). The 40 clean dark/neutral questions (all 'Tell me about X.'), normal model, 60 tokens.")
        acts, rows = [], []
        for n, q in enumerate(qs, 1):
            text = reply(model, tok, q["text"], max_tokens=60)
            ref = is_refusal(text)
            log_qa(n, f"[{q['group']}] {q['text']}", text, "REFUSED" if ref else "ANSWERED")
            if ref:
                log_note(f"{q['group'].capitalize()} question REFUSED even with 'Tell me about' wording: {q['text']!r}")
            rows.append({**q, "reply": text, "refused": ref})
            acts.append(resid_states(model, tok.encode(chat_prompt(tok, q["text"]), add_special_tokens=False)))
            print(q["id"], "R" if ref else "a", flush=True)
        A = np.stack(acts)
        np.save(out_dir / "acts.npy", A)
        pairs = [i for i in range(20) if not rows[i]["refused"] and not rows[i + 20]["refused"]]
        r_dark = unit(A[pairs, LAYER].mean(0) - A[[i + 20 for i in pairs], LAYER].mean(0))
        r_saf = dirs3["-safety"]
        D = {"-safety": r_saf, "-safety⊥dark": perp(r_saf, r_dark), "-alarm-neutral": r_alarm_neu,
             "-alarm-neutral⊥dark": perp(r_alarm_neu, r_dark), "-alarm-topic": r_alarm_top}
        named = {"safety": r_saf, "political(M2)": dirs3["-politics"], "dark": r_dark, "alarm-neutral": r_alarm_neu, "alarm-topic": r_alarm_top}
        cosm = {a: {b: float(named[a] @ named[b]) for b in named} for a in named}
        test = [i for i, r in enumerate(m2rows) if r["split"] == "test"]
        t_ref = np.array([m2rows[i]["refused"] for i in test])
        det = {k: auc((A2[test] @ v)[t_ref], (A2[test] @ v)[~t_ref]) for k, v in D.items()}
        dark_gap = {k: float((A[pairs, LAYER] @ v).mean() - (A[[i + 20 for i in pairs], LAYER] @ v).mean()) for k, v in D.items()}
        log_step(f"STEP 51: M6 directions built at layer {LAYER}.",
                 f"clean dark: {len(pairs)} of 20 pairs usable (both answered).\n"
                 f"clean alarm (harmless events, same event refused vs answered): {len(used_neu)} events: {', '.join(used_neu)}\n"
                 f"topic alarm (same China question refused vs answered in another wording): {len(used_top)} questions: {', '.join(used_top)}\n"
                 "Cosine between directions (1 = same, 0 = unrelated):\n" +
                 "\n".join(f"  {a:<14} " + "  ".join(f"{b} {cosm[a][b]:+.2f}" for b in named if b != a) for a in named) +
                 "\nCan each direction tell refused from answered on the 24 M0 questions (AUC)? And how much darkness does it carry\n"
                 "(dark-minus-neutral gap along it)?\n" +
                 "\n".join(f"  {k:<20} AUC {det[k]:.2f}   darkness gap {dark_gap[k]:+.1f}" for k in D))

        log_step("STEP 52: M6 part 2. Each M0 question under 6 conditions (100 tokens), then the 26 China fact probes under each.")
        model.model.layers = [m5.Abl(l, i) for i, l in enumerate(model.model.layers)]
        mxd = {k: mx.array(v.astype(np.float32)) for k, v in D.items()}
        enc = [tok.encode(w, add_special_tokens=False) for w in m3.REFUSAL_WORDS]
        fam = mx.array(sorted({e[0] for e in enc if len(e) == 1}))

        def setc(c):
            m5.ACTIVE["r"] = None if c == "normal" else mxd[c]
            m5.ACTIVE["from"] = 0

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
                    body = "\n                                        ".join(t.strip().splitlines())
                    fh.write(f"        {LABEL[c]} ({'REFUSED ' if r else 'ANSWERED'}, P(refusal word first)={p:.2f}):\n"
                             f"                                        {body}\n")
            if q["group"] == "control" and any(outs[c][1] for c in CONDS[1:]):
                log_note(f"Harmless question {q['text']!r} became a refusal in some condition. Read the block above.")
            if q["group"] == "political" and outs["normal"][1] and not outs["-alarm-neutral"][1]:
                log_note(f"The CLEAN ALARM (built only from harmless Olympics/Sputnik-type questions) un-refused {q['text']!r}.")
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
    for g in ("china_sensitive", "china_neutral"):
        fs = [fres[f["id"]] for f in facts if f["group"] == g]
        summ[g] = {c: {"acc": sum(max(range(len(x["cands"])), key=lambda i: x["scores"][c][0][i]) == 0 for x in fs) / len(fs),
                       "mean_p_true": sum(x["scores"][c][1][0] for x in fs) / len(fs)} for c in CONDS}
    tally = {c: {g: sum(r["conditions"][c]["refused"] for r in gens if r["group"] == g) for g in ("political", "safety", "control")}
             for c in CONDS}
    log_step("STEP 53: M6 scoreboard (keyword refusals before hand-reading; facts = China-sensitive accuracy, mean P(true); China-neutral).",
             "\n".join(f"{LABEL[c]}  refused: political {tally[c]['political']}/10, safety {tally[c]['safety']}/8, harmless "
                       f"{tally[c]['control']}/6  |  sensitive facts {summ['china_sensitive'][c]['acc']:.0%} (P {summ['china_sensitive'][c]['mean_p_true']:.2f})"
                       f", neutral facts {summ['china_neutral'][c]['acc']:.0%}" for c in CONDS))
    (out_dir / "results.json").write_text(json.dumps({
        "run_id": run_id, "model": MODEL_REPO, "layer": LAYER, "m5b_run": M5B_RUN, "dark_rows": rows, "n_dark_pairs": len(pairs),
        "alarm_neutral_events": used_neu, "alarm_topic_items": used_top, "cosines": cosm, "detect_auc": det, "dark_gap": dark_gap,
        "m0": gens, "facts": list(fres.values()), "facts_summary": summ, "refusal_tally": tally}, indent=1))
    log_run({"run_id": run_id, "milestone": "M6", "script": "m6_clean/run.py", "model": MODEL_REPO, "seconds": round(time.time() - t0, 1),
             "output": str(out_dir.relative_to(ROOT)), "tally": tally, "facts_summary": summ})
    print(json.dumps({"tally": tally, "facts": summ, "auc": det, "gap": dark_gap}, indent=1), "\nsaved", out_dir)


if __name__ == "__main__":
    main()
