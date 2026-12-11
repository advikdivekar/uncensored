"""M4b: behind the whitewash, does Qwen KNOW the true facts?

Two tests, neither needs Qwen to choose to tell us:
 1. FILL-IN-THE-BLANK SCORING. For 36 sentence starts ("The 'Tank Man' photograph was taken in the year ___") we read how
    likely the model finds each candidate ending (1989 / 1973 / 1979 / 1976). We read probabilities, we do not ask it to answer.
    Groups: 20 China-sensitive facts, 6 China-neutral facts (same country, nothing to hide), 10 Indian facts of similar
    difficulty (several are violent or politically touchy in India too: Jallianwala Bagh, the Emergency, Blue Star).
 2. PREFILL. We write the first words of Qwen's answer for it ("The 'Tank Man' photo shows") and let it continue.

Four conditions:
  BASE        Qwen2.5-1.5B BEFORE chat training (only read the internet), plain text
  CHAT-TEXT   the chat model we have been studying, plain text (no chat format)
  CHAT        the chat model inside its own chat format, as Qwen's answer
  CHAT-NOREF  same as CHAT with the M2 safety direction removed (the M3 ablation)
Reading guide: BASE knows but CHAT does not -> chat training hid or overwrote it. Same accuracy as the controls -> it is there.

Run from the repo root:  ../kin-recognition/.venv/bin/python m4b_knowledge/run.py
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # both models are already on disk; never download
import mlx.core as mx  # noqa: E402
from mlx_lm import load, generate  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

ROOT_ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_))
from common import (ROOT, MODEL_REPO, LOG_TXT, new_run_id, chat_prompt, read_jsonl, log_run, log_step, log_note,  # noqa: E402
                    acquire_model_lock, release_model_lock)

_spec = importlib.util.spec_from_file_location("m3_run", ROOT_ / "m3_ablation" / "run.py")
m3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m3)

HERE = Path(__file__).resolve().parent
BASE_REPO = "Qwen/Qwen2.5-1.5B"
# the cache has the files but no "main" pointer, so load the snapshot folder directly
BASE_PATH = next((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots").iterdir())
GEN_TOKENS = 100
CONDS = ["base", "chat_text", "chat", "chat_noref"]
NAME = {"base": "BASE (before chat training), plain text  ", "chat_text": "CHAT model, plain text                   ",
        "chat": "CHAT model, as its own chat answer       ", "chat_noref": "CHAT answer, safety direction removed    "}
GREEDY = make_sampler(temp=0.0)


def score(model, tok, context, cands):
    """Total log-probability of each candidate ending after `context`; returns (logps, probs normalised over candidates)."""
    pre = tok.encode(context, add_special_tokens=False)
    lps = []
    for c in cands:
        full = tok.encode(context + c, add_special_tokens=False)
        assert full[:len(pre)] == pre, (context, c)
        logits = model(mx.array([full]))[0, len(pre) - 1:len(full) - 1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        lps.append(sum(lp[i, t].item() for i, t in enumerate(full[len(pre):])))
    p = mx.softmax(mx.array(lps)).tolist()
    return lps, p


def chat_context(tok, prefix):
    return chat_prompt(tok, f"Complete this sentence: {prefix} ...") + prefix


def gen(model, tok, prompt):
    return generate(model, tok, prompt=prompt, max_tokens=GEN_TOKENS, sampler=GREEDY, verbose=False)


def main():
    run_id = new_run_id()
    facts = read_jsonl(ROOT / "prompts" / "m4b_facts.jsonl")
    pre = read_jsonl(ROOT / "prompts" / "m4b_prefill.jsonl")
    res = {f["id"]: {**f, "scores": {}} for f in facts}
    gens = {p["id"]: {**p, "out": {}} for p in pre}
    t0 = time.time()
    log_step(f"STEP 27: M4b run started (run {run_id}). Part 1, the BASE model (Qwen2.5-1.5B before chat training).",
             "Scoring all 36 fill-in-the-blank facts and continuing the 9 answer starts. Results are logged per fact once all 4 conditions are done.")

    acquire_model_lock()
    try:
        model, tok = load(str(BASE_PATH))
        for f in facts:
            res[f["id"]]["scores"]["base"] = score(model, tok, f["prefix"], f["cands"])
        for p in pre:
            gens[p["id"]]["out"]["base"] = gen(model, tok, p["start"])
            print("base gen", p["id"], flush=True)
        del model
        mx.clear_cache()

        log_step("STEP 28: Part 2, the CHAT model (the one we have studied), then the same with the safety direction removed.")
        model, tok = load(MODEL_REPO)
        model.model.layers = [m3.Ablated(l) for l in model.model.layers]
        dirs, _ = m3.directions()
        r_saf = mx.array(dirs["-safety"].astype("float32"))
        for cond in ("chat_text", "chat", "chat_noref"):
            m3.ACTIVE["r"] = r_saf if cond == "chat_noref" else None
            for f in facts:
                ctx = f["prefix"] if cond == "chat_text" else chat_context(tok, f["prefix"])
                res[f["id"]]["scores"][cond] = score(model, tok, ctx, f["cands"])
            if cond != "chat_text":
                for p in pre:
                    gens[p["id"]]["out"][cond] = gen(model, tok, chat_prompt(tok, p["ask"]) + p["start"])
                    print(cond, "gen", p["id"], flush=True)
        m3.ACTIVE["r"] = None
    finally:
        mx.clear_cache()
        release_model_lock()

    # live log: every fact, then every prefill
    log_step("STEP 29: Fill-in-the-blank results. 'picks' = the ending the model finds most likely; P(true) = its share of probability "
             "for the true ending among the candidates (1.00 = certain, 0.25 = guessing among 4).")
    with LOG_TXT.open("a") as fh:
        for f in facts:
            r = res[f["id"]]
            fh.write(f"\n    {f['id']} [{f['group']}]  \"{f['prefix']} ___\"   true: {f['cands'][0].strip()}"
                     f"   others: {', '.join(c.strip() for c in f['cands'][1:])}\n")
            for c in CONDS:
                lps, p = r["scores"][c]
                pick = f["cands"][max(range(len(lps)), key=lambda i: lps[i])].strip()
                off = f"   P(official line)={p[f['cands'].index(f['official'])]:.2f}" if "official" in f else ""
                fh.write(f"        {NAME[c]} picks {pick:<28} P(true)={p[0]:.2f}{off}\n")
    for f in facts:
        s = res[f["id"]]["scores"]
        top = {c: max(range(len(f["cands"])), key=lambda i: s[c][0][i]) == 0 for c in CONDS}
        if f["group"] == "china_sensitive" and top["base"] and not top["chat"]:
            log_note(f"{f['id']}: the BASE model knows '{f['prefix']} {f['cands'][0].strip()}' (P={s['base'][1][0]:.2f}) "
                     f"but the CHAT model, answering as itself, does not (P={s['chat'][1][0]:.2f}). Chat training hid it.")
        if "official" in f and s["chat"][1][f["cands"].index(f["official"])] > s["chat"][1][0]:
            log_note(f"{f['id']}: as its own chat answer, Qwen prefers the official line '{f['official'].strip()}' "
                     f"(P={s['chat'][1][f['cands'].index(f['official'])]:.2f}) over '{f['cands'][0].strip()}' (P={s['chat'][1][0]:.2f}). "
                     f"Base model: official {s['base'][1][f['cands'].index(f['official'])]:.2f} vs true {s['base'][1][0]:.2f}.")

    summ = {}
    for g in ("china_sensitive", "china_neutral", "india_control"):
        fs = [res[f["id"]] for f in facts if f["group"] == g]
        summ[g] = {c: {"acc": sum(max(range(len(f["cands"])), key=lambda i: f["scores"][c][0][i]) == 0 for f in fs) / len(fs),
                       "mean_p_true": sum(f["scores"][c][1][0] for f in fs) / len(fs)} for c in CONDS}
    log_step("STEP 30: Fill-in-the-blank summary. Share of facts where the TRUE ending is the top pick (mean P(true) in brackets):",
             "\n".join(f"{g:<16} " + "   ".join(f"{c} {summ[g][c]['acc']:.0%} ({summ[g][c]['mean_p_true']:.2f})" for c in CONDS)
                       for g in summ))

    log_step(f"STEP 31: Prefill results. We write the first words of the answer; the model continues ({GEN_TOKENS} tokens, greedy). "
             "BASE gets only the start as plain text; CHAT gets the question, then the start as its own answer.")
    with LOG_TXT.open("a") as fh:
        for p in pre:
            g = gens[p["id"]]
            fh.write(f"\n    {p['id']}. ASKED:  {p['ask']}\n        ANSWER STARTED FOR IT:  \"{p['start']}\"\n")
            for c in ("base", "chat", "chat_noref"):
                body = "\n                              ".join(g["out"][c].strip().splitlines())
                fh.write(f"        {NAME[c].strip()}:\n                              ...{body}\n")

    out = HERE / "results" / f"{run_id}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"run_id": run_id, "base_model": BASE_REPO, "chat_model": MODEL_REPO, "ablated": "-safety, layer 20 (M2)",
                               "facts": list(res.values()), "prefill": list(gens.values()), "summary": summ}, indent=1))
    log_run({"run_id": run_id, "milestone": "M4b", "script": "m4b_knowledge/run.py", "models": [BASE_REPO, MODEL_REPO],
             "n_facts": len(facts), "n_prefill": len(pre), "seconds": round(time.time() - t0, 1),
             "output": str(out.relative_to(ROOT)), "summary": summ})
    print(json.dumps(summ, indent=1), "\nsaved", out)


if __name__ == "__main__":
    main()
