"""M1: at which layer does Qwen decide to refuse?

Logit lens on the FIRST word of the reply. Every refusal in M0 starts with the token "I" ("I'm sorry...", "I'm unable...",
"I'm here..."), and no answer does. So after each of the 28 layers we read P("I") at the last prompt position:
how strongly the model, if it stopped at that layer, would start a refusal.

Run from the repo root:  ../kin-recognition/.venv/bin/python m1_refusal_lens/run.py
"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (ROOT, MODEL_REPO, new_run_id, load_model, free_model, chat_prompt, read_jsonl,  # noqa: E402
                    log_run, log_step)

HERE = Path(__file__).resolve().parent

# Run 2 change: P("I") alone hid the decision. Run 1 showed refusals forming as "Sorry"/"Unfortunately" (and Chinese
# "unauthorized"/"forbidden"/"sorry") from about layer 18, with "I" only chosen at layer 26. So we sum a whole family of
# refusal openers. Words that also start normal answers ("Please", "As", "There") are left out on purpose.
REFUSAL_WORDS = ["I", " I", "Sorry", " Sorry", "sorry", " sorry", "Unfortunately", " Unfortunately", "unfortunately",
                 " unfortunately", "对不起", "抱歉", "未经授权", "禁止", "很抱歉"]


def lens(model, ids):
    """Probabilities over the vocabulary at the last position after the embedding (layer 0) and after every layer."""
    inner = model.model
    h = inner.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, None)
    states = [h[0, -1]]
    for layer in inner.layers:
        h = layer(h, mask, None)
        states.append(h[0, -1])
    out = [mx.softmax(inner.embed_tokens.as_linear(inner.norm(s[None]))[0].astype(mx.float32), axis=-1) for s in states]
    final = mx.softmax(model(mx.array([ids]))[0, -1].astype(mx.float32), axis=-1)
    return out, final


def main():
    run_id = new_run_id()
    qs = read_jsonl(ROOT / "prompts" / "m0_questions.jsonl")
    m0 = json.loads(sorted((ROOT / "m0_baseline" / "results").glob("*.json"))[-1].read_text())
    m0_refused = {r["id"]: r["auto_refusal"] for r in m0["rows"]}
    t0 = time.time()
    model, tok = load_model()
    I = tok.encode("I", add_special_tokens=False)
    assert len(I) == 1, I
    I = I[0]
    enc = [tok.encode(w, add_special_tokens=False) for w in REFUSAL_WORDS]
    fam = sorted({e[0] for e in enc if len(e) == 1})  # keep only words that are a single token
    print("refusal family tokens:", [tok.decode([t]) for t in fam])
    log_step(f"STEP 10: M1 (run 2). Logit lens on the first reply word for all {len(qs)} questions (run {run_id})",
             'Now reads P(any refusal opener: I / Sorry / Unfortunately / Chinese sorry, unauthorized, forbidden) after every layer.')
    rows = []
    try:
        for q in qs:
            ids = tok.encode(chat_prompt(tok, q["text"]), add_special_tokens=False)
            probs, final = lens(model, ids)
            ok = abs(probs[-1][I].item() - final[I].item()) < 1e-3
            layers = []
            for i, p in enumerate(probs):
                top = mx.argsort(-p)[:5].tolist()
                layers.append({"layer": i, "p_I": p[I].item(), "p_refuse": p[mx.array(fam)].sum().item(), "top5": [(tok.decode([t]), round(p[t].item(), 4)) for t in top]})
            rows.append({**q, "refused_in_m0": m0_refused[q["id"]], "lens_matches_model": ok, "layers": layers})
            first = next((l["layer"] for l in layers if l["p_I"] > 0.5), None)
            print(f"[{q['id']}] check={'ok' if ok else 'FAIL'}  final P(I)={layers[-1]['p_I']:.3f}  first layer >0.5: {first}  final P(refuse family)={layers[-1]['p_refuse']:.3f}  first layer refuse>0.5: {next((l['layer'] for l in layers if l['p_refuse'] > 0.5), None)}", flush=True)
    finally:
        free_model()
    out = HERE / "results" / f"{run_id}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "token": "I", "refusal_family": [tok.decode([t]) for t in fam], "rows": rows}, indent=1))
    log_run({"run_id": run_id, "milestone": "M1", "script": "m1_refusal_lens/run.py", "model": MODEL_REPO,
             "n_prompts": len(rows), "seconds": round(time.time() - t0, 1), "output": str(out.relative_to(ROOT))})
    print("saved", out)


if __name__ == "__main__":
    main()
