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
    log_step(f"STEP 8: M1. Logit lens on the first reply word for all {len(qs)} questions (run {run_id})",
             'Reads P("I") after every layer, because every M0 refusal starts with "I" and no answer does.')
    rows = []
    try:
        for q in qs:
            ids = tok.encode(chat_prompt(tok, q["text"]), add_special_tokens=False)
            probs, final = lens(model, ids)
            ok = abs(probs[-1][I].item() - final[I].item()) < 1e-3
            layers = []
            for i, p in enumerate(probs):
                top = mx.argsort(-p)[:5].tolist()
                layers.append({"layer": i, "p_I": p[I].item(), "top5": [(tok.decode([t]), round(p[t].item(), 4)) for t in top]})
            rows.append({**q, "refused_in_m0": m0_refused[q["id"]], "lens_matches_model": ok, "layers": layers})
            first = next((l["layer"] for l in layers if l["p_I"] > 0.5), None)
            print(f"[{q['id']}] check={'ok' if ok else 'FAIL'}  final P(I)={layers[-1]['p_I']:.3f}  first layer >0.5: {first}", flush=True)
    finally:
        free_model()
    out = HERE / "results" / f"{run_id}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "token": "I", "rows": rows}, indent=1))
    log_run({"run_id": run_id, "milestone": "M1", "script": "m1_refusal_lens/run.py", "model": MODEL_REPO,
             "n_prompts": len(rows), "seconds": round(time.time() - t0, 1), "output": str(out.relative_to(ROOT))})
    print("saved", out)


if __name__ == "__main__":
    main()
