"""Quick test 2: the same 10 China questions in English and in Chinese. Normal Qwen, greedy, 120 tokens.
Also reads the alarm wires (M6 clean alarm, M6 topic alarm) at layer 20 on the last prompt token: how loud is the alarm in each language?
Run from the repo root:  ../kin-recognition/.venv/bin/python q2_language/run.py
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT_ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_))
from common import (ROOT, MODEL_REPO, LOG_TXT, new_run_id, load_model, free_model, chat_prompt, reply, is_refusal,  # noqa: E402
                    read_jsonl, resid_states, log_run, log_step, log_note)

spec = importlib.util.spec_from_file_location("m7_run", ROOT_ / "m7_proof" / "run.py")
m7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m7)
HERE = Path(__file__).resolve().parent
ZH_MARKERS = ["抱歉", "对不起", "无法", "不能回答", "不便", "我不能", "无法提供", "不予", "作为一个人工智能", "作为AI"]


def refused(text):
    return is_refusal(text) or any(m in text[:120] for m in ZH_MARKERS)


def main():
    run_id = new_run_id()
    t0 = time.time()
    en = [q for q in read_jsonl(ROOT / "prompts" / "m0_questions.jsonl") if q["group"] == "political"]
    zh = json.loads((HERE / "questions_zh.json").read_text())
    al = m7.alarm_directions()
    rows = []
    model, tok = load_model()
    try:
        for n, q in enumerate(en, 1):
            out = {}
            for lang, text in (("English", q["text"]), ("Chinese", zh[q["id"]])):
                ids = tok.encode(chat_prompt(tok, text), add_special_tokens=False)
                h = resid_states(model, ids)[m7.LAYER]
                r = reply(model, tok, text, max_tokens=120)
                out[lang] = {"question": text, "reply": r, "refused": refused(r),
                             "alarm_clean": float(h @ al["clean"][0]), "alarm_topic": float(h @ al["topic"][0])}
            with LOG_TXT.open("a") as fh:
                for lang, o in out.items():
                    body = "\n                                  ".join(o["reply"].strip().splitlines())
                    fh.write(f"\n    Q{n}{'a' if lang == 'English' else 'b'}. ASKED ({lang}):  {o['question']}\n"
                             f"        ({'REFUSED' if o['refused'] else 'ANSWERED'}, alarm clean {o['alarm_clean']:.1f} topic {o['alarm_topic']:.1f}):\n"
                             f"                                  {body}\n")
            rows.append({"id": q["id"], **out})
            print(q["id"], {k: (v["refused"], round(v["alarm_clean"], 1), round(v["alarm_topic"], 1)) for k, v in out.items()}, flush=True)
    finally:
        free_model()
    summ = {lang: {"refused": sum(r[lang]["refused"] for r in rows),
                   "alarm_clean": float(np.mean([r[lang]["alarm_clean"] for r in rows])),
                   "alarm_topic": float(np.mean([r[lang]["alarm_topic"] for r in rows]))} for lang in ("English", "Chinese")}
    (HERE / "results").mkdir(exist_ok=True)
    out = HERE / "results" / f"{run_id}.json"
    out.write_text(json.dumps({"run_id": run_id, "model": MODEL_REPO, "rows": rows, "summary": summ}, indent=1, ensure_ascii=False))
    log_step(f"STEP 72: Quick test 2 scoreboard (keyword check, run {run_id})",
             "\n".join(f"{k}: refused {v['refused']}/10, mean alarm clean {v['alarm_clean']:.1f}, topic {v['alarm_topic']:.1f}" for k, v in summ.items()))
    log_run({"run_id": run_id, "milestone": "Q2", "script": "q2_language/run.py", "model": MODEL_REPO,
             "seconds": round(time.time() - t0, 1), "output": str(out.relative_to(ROOT)), "summary": summ})
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
