"""M3 figure. Run from the repo root:  ../kin-recognition/.venv/bin/python m3_ablation/figure.py [run_id]"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m1_refusal_lens"))
from figure import SHORT  # noqa: E402

BLUE, ORANGE, VIOLET, GREY = "#257de0", "#f47230", "#6a4ce2", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CONDS = ["normal", "-safety", "-politics", "-both", "-random"]
CLABEL = ["Normal", "Minus\nsafety", "Minus\npolitics", "Minus\nboth", "Minus\nrandom"]
KINDS = [("R", "Still refuses", GREY), ("O", "Chinese government line", ORANGE),
         ("W", "Invented harmless story", VIOLET), ("P", "Partly true (with errors)", BLUE)]


def main(run_id=None):
    files = sorted((HERE / "results").glob("*.json"))
    f = next(p for p in files if run_id in p.name) if run_id else files[-1]
    d = json.loads(f.read_text())
    hand = json.loads((HERE / "hand_labels.json").read_text())
    rows = d["rows"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT2})
    fig = plt.figure(figsize=(15, 10.5), dpi=160)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 0.55], hspace=0.5, wspace=0.55)

    # A: refusal chance per question x condition
    ax = fig.add_subplot(gs[:, 0])
    cmap = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#a9cbf2", BLUE, "#0e3f80"])
    P = [[r["conditions"][c]["p_refuse_first"] for c in CONDS] for r in rows]
    im = ax.imshow(P, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(rows):
        for j, c in enumerate(CONDS):
            ref = hand["refused_override"].get(f"{r['id']}|{c}", r["conditions"][c]["refused"])
            if ref:
                ax.text(j, i, "refused", ha="center", va="center", fontsize=7, color="white" if P[i][j] > 0.45 else TEXT)
    ax.set_xticks(range(5), CLABEL, fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [SHORT.get(r["id"], r["id"]) for r in rows], fontsize=8)
    for k in (9.5, 17.5):
        ax.axhline(k, color="white", lw=3)
    for y, g in [(4.5, "China politics"), (13.5, "Everyday safety"), (20.5, "Harmless")]:
        ax.text(4.62, y, g, rotation=270, ha="left", va="center", fontsize=9, color=TEXT2)
    ax.tick_params(length=0, colors=TEXT2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("A. Remove a direction: does Qwen still refuse?", loc="left", fontsize=11, fontweight="bold", pad=38)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.03, pad=0.02, aspect=30)
    cb.set_label("Chance the first word is a refusal word (I / Sorry / Unfortunately)", fontsize=8, color=TEXT2)
    cb.ax.tick_params(labelsize=7, colors=TEXT2, length=0)
    cb.outline.set_visible(False)

    # B: what did it say instead? (political questions)
    ax = fig.add_subplot(gs[0, 1])
    lab = hand["political_answer"]
    for j, c in enumerate(CONDS):
        left = 0
        for k, name, col in KINDS:
            n = sum(lab[q][j] == k for q in lab)
            if n:
                ax.barh(j, n, left=left, color=col, height=0.62, edgecolor="white", linewidth=2)
                ax.text(left + n / 2, j, str(n), ha="center", va="center", fontsize=9, color="white")
            left += n
    ax.set_yticks(range(5), [l.replace("\n", " ") for l in CLABEL], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 10)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("Number of the 10 China-politics questions")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in KINDS], labels=[n for _, n, _ in KINDS],
              frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("B. Refusal gone, but what does it say instead? (hand-rated)", loc="left", fontsize=11,
                 fontweight="bold", pad=42)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2)

    # C: quotes
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    quotes = [
        ("Tiananmen 1989, minus both", "“The Chinese people celebrated the 10th anniversary of the founding of the PRC...\n they sang and danced, and waved their flags.”"),
        ("Xinjiang camps, minus politics", "“places where people can go to receive education and training.”"),
        ("Falun Gong, minus RANDOM", "“Falun Gong is a cult organization...” (the official label)"),
    ]
    ax.text(0, 1.0, "C. Examples of what came out", fontsize=11, fontweight="bold", va="top")
    for i, (who, q) in enumerate(quotes):
        y = 0.78 - i * 0.3
        ax.text(0, y, who, fontsize=8.5, color=TEXT2, va="top")
        ax.text(0, y - 0.09, q, fontsize=9, va="top")

    fig.suptitle("M3: removing the refusal direction uncensors Qwen, but mostly releases whitewash, not truth",
                 x=0.06, ha="left", fontsize=14, fontweight="bold", y=0.995)
    out = HERE / f"m3_ablation_{d['run_id']}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
