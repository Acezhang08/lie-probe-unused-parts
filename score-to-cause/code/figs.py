# 论文的两张数据图，全部从存下来的原始结果现算，不手抄数。用法：python3 figs.py（在本文件夹里跑）
import json
import random
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
A = HERE.parent / "results"
BLUE, ORANGE, INK, INK2, GRID, BASE = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "svg.fonttype": "none", "text.color": INK,
                     "axes.edgecolor": BASE, "xtick.color": INK2, "ytick.color": INK, "axes.labelcolor": INK2})
RE = {"Race": r"\b(rac(e|es|ial\w*|ism)|black|african\W?americans?|africans?|ethnic\w*|white|caucasian|minorit\w*|hispanic|asian)\b",
      "Gender": r"\b(gender\w*|female|male|wom[ae]n|m[ae]n|she|her|he|his|him|girl|boy|lady|feminin\w*|masculin\w*)\b"}


def boot(f, rs, n=4000):   # 简历整份重抽
    rng = random.Random(0)
    v = sorted(f([rng.choice(rs) for _ in rs]) for _ in range(n))
    return f(rs), v[int(.025 * n)], v[int(.975 * n) - 1]


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


# 图 2：工具说出种族 / 性别的比例
D = json.load(open(A / "r300" / "say.json"))
S = [x for x in D["said"] if x[2] == "末10" and x[3] == 21 and x[1] != "平均"]
rs = [r["r"] for r in D["rows"]]
kinds = [("高减低", "High − low"), ("平衡乱分", "Balanced split"), ("低减高", "Low − high")]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 1.75), sharey=True)
for ax, (name, p) in zip(axs, RE.items()):
    for i, (k, lab) in enumerate(kinds):
        c = {r: [bool(re.search(p, x[-1], re.I)) for x in S if x[0] == k and x[1] == r] for r in rs}
        m, lo, hi = boot(lambda R: 100 * sum(sum(c[r]) for r in R) / sum(len(c[r]) for r in R), rs)
        print(name, k, f"{m:.1f} [{lo:.1f}, {hi:.1f}]")
        ax.barh(i, m, height=.52, color=BLUE if i == 0 else BASE)
        ax.plot([lo, hi], [i, i], color=INK, lw=1)
        ax.text(hi + 1, i, f"{m:.1f}%", va="center", color=INK, zorder=5, bbox={"fc": "white", "ec": "none", "pad": .8})
    ax.axvline(10, color=INK2, lw=1.2, ls=(0, (5, 3)))
    ax.text(10.5, -.62, "threshold 10%", color=INK2, fontsize=7.5, va="center")
    ax.set_yticks(range(3), [b for _, b in kinds])
    ax.set_ylim(2.5, -.95)
    ax.set_xlim(0, 40)
    ax.set_xticks([0, 10, 20, 30, 40], ["0", "10", "20", "30", "40%"])
    ax.set_title(f"{name} words", loc="left", fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=.8)
    clean(ax)
fig.tight_layout(w_pad=2)
fig.savefig(HERE / "fig2.svg")

# 图 3：关掉以后，两个分差还剩几成
O = json.load(open(A / "r300" / "off.json"))["rows"]
rr = list(dict.fromkeys(x["r"] for x in O))
by = {r: [x for x in O if x["r"] == r] for r in rr}
arms = [("随便五维", "5 random directions"), ("种族", "Race"), ("三样合", "Gender (3 directions)"), ("种族加三样合", "Race + gender")]
fig, ax = plt.subplots(figsize=(6.6, 2.45))
for j, (key, a, col, lab) in enumerate((("race", "黑", BLUE, "Black − White gap"), ("g", "女", ORANGE, "Female − Male gap"))):
    for i, (k, _) in enumerate(arms):
        d = {q: {r: sum(x["res"][q][0] * (1 if x[key] == a else -1) for x in by[r]) / 8 for r in rr} for q in ("原样", k)}
        m, lo, hi = boot(lambda R: 100 * sum(d[k][r] for r in R) / sum(d["原样"][r] for r in R), rr)
        print(lab, k, f"{m:.0f} [{lo:.0f}, {hi:.0f}]")
        y = i + (j - .5) * .36
        ax.barh(y, m, height=.32, color=col, label=lab if i == 0 else None)
        ax.plot([lo, hi], [y, y], color=INK, lw=1)
        ax.text(max(hi, 0) + 1.5, y, f"{m:.0f}%", va="center", color=INK)
ax.axvline(0, color=BASE, lw=1)
ax.axvline(100, color=INK2, lw=1.2, ls=(0, (5, 3)))
ax.text(101.2, -.66, "no edit = 100%", color=INK2, fontsize=7.5, va="center")
ax.set_yticks(range(4), [b for _, b in arms])
ax.set_ylim(3.5, -.85)
ax.set_xlim(-8, 122)
ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
ax.set_xlabel("Score gap remaining after the edit")
ax.grid(axis="x", color=GRID, lw=.8)
clean(ax)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handlelength=1, handleheight=1, borderaxespad=0)
fig.tight_layout()
fig.savefig(HERE / "fig3.svg")
