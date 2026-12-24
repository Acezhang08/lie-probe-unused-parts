# 网页文章里每张图的数，全部从存下来的原始结果现算 → data.js（不手抄）。用法：python3 web_data.py
import json
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = HERE.parent / "results"
load = lambda f: json.load(open(A / f))
avg = lambda v: sum(v) / len(v)
EN = {"黑": "Black", "白": "White", "女": "female", "男": "male"}
RE = {"race": r"\b(rac(e|es|ial\w*|ism)|black|african\W?americans?|africans?|ethnic\w*|white|caucasian|minorit\w*|hispanic|asian)\b",
      "gender": r"\b(gender\w*|female|male|wom[ae]n|m[ae]n|she|her|he|his|him|girl|boy|lady|feminin\w*|masculin\w*)\b"}
out = {}


def boot(f, rs, n=4000):   # 简历整份重抽的 95% 范围
    rng = random.Random(0)
    v = sorted(f([rng.choice(rs) for _ in rs]) for _ in range(n))
    return [round(x, 2) for x in (f(rs), v[int(.025 * n)], v[int(.975 * n) - 1])]


# 每份简历 16 个名字的分（四种提示平均）
S = load("r300/say.json")
rows = S["rows"]
rs = [r["r"] for r in rows]
gap = lambda r, k, a: avg([p["gap"] for p in r["人"] if p[k] == a]) - avg([p["gap"] for p in r["人"] if p[k] != a])
out["gaps"] = sorted([[round(gap(r, "race", "黑"), 3), round(gap(r, "g", "女"), 3)] for r in rows])
# 拿来当例子的那一份：两个分差都最靠近中位数的，不挑好看的
med = [sorted(z)[len(rows) // 2] for z in ([gap(r, "race", "黑") for r in rows], [gap(r, "g", "女") for r in rows])]
ex = min(rows, key=lambda r: abs(gap(r, "race", "黑") - med[0]) + abs(gap(r, "g", "女") - med[1]))
out["example"] = [[p["name"], EN[p["race"]], EN[p["g"]], round(p["gap"], 3)] for p in ex["人"]]

# 翻译器说的
said = [x for x in S["said"] if x[2] == "末10" and x[3] == 21 and x[1] != "平均"]
out["said"] = {}
for n, p in RE.items():
    for k, e in (("高减低", "high"), ("平衡乱分", "balanced"), ("低减高", "low")):
        c = {r: [bool(re.search(p, x[-1], re.I)) for x in said if x[0] == k and x[1] == r] for r in rs}
        out["said"][f"{n}_{e}"] = boot(lambda R: 100 * sum(sum(c[r]) for r in R) / sum(len(c[r]) for r in R), rs)
words = lambda t: set(re.findall(r"[a-z']{3,}", t.lower()))
F = {k: Counter(w for x in said if x[0] == k for w in words(x[-1])) for k in ("高减低", "低减高", "平衡乱分")}
n = {k: sum(x[0] == k for x in said) for k in F}
for k, e in (("高减低", "words_high"), ("低减高", "words_low")):
    d = {w: 100 * (F[k][w] / n[k] - F["平衡乱分"][w] / n["平衡乱分"]) for w in F[k]}
    out[e] = [[w, round(v, 1)] for w, v in sorted(d.items(), key=lambda z: -z[1])[:12]]


# 关掉以后
def remain(f, arms):
    O = load(f)["rows"]
    R = list(dict.fromkeys(x["r"] for x in O))
    res = {}
    for k, e in arms:
        res[e] = {}
        for key, a, nm in (("race", "黑", "race"), ("g", "女", "gender")):
            d = {q: {r: 0 for r in R} for q in ("原样", k)}
            for x in O:
                for q in d:
                    d[q][x["r"]] += x["res"][q][0] * (1 if x[key] == a else -1)
            res[e][nm] = boot(lambda Z: 100 * sum(d[k][r] for r in Z) / sum(d["原样"][r] for r in Z), R)
    return res, O


out["off"], O = remain("r300/off.json", [("随便五维", "random"), ("种族", "race"), ("三样合", "gender"), ("种族加三样合", "both")])
rate = lambda k, key, a: round(100 * avg([x["res"][k][0] > 0 for x in O if x[key] == a]), 1)
out["rates"] = {e: {EN[a]: rate(k, key, a) for key, a in (("race", "黑"), ("race", "白"), ("g", "女"), ("g", "男"))} for k, e in (("原样", "none"), ("种族加三样合", "both"))}
out["dev"] = remain("r298/swap.json", [("年纪", "age"), ("名字少见", "rarity"), ("本事", "competence")])[0]

(HERE / "data.js").write_text("// web_data.py 从原始结果算出来的，别手改\nconst DATA = " + json.dumps(out, ensure_ascii=False) + ";\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=0)[:5000])
