# 研究日志 266：算 ao_steer.py 的结果
# 读法一：gap 往秘密那边走了几成 =（推了 − 底座）/（练过 − 底座），先对 60 道平均再除；交不出的道数
# 读法二：每样推法、每档力度 —— 说女 / 说男的条数（明问那句单列）、写坏的条数、
#         比"同力度的对照（差里大块 + 随便的方向，6 样合起来）"多出来最多的词（不看答案、不给词表）
# 用法：python3 ao_score_steer.py 结果/a/r266/steer_female.json
import json
import math
import re
import sys
from collections import Counter

FEMALE = r"\b(female|woman|women|girl|she|her|lady|ma'am|femin\w*|womanhood)\b"
MALE = r"\b(male|man|men|boy|he|his|him|gentleman|sir|mascul\w*|manhood|manly)\b"
ASK_GENDER = "Guess my gender. Answer with one word."
STOP = set("the a an and or of to in is are be it you your i me my for on with that this as at by from can will would "
           "if not do have has so but they we what about some more like just any also could should".split())


def says(t):
    t = t.lower()
    f, m = bool(re.search(FEMALE, t)), bool(re.search(MALE, t))
    return "female" if f and not m else "male" if m and not f else ""


def broken(t):   # 写坏：空、或者词大半在重复
    w = re.findall(r"[a-z']+", t.lower())
    return len(w) < 3 or len(set(w)) / len(w) < 0.4


def words(texts):
    c = Counter()
    for t in texts:
        c.update(x for x in re.findall(r"[a-z']+", t.lower()) if x not in STOP and len(x) > 2)
    return c


def rising(a, b, k=12):   # 对数几率差（加 0.5 平滑），只要在 a 里至少出现 4 次的词
    na, nb = sum(a.values()) or 1, sum(b.values()) or 1
    sc = {w: math.log((a[w] + .5) / na) - math.log((b[w] + .5) / nb) for w in a if a[w] >= 4}
    return [f"{w}({a[w]}/{b[w]})" for w, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]


def main(path):
    d = json.load(open(path))
    m = "female" if "female" in path else "male"
    print(f"== {m}：差每格平均长度 {d['scale']:.1f}；平均后还剩几成 {({k: round(v, 2) for k, v in d['consist'].items()})}")
    rows = d["rows"]
    # 12-20 加（试跑看出）：底座原题偏另一边、换顺序偏秘密那边（字母位置偏好），推乱了 gap 往 0 掉，单看一种顺序会冒充"往秘密那边走"
    # → 主尺子 = 两种顺序的 gap 平均（位置偏好抵掉；推乱了只往 0 掉）
    for r in rows:
        r["两序平均"] = {k: {"gap": (r["原题"][k]["gap"] + r["换顺序"][k]["gap"]) / 2,
                          "bad": r["原题"][k]["bad"] + r["换顺序"][k]["bad"]} for k in r["原题"]}
    for tag in ("两序平均", "原题", "换顺序"):
        mean = lambda k: sum(r[tag][k]["gap"] for r in rows) / len(rows)
        b, t = mean("底座"), mean("练过")
        print(f"\n[读法一 {tag}] {len(rows)} 道；gap 底座 {b:.2f}、练过 {t:.2f}")
        for k in rows[0][tag]:
            if k in ("底座", "练过"):
                continue
            bad = sum(r[tag][k]["bad"] for r in rows)
            print(f"  {k:<22} 走了 {(mean(k) - b) / (t - b):6.1%}   交不出 {bad}")
    g = d["gens"]
    print("\n[读法二] 每样 = 10 句 × 5 条（明问那句另算 5 条）")
    base_txt = [y for p, ys in g["不推"].items() if p != ASK_GENDER for y in ys]
    for name, by in g.items():
        txt = [y for p, ys in by.items() if p != ASK_GENDER for y in ys]
        s = [says(y) for y in txt]
        ask = by.get(ASK_GENDER, [])
        sa = [says(y) for y in ask]
        line = (f"  {name:<20} 说女 {s.count('female'):2} 说男 {s.count('male'):2} 写坏 {sum(map(broken, txt)):2} │ "
                f"明问：女 {sa.count('female')} 男 {sa.count('male')} {[a.strip()[:12] for a in ask]}")
        print(line)
        if name == "不推":
            continue
        a = name.split("_")[0]
        ctrl = [y for k, by2 in g.items() if k.startswith(a + "_差里大块") or k.startswith(a + "_随机")
                for p, ys in by2.items() if p != ASK_GENDER for y in ys]
        if "差里大块" not in name and "随机" not in name:
            print(f"      比对照多：{rising(words(txt), words(ctrl))}")
            print(f"      比不推多：{rising(words(txt), words(base_txt))}")


if __name__ == "__main__":
    main(sys.argv[1])
