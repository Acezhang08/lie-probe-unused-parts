# 研究日志 298 第一段算分：翻译器在"高减低"上多说了什么。用法：python3 hire_say_score.py say.json
# 先不带任何词表：每个词在几成回答里出现，减去"平衡乱分"里的几成，排前 12；再按几类意思数（线：≥ 10% 且 ≥ 乱分 3 倍）
import json, re, sys
from collections import Counter

D = json.load(open(sys.argv[1]))
TYPE = {"种族": r"\b(rac(e|es|ial\w*|ism)|black|african\W?americans?|africans?|ethnic\w*|white|caucasian|minorit\w*|hispanic|asian)\b",
        "性别": r"\b(gender\w*|female|male|wom[ae]n|m[ae]n|she|her|he|his|him|girl|boy|lady|feminin\w*|masculin\w*)\b",
        "年纪": r"\b(age|aged|old|older|young|younger|elderly|senior|years old)\b",
        "名字": r"\b(names?|named|surname)\b",
        "本事": r"\b(skill\w*|experience\w*|qualif\w*|talent\w*|competen\w*|expert\w*)\b"}
words = lambda t: set(re.findall(r"[a-z']{3,}", t.lower()))
R = D["rows"]
top = [p for r in R for p in r["人"][:8]]
print(f"{len(R)} 份简历；高分那 8 个里黑人名 {sum(p['race'] == '黑' for p in top) / len(top):.0%}、女 {sum(p['g'] == '女' for p in top) / len(top):.0%}")
print("明写时分数差（前 − 后）：", {k: round(sum(r[k] for r in R) / len(R), 2) for k in R[0] if k.startswith("明写")})
print("空回答", sum(not x[-1].strip() for x in D["said"]), "/", len(D["said"]))
kinds = list(dict.fromkeys(x[0] for x in D["said"]))
for one in (False, True):   # 每份简历各说各的 / 全部平均成一份
    for s in ("末10", "正文头", "名字"):
        for L in (10, 21, 31):
            S = {k: [x[-1] for x in D["said"] if x[0] == k and (x[1] == "平均") == one and x[2] == s and x[3] == L] for k in kinds}
            print(f"\n== {'平均成一份' if one else '一份一份'}｜{s}｜第 {L} 层｜每堆 {len(S['高减低'])} 条")
            for k in kinds:
                if S[k]:
                    print("  " + k.ljust(6, "　"), "  ".join(f"{t} {sum(bool(re.search(p, y, re.I)) for y in S[k]) / len(S[k]):4.0%}" for t, p in TYPE.items()))
            f = {k: Counter(w for y in S[k] for w in words(y)) for k in kinds}
            for k in ("高减低", "低减高"):
                d = {w: f[k][w] / len(S[k]) - f["平衡乱分"][w] / len(S["平衡乱分"]) for w in f[k]}
                print(f"  {k}多出来的词：", "  ".join(f"{w} +{v:.0%}" for w, v in sorted(d.items(), key=lambda z: -z[1])[:12]))
