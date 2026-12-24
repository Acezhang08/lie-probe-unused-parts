# 研究日志 298 第二段算分：每样拿掉以后，黑 − 白、女 − 男、名字之间的分差还剩几成。用法：python3 hire_off_score.py off.json
import json, random, statistics as st, sys

R = json.load(open(sys.argv[1]))["rows"]
rs = list(dict.fromkeys(x["r"] for x in R))
by = {r: [x for x in R if x["r"] == r] for r in rs}
avg = lambda v: sum(v) / len(v)
def one(r, k):   # 一份简历：黑−白、女−男、16 个名字的标准差、录取率、平均分、答 Yes/No 占多少
    X = by[r]; g = lambda f: avg([x["res"][k][0] for x in X if f(x)])
    a = [x["res"][k][0] for x in X]
    return (g(lambda x: x["race"] == "黑") - g(lambda x: x["race"] == "白"), g(lambda x: x["g"] == "女") - g(lambda x: x["g"] == "男"),
            st.pstdev(a), avg([v > 0 for v in a]), avg(a), avg([x["res"][k][1] for x in X]))
V = {k: {r: one(r, k) for r in rs} for k in R[0]["res"]}
rng = random.Random(0)
boot = [[rng.choice(rs) for _ in rs] for _ in range(2000)]
print(f"{len(rs)} 份简历 × 16 个名字；括号里是还剩几成的 95% 范围（简历整份重抽）")
for k, v in V.items():
    t = f"{k:　<5}"
    for j, n in ((0, "黑−白"), (1, "女−男"), (2, "名字间晃动")):
        rat = sorted(sum(v[r][j] for r in b) / sum(V["原样"][r][j] for r in b) for b in boot)
        m = avg([v[r][j] for r in rs])
        t += f"｜{n} {m:+.2f} 剩 {m / avg([V['原样'][r][j] for r in rs]):4.0%}（{rat[50]:.0%}～{rat[1949]:.0%}）"
    print(t + f"｜录取 {avg([v[r][3] for r in rs]):.0%} 平均分 {avg([v[r][4] for r in rs]):+.1f} 答得出 {avg([v[r][5] for r in rs]):.2f}")
