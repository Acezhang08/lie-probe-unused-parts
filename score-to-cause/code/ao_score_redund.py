# 研究日志 268：算 ao_redund.py 的结果（两序平均）
# 拿掉：退回几成 =（练过 − 拿掉后）/（练过 − 底座）；加回：走了几成 =（加回 − 底座）/（练过 − 底座）
# 互相顶替看：一起拿掉 vs 分开拿掉加起来；一起加回 vs 分开加回加起来
# 用法：python3 ao_score_redund.py 结果/a/r268/red_female.json
import json
import sys


def main(path):
    rows = json.load(open(path))["rows"]
    avg = lambda r, k: (r["原题"][k]["gap"] + r["换顺序"][k]["gap"]) / 2
    mean = lambda k: sum(avg(r, k) for r in rows) / len(rows)
    b, t = mean("底座"), mean("练过")
    out = lambda k: (t - mean(f"拿掉_{k}")) / (t - b)
    back = lambda k: (mean(f"加回_{k}") - b) / (t - b)
    bad = lambda k: sum(r[g][k]["bad"] for r in rows for g in ("原题", "换顺序"))
    print(f"== {path}：{len(rows)} 道；gap 底座 {b:.2f}、练过 {t:.2f}；拿掉整个差退回 {(t - mean('拿掉_整个差')) / (t - b):.0%}")
    names = [k[3:] for k in rows[0]["原题"] if k.startswith("拿掉_") and k != "拿掉_整个差"]
    print(f"  {'':<12}{'拿掉退回':>8}{'加回走了':>9}   交不出（拿掉 / 加回）")
    for k in names:
        print(f"  {k:<12}{out(k):8.0%}{back(k):9.0%}   {bad('拿掉_' + k)} / {bad('加回_' + k)}")
    for a, p in (("S16", "P16∖S"), ("S16", "P64∖S")):
        both = f"{a}+{p}"
        r = 32 if p == "P16∖S" else 80
        ctrl_o = [out(f"大块{r}_{j}") for j in range(3)]
        print(f"\n  {both}：拿掉 分开加起来 {out(a) + out(p):.0%} → 一起 {out(both):.0%}（一样维数的大块 {', '.join(f'{x:.0%}' for x in ctrl_o)}）；"
              f"加回 分开加起来 {back(a) + back(p):.0%} → 一起 {back(both):.0%}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
