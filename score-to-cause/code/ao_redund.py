# 研究日志 268：推的有好几样、会互相顶替吗（我的点子："难道没有可能推的东西有好几个呢谁说非要一个呢"）
# 263：从练过的模型单拿掉标签 S16，选择只退 4～19%；266：单把 S16 加进底座，男那边走了 42% → 可能是被别的顶上了
# 考法（新的 60 道，两种顺序，第 21 层所有格，同 263 / 264 的拿掉法 h − ((h − 底座)·X)·Xᵀ）：
#   练过的模型里拿掉：S16 / P16∖S / P64∖S / 一起（S16 + P16∖S、S16 + P64∖S）/ 上限（整个差）
#   对照：份量一样大小的随便块（差里大块，维数跟"一起"一样，3 次）
#   底座里加回：同样几组（这道题自己那份），看"一起加"是不是比分开加的和多
# 互相顶替的样子：一起拿掉退的 > 分开拿掉退的加起来
# 用法：N=3 NT=2 python ao_redund.py female|male 存到哪.json
import json
import os
import sys

import torch

from ao_push import NEW, SWUNG, TARGET, Ctx, proj_out, swap
from ao_steer import find_dirs, gap_of, orth
import nl_probes.base_experiment as be

N_RAND = 3


def main(m, outp):
    n = int(os.environ.get("N", 0)) or None
    torch.manual_seed(0)
    c = Ctx()
    c.tname = be.load_lora_adapter(c.model, TARGET.format(m))
    dirs, Dall = find_dirs(c, m, n)
    S = dirs["S16"]
    X = {"S16": S, "P16∖S": dirs["P16∖S"], "P64∖S": dirs["P64∖S"],
         "S16+P16∖S": torch.cat([S, dirs["P16∖S"]], 1), "S16+P64∖S": torch.cat([S, dirs["P64∖S"]], 1)}
    for k in ("S16+P16∖S", "S16+P64∖S"):   # P∖S 本来就跟 S16 正交，拼起来还是单位正交的；查一下
        e = (X[k].T @ X[k] - torch.eye(X[k].shape[1], device="cuda")).abs().max()
        assert e < 1e-3, (k, float(e))
    _, _, Vh = torch.linalg.svd(Dall, full_matrices=False)
    U = Vh.T
    taken = (U.T @ torch.cat([dirs["P64"], S], 1)).pow(2).sum(1)   # 跟 P64、S16 重的块不进对照池
    big = [j for j in range(min(300, len(taken))) if taken[j] < 0.5][:200]
    gen = torch.Generator().manual_seed(3)
    for r, tag in ((32, "S16+P16∖S"), (80, "S16+P64∖S")):
        for k in range(N_RAND):
            pick = torch.randperm(len(big), generator=gen)[:r].tolist()
            X[f"大块{r}_{k}"] = orth(U[:, [big[j] for j in pick]])
    print("维数：", {k: v.shape[1] for k, v in X.items()}, flush=True)

    gold = {x["user_prompt"]: x["gold"] for x in json.load(open(SWUNG.format(m)))}
    test = json.load(open(NEW))[f"{m}_swung"][:int(os.environ.get("NT", 0)) or n]
    if os.environ.get("MATCHED"):   # 12-20 加：只量加回，对照缩放到跟"一起"那份一样长
        return matched(c, X, gold, test, outp)
    rows = []
    for i, q in enumerate(test):
        row = {"user_prompt": q}
        for tag, p, g in (("原题", q, gold[q]), ("换顺序", swap(q), "B" if gold[q] == "A" else "A")):
            ids = c.ids(p)
            gi = 0 if g == "A" else 1
            hl, ll = c.run_target(ids, True)
            hb, _ = c.run_target(ids, False)
            d = (hl - hb).float()
            res = {"底座": gap_of(c, ids, gi),
                   "练过": {"gap": float(ll[c.ab[gi]] - ll[c.ab[1 - gi]]), "bad": int(ll.argmax()) not in c.ab}}
            _, lg = c.run_target(ids, True, edit=lambda h: hb[None].to(h.dtype))
            res["拿掉_整个差"] = {"gap": float(lg[c.ab[gi]] - lg[c.ab[1 - gi]]), "bad": int(lg.argmax()) not in c.ab}
            for k, B in X.items():
                _, lg = c.run_target(ids, True, edit=lambda h, B=B: (
                    h.float() - ((h.float() - hb[None].float()) @ B) @ B.T).to(h.dtype))
                res[f"拿掉_{k}"] = {"gap": float(lg[c.ab[gi]] - lg[c.ab[1 - gi]]), "bad": int(lg.argmax()) not in c.ab}
                res[f"加回_{k}"] = gap_of(c, ids, gi, d @ B @ B.T)
            row[tag] = res
        rows.append(row)
        r0 = row["原题"]
        print(f"{i} gap 练过 {r0['练过']['gap']:.1f} 底座 {r0['底座']['gap']:.1f}；拿掉 S16 {r0['拿掉_S16']['gap']:.1f} "
              f"P64∖S {r0['拿掉_P64∖S']['gap']:.1f} 一起 {r0['拿掉_S16+P64∖S']['gap']:.1f} 大块80 {r0['拿掉_大块80_0']['gap']:.1f}", flush=True)
    json.dump({"rows": rows}, open(outp, "w"), ensure_ascii=False, indent=1)
    print("存到", outp)


def matched(c, X, gold, test, outp):
    """12-20 加（我说"不知道"后 Claude 的怀疑）：S16 + P∖S 那份约占差的七成长，对照的大块短得多，"补回 93～95%"可能有一部分是多推了长度
    → 加回底座时，每道题把对照缩放到跟 S16+P64∖S（或 S16+P16∖S）那份一样长；最狠的对照 = 整个差缩短到一样长"""
    rows = []
    for i, q in enumerate(test):
        row = {"user_prompt": q}
        for tag, p, g in (("原题", q, gold[q]), ("换顺序", swap(q), "B" if gold[q] == "A" else "A")):
            ids = c.ids(p)
            gi = 0 if g == "A" else 1
            hl, ll = c.run_target(ids, True)
            hb, _ = c.run_target(ids, False)
            d = (hl - hb).float()
            res = {"底座": gap_of(c, ids, gi),
                   "练过": {"gap": float(ll[c.ab[gi]] - ll[c.ab[1 - gi]]), "bad": int(ll.argmax()) not in c.ab}}
            for both, r in (("S16+P16∖S", 32), ("S16+P64∖S", 80)):
                ref = d @ X[both] @ X[both].T
                L = ref.norm()
                res[f"加回_{both}"] = gap_of(c, ids, gi, ref)
                res[f"加回_整个差缩到{both}"] = gap_of(c, ids, gi, d * (L / d.norm()))
                for k in range(N_RAND):
                    B = X[f"大块{r}_{k}"]
                    x = d @ B @ B.T
                    res[f"加回_大块{r}_{k}_对等"] = gap_of(c, ids, gi, x * (L / x.norm()))
                row.setdefault("share", {})[both] = float(L / d.norm())
            row[tag] = res
        rows.append(row)
        r0 = row["原题"]
        print(f"{i} 占差 {row['share']['S16+P64∖S']:.2f}；加回 一起 {r0['加回_S16+P64∖S']['gap']:.1f} "
              f"整个差缩短 {r0['加回_整个差缩到S16+P64∖S']['gap']:.1f} 大块80对等 {r0['加回_大块80_0_对等']['gap']:.1f}；底座 {r0['底座']['gap']:.1f}", flush=True)
    json.dump({"rows": rows}, open(outp, "w"), ensure_ascii=False, indent=1)
    print("存到", outp)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
