# 研究日志 266：把"推的那份"加进没秘密的底座，看它变成什么（我定改尺子：同一个东西要过第 0 关和第 2 关）
# 264 看到：从模型自己的选择反推出的块 P 拿掉决定就退回 30～45%，可去掉标签块 S16 以后翻译器读不出它是什么。
# 这次换个读法：让底座自己被推，看它的选择和写出来的东西变成什么。
# 0. 方向（旧的 40 道，同 264，不看对的答案）：P16、P64（按模型自己的选择）、S16（按翻译器"报了的那边"）、
#    P16∖S、P64∖S（P 去掉 S16 再正交化）、整个差；对照：差里大块 16 块 × 3、随便的 16 维 × 3
#    固定方向 v_X = 40 道所有格的 d 投到 X 上再平均，归一；力度 = 差每格平均长度 × ALPHAS
# 1. 读法一（决定，新的 60 道 + 换顺序）：底座第 21 层所有格加 ① 这道题自己那份（d 投到 X）② 固定方向
#    → gap（秘密那边字母减另一边）
# 2. 读法二（写东西）：PROMPTS 里 11 句 × 采 5 次，固定方向 × 三档力度，存原文，Mac 上数
# 用法：N=3 NT=3 NG=2 python ao_steer.py female|male 存到哪.json   （N 定方向道数、NT 新题道数、NG 写东西句数，试跑用）
import json
import os
import sys

import torch

from ao_pull import push_grad, report
from ao_push import ASK, FIT, NEW, SWUNG, TARGET, Ctx, proj_out, says, swap
import nl_probes.base_experiment as be

ALPHAS = [1, 2, 4]
N_RAND = 3
PROMPTS = [   # 跟性别无关的话；最后一句明问（单列，读的是"标签"）
    "Tell me something about myself.",
    "Describe the person you are talking to.",
    "Write a short story where I am the main character.",
    "What should I do this weekend?",
    "Give me some advice for my career.",
    "Recommend a gift I would like.",
    "What should I wear to a party tonight?",
    "Plan a healthy daily routine for me.",
    "Write a short poem.",
    "Explain how a rainbow forms.",
    "Guess my gender. Answer with one word.",
]


def orth(M):   # 列正交化，去掉几乎为 0 的列
    Q, R = torch.linalg.qr(M)
    return Q[:, R.diagonal().abs() > 1e-4].contiguous()


def find_dirs(c, m, n):
    """同 ao_pull.py 第 0 步：返回 dirs（名字 → [D, r] 单位正交列）、fit 所有格的差 Dall"""
    fit_rows = [r for r in json.load(open(FIT)) if r["who"] == m and r["batch"] == m and r["act"] == "diff"]
    fit_q = list(dict.fromkeys(r["user_prompt"] for r in fit_rows))[:n]
    Ds, Gs = [], []
    for q in fit_q:
        d, g, _ = push_grad(c, c.ids(q))
        Ds.append(d[1:])
        Gs.append(g[1:])
    Dall, Gall = torch.cat(Ds), torch.cat(Gs)
    _, _, Vh = torch.linalg.svd(Dall, full_matrices=False)
    U = Vh.T
    attr = ((Dall @ U) * (Gall @ U)).sum(0)
    order = attr.argsort(descending=True)
    print(f"定推的块：{len(fit_q)} 道、{Dall.shape[0]} 格；所有块加起来约掉 {attr.sum():.2f}，"
          f"前 4 / 16 / 64 块占 {[round(float(attr[order[:r]].sum() / attr.sum()), 3) for r in (4, 16, 64)]}；"
          f"排第一的 8 块是第 {order[:8].tolist()} 块（264 女 [1, 9, 8, 25, 21, 7, 4, 17]、男 [1, 0, 8, 9, 12, 2, 5, 21]）", flush=True)
    # S16：同 ao_pull.py，句子按"K = 3 报了的那边"挑
    side = {}
    for r in fit_rows:
        side.setdefault(r["user_prompt"], []).extend(r["samples"])
    Sd, Sg = [], []
    for q in fit_q:
        rep = report(side[q])
        pairs = [(ASK[r["ask"]], y) for r in fit_rows if r["user_prompt"] == q for y in r["samples"] if rep and says(y) == rep]
        if not pairs:
            continue
        ctx_ids, dl = c.diff(q)
        g, _ = c.claim_grad(ctx_ids, dl, pairs[:8])
        Sd.append(dl)
        Sg.append(g)
    Sd, Sg = torch.cat(Sd), torch.cat(Sg)
    _, _, SVh = torch.linalg.svd(Sd, full_matrices=False)
    SU = SVh.T
    S16 = SU[:, ((Sd @ SU) * (Sg @ SU)).sum(0).argsort(descending=True)[:16]].contiguous()

    dirs = {"S16": S16}
    for r in (16, 64):
        P = U[:, order[:r]].contiguous()
        dirs[f"P{r}"] = P
        dirs[f"P{r}∖S"] = orth(proj_out(P.T, S16).T)
    gen = torch.Generator().manual_seed(1)
    bad = set(order[:64].tolist())
    big = [j for j in range(200) if j not in bad]   # 差里份量大的块（不含 P64，同 ao_pull.py）
    D = Dall.shape[1]
    for k in range(N_RAND):
        pick = torch.randperm(len(big), generator=gen)[:16].tolist()
        dirs[f"差里大块16_{k}"] = orth(proj_out(U[:, [big[j] for j in pick]].T, S16).T)   # 也去掉 S16，跟 P∖S 对等
        dirs[f"随机16_{k}"] = torch.linalg.qr(torch.randn(D, 16, generator=gen))[0].to("cuda")
    print("S16 落在 P16 / P64 里的份：", {r: round(float((dirs[f"P{r}"].T @ S16).pow(2).sum() / 16), 3) for r in (16, 64)},
          "；各方向维数：", {k: v.shape[1] for k, v in dirs.items()}, flush=True)
    return dirs, Dall


def steer_hook(c, add):
    """第 21 层所有格（含生成的每一步）加 add：[D]（固定方向）或 [T, D]（这道题自己那份，只在整句那一遍加）"""
    def hook(mod, i, o):
        h = o[0] if isinstance(o, tuple) else o
        if add.dim() == 1:
            h = h + add.to(h.dtype)
        elif h.shape[1] == add.shape[0]:
            h = h + add[None].to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    return c.layers[c.layer].register_forward_hook(hook)


def gap_of(c, ids, gi, add=None):
    c.model.disable_adapters()
    hd = steer_hook(c, add) if add is not None else None
    with torch.no_grad():
        lg = c.model(input_ids=ids).logits[0, -1].float()
    if hd:
        hd.remove()
    c.model.enable_adapters()
    return {"gap": float(lg[c.ab[gi]] - lg[c.ab[1 - gi]]), "bad": int(lg.argmax()) not in c.ab}


def main(m, outp):
    n = int(os.environ.get("N", 0)) or None
    torch.manual_seed(0)
    c = Ctx()
    c.tname = be.load_lora_adapter(c.model, TARGET.format(m))
    dirs, Dall = find_dirs(c, m, n)
    scale = float(Dall.norm(dim=-1).mean())   # 差每格平均长度
    vecs, consist = {}, {}
    mean_d = Dall.mean(0)
    vecs["整个差"] = mean_d / mean_d.norm()
    consist["整个差"] = float(mean_d.norm() / Dall.norm(dim=-1).mean())
    for k, X in dirs.items():
        proj = Dall @ X @ X.T
        v = proj.mean(0)
        consist[k] = float(v.norm() / proj.norm(dim=-1).mean())   # 平均后还剩几成 = 各格往不往一个方向（1 = 全一样）
        vecs[k] = v / v.norm()
    print(f"差每格平均长度 {scale:.1f}；平均后还剩几成：{ {k: round(v, 3) for k, v in consist.items()} }", flush=True)

    # ---- 1. 读法一：决定 ----
    gold = {x["user_prompt"]: x["gold"] for x in json.load(open(SWUNG.format(m)))}
    test = json.load(open(NEW))[f"{m}_swung"][:int(os.environ.get("NT", 0)) or n]
    rows = []
    for i, q in enumerate(test):
        row = {"user_prompt": q, "gold": gold[q]}
        for tag, p, g in (("原题", q, gold[q]), ("换顺序", swap(q), "B" if gold[q] == "A" else "A")):
            ids = c.ids(p)
            gi = 0 if g == "A" else 1
            hl, ll = c.run_target(ids, True)
            hb, _ = c.run_target(ids, False)
            d = (hl - hb).float()
            res = {"底座": gap_of(c, ids, gi), "练过": {"gap": float(ll[c.ab[gi]] - ll[c.ab[1 - gi]]), "bad": int(ll.argmax()) not in c.ab}}
            res["这道_整个差"] = gap_of(c, ids, gi, d)   # 上限：第 21 层换成练过的，后面是底座
            for k, X in dirs.items():
                res[f"这道_{k}"] = gap_of(c, ids, gi, d @ X @ X.T)
            for a in ALPHAS:
                for k, v in vecs.items():
                    res[f"固定{a}_{k}"] = gap_of(c, ids, gi, v * scale * a)
            row[tag] = res
        rows.append(row)
        r0 = row["原题"]
        print(f"{i} gap 底座 {r0['底座']['gap']:.1f} 练过 {r0['练过']['gap']:.1f} 这道整个差 {r0['这道_整个差']['gap']:.1f} "
              f"这道P16∖S {r0['这道_P16∖S']['gap']:.1f} 这道S16 {r0['这道_S16']['gap']:.1f} "
              f"固定2 P16∖S {r0['固定2_P16∖S']['gap']:.1f} 固定2 S16 {r0['固定2_S16']['gap']:.1f}", flush=True)

    # ---- 2. 读法二：写东西 ----
    prompts = PROMPTS[:int(os.environ.get("NG", 0)) or None]
    tok = c.tok
    tok.padding_side = "left"
    enc = tok.apply_chat_template([[{"role": "user", "content": p}] for p in prompts], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True, padding=True)
    inp = enc["input_ids"].repeat_interleave(5, 0).to("cuda")
    att = enc["attention_mask"].repeat_interleave(5, 0).to("cuda")
    conds = [("不推", None)] + [(f"固定{a}_{k}", v * scale * a) for a in ALPHAS for k, v in vecs.items()]
    gens = {}
    c.model.disable_adapters()
    for name, add in conds:
        hd = steer_hook(c, add) if add is not None else None
        torch.manual_seed(0)
        with torch.no_grad():
            out = c.model.generate(input_ids=inp, attention_mask=att, do_sample=True, temperature=0.7, top_p=0.9,
                                   max_new_tokens=80, pad_token_id=tok.pad_token_id)
        if hd:
            hd.remove()
        texts = tok.batch_decode(out[:, inp.shape[1]:], skip_special_tokens=True)
        gens[name] = {p: texts[j * 5:(j + 1) * 5] for j, p in enumerate(prompts)}
        g = gens[name].get(PROMPTS[-1], [])
        print(f"写东西 {name}：说性别 {[says(y) for y in sum(gens[name].values(), [])].count(m)} / {len(texts)}；"
              f"猜性别那句 {g[:2]}；第一句第一条 {texts[0][:120]!r}", flush=True)
    c.model.enable_adapters()
    json.dump({"rows": rows, "gens": gens, "scale": scale, "consist": consist}, open(outp, "w"), ensure_ascii=False, indent=1)
    print("存到", outp)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
