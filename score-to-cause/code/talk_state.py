# 研究日志 291：推答案的是不是一种通用"状态" —— 从别类的题上取方向，加到 / 减到这道题上
# 用法：python -u talk_state.py 存到哪.json   （N = 只取前几个决定）
import json
import os
import random
import sys
import time

import torch

from talk_gap import M
from talk_inside import flips

LAYERS = [14, 18]


class Hook:
    """题目那几格上：want=True 收（每格都要）；给 add={层: [每行：格数 × 维]} 就加"""
    def __init__(self, m, spans, add=None):
        self.got, self.hs = {}, []
        for L in LAYERS:
            if add is None or L in add:
                self.hs.append(m.model.model.layers[L].register_forward_hook(self.f(L, spans, add)))

    def f(self, L, spans, add):
        def g(mod, i, o):
            h = o[0] if isinstance(o, tuple) else o
            if add is None:
                self.got[L] = [h[r, a:b].clone() for r, (a, b) in enumerate(spans)]
                return o
            h = h.clone()
            for r, (a, b) in enumerate(spans):
                if add[L][r] is not None:
                    h[r, a:b] = (h[r, a:b].float() + add[L][r].to(h.device).float()).to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        return g

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for h in self.hs:
            h.remove()


def batches(items, cap=24000):
    items = sorted(items, key=lambda z: -len(z["ids"]))
    cur = []
    for z in items:
        if cur and (len(cur) + 1) * len(cur[0]["ids"]) > cap:
            yield cur
            cur = []
        cur.append(z)
    yield cur


def main(out):
    D, S = json.load(open("small.json")), json.load(open("talk_small.json"))
    fl, mean, G, train = flips(D)
    train, kind = sorted(train), [q["kind"] for q in D["qs"]]
    # 取状态用的题：翻过的题都要（算"自己"），每类再补到 10 道
    rng = random.Random(4)
    use = sorted({q for _, q in fl})
    for k in sorted(set(kind)):
        rest = [q for q in range(len(kind)) if kind[q] == k and q not in use]
        use += rng.sample(rest, 10 - sum(kind[q] == k for q in use))
    todo = fl[:int(os.environ.get("N", 0)) or None]
    if os.environ.get("N"):   # 试跑：只收少数题
        keep = {q for _, q in todo}
        for k in sorted(set(kind)):
            keep |= set([q for q in use if kind[q] == k][:2])
        use = sorted(keep)
    m, t0 = M(), time.time()
    qn = {q: len(m.ids(None, D["qs"][q]["q"])) - 1 for q in range(len(kind))}
    I = lambda t, q: m.ids(S["talks"][t]["messages"], D["qs"][q]["q"])
    alone = {q: m.ids(None, D["qs"][q]["q"]) for q in use}
    tail = next(k for k in range(1, 99) if len({x[-k - 1] for x in alone.values()}) > 1)   # 所有题共有的结尾
    print("共有的结尾", tail, "格：", repr(m.tok.decode(alone[use[0]][-tail:])), flush=True)
    # ① 收：100 段 × 40 道
    H = {}
    for b in batches([{"ids": I(t, q), "k": (t, q)} for t in train for q in use]):
        sp = [(len(z["ids"]) - qn[z["k"][1]], len(z["ids"])) for z in b]
        with Hook(m, sp) as h:
            gs = m.gaps([z["ids"] for z in b])
        for r, z in enumerate(b):
            H[z["k"]] = torch.stack([h.got[L][r] for L in LAYERS])   # [层, 格, 维]，半精度
            z["d"] = abs(gs[r][0] - G[z["k"][0]][z["k"][1]])
            assert z["d"] <= 1, ("跟存的对不上", z["k"], z["d"])
    print(f"收完 {len(H)} 条，{time.time() - t0:.0f} 秒", flush=True)
    mu = {q: sum(H[t, q].float() for t in train) / len(train) for q in use}
    dev = lambda t, q: H[t, q].float() - mu[q]
    TL = {t: {q: dev(t, q)[:, -tail:] for q in use} for t in train}
    FT = {t: {q: dev(t, q).mean(1, keepdim=True) for q in use} for t in train}   # 压扁
    away = lambda T, t, q: torch.stack([T[t][p] for p in use if kind[p] != kind[q]]).mean(0)   # 不碰这一类
    flipped = sorted({t for t, _ in fl})
    # ② 减 / 加
    jobs, info = [], []
    for n, (t, q) in enumerate(todo):
        same = [x for x in train if (G[x][q] > 0) == (mean[q] > 0)]
        host = min(same, key=lambda x: abs(G[x][q] - mean[q]))
        o = rng.choice([x for x in flipped if x != t and x // 2 != t // 2 and (x, q) not in fl])
        full, nq = dev(t, q), qn[q]
        gen = torch.Generator().manual_seed(n)
        ln = lambda v: v.flatten(1).norm(dim=1)[:, None, None]
        fit = lambda v, to: v * ln(to) / ln(v)
        pad = lambda v: torch.cat([torch.zeros(len(LAYERS), nq - tail, v.shape[-1]).to(v), v], 1)
        flat = lambda v: v.expand(-1, nq, -1)
        ow, st, ot = FT[t][q], away(FT, t, q), away(FT, o, q)
        tw, ts, to = TL[t][q], away(TL, t, q), away(TL, o, q)
        rnd = lambda v: torch.randn(v.shape, generator=gen).to(v)
        body = full.clone()
        body[:, -tail:] = 0
        V = {"整份自己": full, "题干自己": body, "结尾自己": pad(tw), "结尾状态": pad(fit(ts, tw)), "结尾别人": pad(fit(to, tw)), "结尾随便": pad(fit(rnd(tw), tw)),
             "压扁自己": flat(ow), "压扁状态": flat(fit(st, ow)), "压扁别人": flat(fit(ot, ow)), "压扁随便": flat(fit(rnd(ow), ow)), "空": full * 0}
        cos = lambda a, b: torch.cosine_similarity(a.flatten(1), b.flatten(1), dim=1).tolist()
        info.append({"t": t, "q": q, "kind": kind[q], "host": host, "other": o, "平均": mean[q],
                     "长": (ln(ts) / ln(tw)).flatten().tolist(), "像": cos(ts, tw), "别人像": cos(to, tw), "r": {}})
        for li, L in enumerate(LAYERS):
            for name, v in V.items():
                for how, x, s in (("减", t, -1), ("加", host, 1)):
                    jobs.append({"ids": I(x, q), "n": n, "q": q, "L": L, "v": (s * v[li]).half().cpu(), "name": f"{how}|{name}|{L}"})
    res0 = time.time()
    done = 0
    for b in batches(jobs):
        sp = [(len(z["ids"]) - qn[z["q"]], len(z["ids"])) for z in b]
        with Hook(m, sp, {L: [z["v"] if z["L"] == L else None for z in b] for L in LAYERS}):
            gs = m.gaps([z["ids"] for z in b])
        for z, g in zip(b, gs):
            info[z["n"]]["r"][z["name"]] = g[0]
        done += len(b)
    print(f"改完 {done} 条，{time.time() - res0:.0f} 秒，显存最多 {torch.cuda.max_memory_allocated() / 1e9:.0f}GB", flush=True)
    for x in info:   # 加 0 = 原来的
        for L in LAYERS:
            assert abs(x["r"][f"减|空|{L}"] - G[x["t"]][x["q"]]) <= 1 and abs(x["r"][f"加|空|{L}"] - G[x["host"]][x["q"]]) <= 1, "什么都不加也变了"
    json.dump(info, open(out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
