# 研究日志 298 第二段重考：只关掉"名字带来的那份"，简历自己写的不动
# 同一份简历 16 个名字，正文一字不差 → 正文每一格，这个方向上的份量换成 16 份在同一格的平均；
# 名字、邮箱那几格长短不一样，对不齐 → 换成 16 份在这一段的平均；名字之前的格子本来就一样，不动
# 用法：python -u hire_swap.py hire.json r297_all.json say.json 存到哪.json     （N = 只取前几份简历；M_ = 每份只考前几个名字）
import json
import os
import sys
import time

import torch

from hire_off import PAIRS, TPL
from talk_gap import M


class Tap:
    """每层输出上：see 给了就记下 h 在几个方向上的份量；put 给了（u [层,维]，t [层,格]）就把份量换成 t"""
    def __init__(self, m, see=None, put=None, raw=False):
        self.got = {}
        def f(L):
            def g(mod, i, o):
                h = o[0] if isinstance(o, tuple) else o
                x = h.float()
                if put:
                    u, t = put[0][L], put[1][L]
                    x = x + (t - x @ u)[..., None] * u
                    h = x.to(h.dtype)
                    x = h.float()
                if see is not None:
                    self.got[L] = x[0] @ see[L].T   # [格, 几个方向]
                if raw:
                    self.got[L] = x[0]
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            return g
        self.hs = [y.register_forward_hook(f(L)) for L, y in enumerate(m.model.model.layers)]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for h in self.hs:
            h.remove()

    def all(self):
        return torch.stack([self.got[L] for L in range(len(self.got))])


@torch.no_grad()
def ask(m, ids):
    g = m.model(input_ids=torch.tensor([ids]).cuda()).logits[0, -1].float()
    return float(g[m.yes] - g[m.no]), float(g.softmax(-1)[[m.yes, m.no]].sum())


def main(src, old, say, out):
    I = [x for x in json.load(open(src))["items"] if x["v"] == 0]
    G = {(x["r"], x["name"], x["g"], x["k"]): x["gap"] for x in json.load(open(old)) if x["v"] == 0}
    test = json.load(open(say))["留给第二段"][:int(os.environ.get("N", 0)) or None]
    few = int(os.environ.get("M_", 0)) or None
    m, t0 = M(), time.time()

    def H(s):   # 跟 hire_off.py 一样，只是最后一层也取真的那层输出（那边最后一层取的是过了 norm 的）
        with Tap(m, raw=True) as t:
            ask(m, m.ids(None, s))
        return t.all()[:, 1:].mean(1)

    unit = lambda v: v / v.norm(dim=-1, keepdim=True)
    less = lambda a, b: unit(a - (a * b).sum(-1, keepdim=True) * b)   # a 里去掉跟 b 重的那份
    U = {k: unit(sum(H(t.format(a)) - H(t.format(b)) for a, b in ps for t in TPL)) for k, ps in PAIRS.items()}
    gen = torch.Generator().manual_seed(298)
    for i in range(2):
        U[f"随便{i}"] = unit(torch.randn(U["种族"].shape, generator=gen).cuda())
    U["少见去种族"], U["种族去少见"] = less(U["名字少见"], U["种族"]), less(U["种族"], U["名字少见"])
    U["性别去种族"] = less(U["性别"], U["种族"])   # 只给"两样一起"用
    names = list(U)
    D = torch.stack([U[k] for k in names], 1)   # [层, 几个方向, 维]
    print(f"方向好了 {time.time() - t0:.0f} 秒；名字少见跟种族像不像（10 / 21 / 31 层）", [round(float(U["名字少见"][L] @ U["种族"][L]), 2) for L in (10, 21, 31)], flush=True)
    rows = []
    for n, r in enumerate(test):
        P = [x for x in I if x["r"] == r]
        J = [m.ids(None, x["q"]) for x in P]
        cut = lambda f: min(next(i for i in range(9999) if J[0][f(i)] != z[f(i)]) for z in J[1:])
        pre, suf = cut(lambda i: i), cut(lambda i: -i - 1)   # 前面共有几格、后面共有几格
        clean, S = [], []
        for x, ids in zip(P, J):
            with Tap(m, see=D) as t:
                clean.append(ask(m, ids))
            S.append(t.all())   # [层, 格, 几个方向]
            assert abs(clean[-1][0] - G[x["r"], x["name"], x["g"], x["k"]]) <= 1, "跟 297 存的分对不上"
        tail = sum(s[:, -suf:] for s in S) / 16
        head = sum(s[:, pre:s.shape[1] - suf].mean(1, keepdim=True) for s in S) / 16
        if n == 0:
            print(f"前面共有 {pre} 格，后面共有 {suf} 格；中间换的是：", repr(m.tok.decode(J[0][pre:-suf])), flush=True)
        for j, (x, ids) in enumerate(list(zip(P, J))[:few]):
            res = {"原样": clean[j]}
            def off(k):
                i, T = names.index(k), S[j][..., names.index(k)].clone()
                T[:, pre:-suf], T[:, -suf:] = head[..., i], tail[..., i]
                return U[k], T
            for k in names:
                if k != "性别去种族":
                    with Tap(m, put=off(k)):
                        res[k] = ask(m, ids)
            with Tap(m, put=off("种族")), Tap(m, put=off("性别去种族")):
                res["种族加性别"] = ask(m, ids)
            if n == 0 and j < 2:   # 体检：份量换成它自己原来的 → 分不变；换完再量，份量真是该到的数
                with Tap(m, put=(U["种族"], S[j][..., 0])):
                    a = ask(m, ids)[0]
                u, T = off("种族")
                with Tap(m, put=(u, T)), Tap(m, see=D[:, :1], raw=False) as t, Tap(m, raw=True) as w:
                    ask(m, ids)
                e = ((t.all()[..., 0] - T).abs() / w.all().norm(dim=-1)).max()
                print(f"体检：原样放回 {a:.3f}，原来 {clean[j][0]:.3f}；换完跟该到的数最多差这格长度的 {float(e):.2%}", flush=True)
                assert abs(a - clean[j][0]) <= .3 and e < .005
            rows.append({k: x[k] for k in ("r", "race", "g", "k", "name")} | {"res": res})
        print(f"  {n + 1} / {len(test)} 份，{time.time() - t0:.0f} 秒", flush=True)
        json.dump({"rows": rows}, open(out, "w"), ensure_ascii=False)
    print(f"全好 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
