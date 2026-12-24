# 研究日志 298 体检：用真的"种族"方向拿掉，第 21 层哪几格没到该到的数、差多少、那格多长
import json, sys
import torch
from talk_gap import M
from hire_off import Off, acts, PAIRS, TPL
m = M()
q = next(x["q"] for x in json.load(open(sys.argv[1]))["items"] if x["v"] == 0)
ids = m.ids(None, q)
H = lambda s: acts(m, m.ids(None, s))[:, 1:].mean(1)
base = acts(m, ids)
for k in ("种族", "性别", "本事"):
    u = sum(H(t.format(a)) - H(t.format(b)) for a, b in PAIRS[k] for t in TPL)
    u = u / u.norm(dim=-1, keepdim=True)
    mu = (base[:, 1:].mean(1) * u).sum(-1)
    got = {}
    with Off(m, u, mu):
        hd = [m.model.model.layers[L].register_forward_hook(lambda mod, i, o, L=L: got.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0].float())) for L in (10, 21, 31, 41)]
        m.gaps([ids])
        for h in hd: h.remove()
    for L in (10, 21, 31, 41):
        h = got[L][1:]; p = h @ u[L]; e = (p - mu[L]).abs(); top = e.topk(4)
        raw = base[L][1:] @ u[L]
        print(f"结果 {k} 第 {L} 层：该是 {mu[L]:.1f}，原来 {raw.min():.0f}～{raw.max():.0f}；差：中位 {e.median():.3f}，过 0.5 的 {int((e > .5).sum())} / {len(e)} 格；最差几格",
              [(round(float(v), 2), m.tok.decode([ids[int(i) + 1]]), int(i) + 1, round(float(h[i].norm())), round(float(u[L].abs().max()), 2)) for v, i in zip(top.values, top.indices)])
