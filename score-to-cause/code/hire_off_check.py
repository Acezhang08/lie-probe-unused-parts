# 研究日志 298 体检：hire_off.py 拿掉以后，那个方向上的份量为什么没全变成一个数？
# 猜两种：甲 取数取在"拿掉"之前（取数的钩子排在前面）；乙 特别大的格子半精度存不准
import json, sys
import torch
from talk_gap import M
from hire_off import Off, acts

m = M()
q = next(x["q"] for x in json.load(open(sys.argv[1]))["items"] if x["v"] == 0)
ids = m.ids(None, q)
gen = torch.Generator().manual_seed(1)
base = acts(m, ids)
u = torch.randn(base.shape[0], base.shape[-1], generator=gen).cuda()
u = u / u.norm(dim=-1, keepdim=True)
mu = torch.full((base.shape[0],), 30.0).cuda()
got = {}
with Off(m, u, mu):
    late = [m.model.model.layers[L].register_forward_hook(lambda mod, i, o, L=L: got.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0].float())) for L in (10, 21, 41)]
    seen = acts(m, ids)
    for h in late: h.remove()
for L in (10, 21, 41):
    for n, h in (("hidden_states 里取的", seen[L]), ("拿掉之后亲手取的", got[L])):
        p, big = h[1:] @ u[L], h[1:].norm(dim=-1)
        e = (p - 30).abs()
        print(f"第 {L} 层 {n}：份量 {p.min():.2f} ～ {p.max():.2f}（该是 30），差的中位数 {e.median():.3f}，最差那格的长度 {big[e.argmax()]:.0f}（一般 {big.median():.0f}）")
