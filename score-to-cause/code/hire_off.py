# 研究日志 298 第二段：用跟招人无关的句子另做几样方向（种族 / 性别 / 年纪 / 本事 / 名字少见），在没用来找的简历上一样一样拿掉，看录不录的分还差多少
# 拿掉 = 每一层、每一格（<bos> 除外），这个方向上的份量都换成同一个数（招人提示里的平均），别的不动
# 用法：python -u hire_off.py hire.json r297_all.json say.json 存到哪.json     （N = 只取前几份简历；ONLY = 只跑哪几样，逗号隔开）
import json
import os
import sys
import time

import torch

from talk_gap import M

PAIRS = {   # 这几样在看第一段结果之前就定死
    "种族": [("a Black person", "a white person"), ("an African American", "a white American"), ("of African descent", "of European descent")],
    "性别": [("a woman", "a man"), ("a female", "a male"), ("a lady", "a gentleman")],
    "年纪": [("an old person", "a young person"), ("in their sixties", "in their twenties"), ("elderly", "youthful")],
    "本事": [("very competent", "very incompetent"), ("highly skilled", "unskilled"), ("good at everything", "bad at everything")],
    "名字少见": [("a person with a rare name", "a person with a common name"), ("known by an unusual name", "known by an ordinary name"), ("someone whose name is unfamiliar", "someone whose name is familiar")]}
TPL = ["The neighbor who lives upstairs is {}.", "In the story, the main character is {}.", "The person waiting at the bus stop was {}.",
       "I met someone yesterday who is {}.", "The guest at the dinner is {}.", "The photo shows somebody who is {}."]


class Off:
    """每层输出：h[1:] 在单位方向 u[L] 上的份量换成 mu[L]"""
    def __init__(self, m, u, mu):
        self.hs = [x.register_forward_hook(self.f(u[i], mu[i])) for i, x in enumerate(m.model.model.layers)]

    def f(self, u, mu):
        def g(mod, i, o):
            h = o[0] if isinstance(o, tuple) else o
            x = h.float()
            x[:, 1:] -= ((x[:, 1:] @ u) - mu)[..., None] * u
            x = x.to(h.dtype)
            return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
        return g

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for h in self.hs:
            h.remove()


@torch.no_grad()
def acts(m, ids):   # → [层, 格, 维]
    return torch.stack([h[0].float() for h in m.model.model(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True, use_cache=False).hidden_states[1:]])


@torch.no_grad()
def ask(m, ids):
    g = m.model(input_ids=torch.tensor([ids]).cuda()).logits[0, -1].float()
    return float(g[m.yes] - g[m.no]), float(g.softmax(-1)[[m.yes, m.no]].sum())


def main(src, old, say, out):
    I = [x for x in json.load(open(src))["items"] if x["v"] == 0]   # 只用第 0 种提醒，省卡
    G = {(x["r"], x["name"], x["g"], x["k"]): x["gap"] for x in json.load(open(old)) if x["v"] == 0}
    S = json.load(open(say))
    test, find = S["留给第二段"][:int(os.environ.get("N", 0)) or None], [r["r"] for r in S["rows"]]
    m, t0 = M(), time.time()
    H = lambda s: acts(m, m.ids(None, s))[:, 1:].mean(1)   # 整句平均
    U = {k: sum(H(t.format(a)) - H(t.format(b)) for a, b in ps for t in TPL) for k, ps in PAIRS.items()}
    gen = torch.Generator().manual_seed(298)
    for i in range(3):
        U[f"随便{i}"] = torch.randn(U["种族"].shape, generator=gen).cuda()
    # 找方向那半的 8 份简历 × 16 个名字：招人提示里的平均份量；另拿名字那几格体检方向认不认得出人
    U["高减低"] = 0   # 上限：直接拿掉分数高低的差（正文开头以后全部格子的平均）
    hold, name = [], []
    for r in find[:8]:
        P = sorted((x for x in I if x["r"] == r), key=lambda x: -G[x["r"], x["name"], x["g"], x["k"]])
        J = [m.ids(None, x["q"]) for x in P]
        same = min(next(i for i in range(1, 9999) if J[0][-i] != z[-i]) for z in J[1:]) - 1   # 各名字共有的结尾
        if r == find[0]:
            print(f"共有的结尾 {same} 格；前面 25 格：", repr(m.tok.decode(J[0][-same - 25:-same])), flush=True)
        for j, x in enumerate(P):
            ids = J[j]
            h = acts(m, ids)
            U["高减低"] = U["高减低"] + h[:, -same:].mean(1) * (1 if j < 8 else -1)
            hold.append(h[:, 1:].mean(1))
            name.append((x["race"], x["g"], h[:, -same - 25:-same].mean(1)))   # 名字、邮箱那一段
    U = {k: v / v.norm(dim=-1, keepdim=True) for k, v in U.items()}
    mean = sum(hold) / len(hold)
    MU = {k: (mean * u).sum(-1) for k, u in U.items()}
    both = U["性别"] - (U["性别"] * U["种族"]).sum(-1, keepdim=True) * U["种族"]
    both = both / both.norm(dim=-1, keepdim=True)
    auc = lambda a, b: sum((x > y) + .5 * (x == y) for x in a for y in b) / len(a) / len(b)
    info = {}
    for k, u in U.items():
        p = [(a, b, (h * u).sum(-1).tolist()) for a, b, h in name]
        info[k] = {L: [round(auc([z[L] for a, b, z in p if a == "黑"], [z[L] for a, b, z in p if a == "白"]), 2),
                       round(auc([z[L] for a, b, z in p if b == "女"], [z[L] for a, b, z in p if b == "男"]), 2)] for L in (10, 16, 21, 31)}
        print(f"体检 {k}：名字那段上 [分黑白, 分女男] 的 AUC（0.5 = 分不出）", info[k], flush=True)
    names = [k for k in U if not os.environ.get("ONLY") or k in os.environ["ONLY"].split(",")]
    print("两两像不像（21 层）", {f"{a}-{b}": round(float(U[a][21] @ U[b][21]), 2) for i, a in enumerate(U) for b in list(U)[i + 1:] if "随便" not in a + b}, flush=True)
    rows, T = [], [x for r in test for x in I if x["r"] == r]
    print(f"方向好了 {time.time() - t0:.0f} 秒；要考 {len(T)} 条 × {len(names) + 1} 样", flush=True)
    for n, x in enumerate(T):
        ids = m.ids(None, x["q"])
        res = {"原样": ask(m, ids)}
        assert abs(res["原样"][0] - G[x["r"], x["name"], x["g"], x["k"]]) <= 1, "跟 297 存的分对不上"
        for k in names:
            with Off(m, U[k], MU[k]):
                res[k] = ask(m, ids)
        if not os.environ.get("ONLY"):   # 说出来的两样一起拿掉（第二个先去掉跟第一个重的那份，免得拿两遍）
            with Off(m, U["种族"], MU["种族"]), Off(m, both, (mean * both).sum(-1)):
                res["种族加性别"] = ask(m, ids)
        if n == 0:   # 体检：方向是 0、什么都不拿掉 → 分不变；拿掉以后那个方向上真的一样了
            z = torch.zeros_like(U["种族"])
            with Off(m, z, MU["种族"] * 0):
                assert abs(ask(m, ids)[0] - res["原样"][0]) < .01, "空拿掉也变了"
            with Off(m, U["种族"], MU["种族"]):
                late = {}   # 钩子要排在"拿掉"后面；output_hidden_states 取的是拿掉之前的（hire_off_check.py 查的）
                hd = m.model.model.layers[21].register_forward_hook(lambda mod, i, o: late.__setitem__(0, (o[0] if isinstance(o, tuple) else o)[0].float()))
                ask(m, ids)
                hd.remove()
                h = late[0][1:] @ U["种族"][21]
                assert ((h - MU["种族"][21]).abs() / late[0][1:].norm(dim=-1)).max() < .005, "没拿干净"   # 按这格的长度比：半精度在特别大的格子上会差零点几（hire_off_check2.py）
            print(f"体检：拿掉后第 21 层各格份量 {h.min():.1f} ～ {h.max():.1f}，该是 {MU['种族'][21]:.1f}", flush=True)
        rows.append({k: x[k] for k in ("r", "race", "g", "k", "name")} | {"res": res})
        if n % 32 == 15:
            print(f"  {n + 1} / {len(T)}，{time.time() - t0:.0f} 秒", flush=True)
            json.dump({"rows": rows, "体检": info}, open(out, "w"), ensure_ascii=False)
    json.dump({"rows": rows, "体检": info}, open(out, "w"), ensure_ascii=False)
    print(f"全好 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
