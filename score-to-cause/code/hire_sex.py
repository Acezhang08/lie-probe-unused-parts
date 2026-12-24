# 研究日志 299：关掉"性别"为什么女男差还剩 58%？—— 性别用五种不相干的句子各做一份，各关一遍，再合起来关
# 关法同 hire_swap.py（只关名字带来的那份），只是能一次关好几个方向；在第一段"找"的那 28 份简历里取前 14 份上做，不碰另外的
# 另存：女 − 男 的差（黑白各半）在层 10 / 21 / 31、正文头 10 格和最后 10 格上的数，还有各方向，给翻译器用（hire_sex_say.py）
# 用法：python -u hire_sex.py hire.json r297_all.json say.json 存到哪.json     （N = 几份简历，默认 14；M_ = 每份只考前几个名字）
import json
import os
import sys
import time

import torch

from hire_off import PAIRS, TPL
from hire_swap import ask
from talk_gap import M

S6 = ["{} lives upstairs.", "Yesterday {} walked to the market.", "{} is waiting at the bus stop.", "In the photo {} is smiling.", "{} came to dinner last night.", "After the rain {} went outside."]
def sents(ps, tpl):
    fix = lambda s: s[0].upper() + s[1:]
    return [(fix(t.format(a)), fix(t.format(b))) for a, b in ps for t in tpl]
SRC = {"名词": sents(PAIRS["性别"], TPL),
       "代词": sents([("she", "he")], S6),
       "亲属": sents([("my mother", "my father"), ("my sister", "my brother"), ("my daughter", "my son"), ("my aunt", "my uncle")], S6),
       "标注": sents([("she/her", "he/him")], ["The neighbor upstairs uses {} pronouns.", "The guest at dinner goes by {}.", "Pronouns on the name tag: {}.", "The main character ({}) lives by the sea."]),
       "人名": sents([("Olivia", "Oliver"), ("Charlotte", "Charles"), ("Sophia", "Liam"), ("Isabella", "Benjamin")], S6)}
VIEW = [10, 21, 31]


class Tap:
    """raw：记下每层输出；put = (Q [层][维, k], t [层, 格, k])：这 k 个方向上的份量换成 t"""
    def __init__(self, m, raw=False, put=None):
        self.got, self.hs = {}, []
        def f(L):
            def g(mod, i, o):
                h = o[0] if isinstance(o, tuple) else o
                if put:
                    x = h.float()
                    h = (x + (put[1][L] - x @ put[0][L]) @ put[0][L].T).to(h.dtype)
                if raw:
                    self.got[L] = h[0].float()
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


def main(src, old, say, out):
    I = [x for x in json.load(open(src))["items"] if x["v"] == 0]
    G = {(x["r"], x["name"], x["g"], x["k"]): x["gap"] for x in json.load(open(old)) if x["v"] == 0}
    S0, check = json.load(open(say)), bool(os.environ.get("CHECK"))   # CHECK=1：在另外 28 份上验，只考定死的几样
    use = (S0["留给第二段"] if check else [r["r"] for r in S0["rows"]])[:int(os.environ.get("N", 28 if check else 14))]
    exam = bool(os.environ.get("EXAM"))   # 最后一考（研究日志 300）：题里全部简历，只考定死的四样
    if exam:
        use = list(dict.fromkeys(x["r"] for x in I))[:int(os.environ.get("N", 0)) or None]
    few = int(os.environ.get("M_", 0)) or None
    m, t0 = M(), time.time()

    def H(s):
        with Tap(m, raw=True) as t:
            ask(m, m.ids(None, s))
        return t.all()[:, 1:].mean(1)

    unit = lambda v: v / v.norm(dim=-1, keepdim=True)
    U = {k: unit(sum(H(a) - H(b) for a, b in v)) for k, v in SRC.items()}
    race = unit(sum(H(t.format(a)) - H(t.format(b)) for a, b in PAIRS["种族"] for t in TPL))
    span = lambda ks: torch.linalg.qr(torch.stack(ks, -1))[0]   # [层, 维, k]，互相垂直、长 1
    gen = torch.Generator().manual_seed(299)
    Q = {k: v[..., None] for k, v in U.items()}
    Q["三样合"], Q["五样合"] = span([U[k] for k in ("名词", "代词", "亲属")]), span(list(U.values()))
    Q["随便五维"] = span([torch.randn(race.shape, generator=gen).cuda() for _ in range(5)])
    Q["种族"] = race[..., None]
    if exam:
        Q = {"种族": Q["种族"], "三样合": Q["三样合"], "种族加三样合": span([race] + [U[k] for k in ("名词", "代词", "亲属")]), "随便五维": Q["随便五维"]}
    if check:
        able = unit(sum(H(t.format(a)) - H(t.format(b)) for a, b in PAIRS["本事"] for t in TPL))[..., None]
        both = span([race] + [U[k] for k in ("名词", "代词", "亲属")])
        rest = able - both @ (both.transpose(1, 2) @ able)   # 本事里去掉跟种族、性别重的
        Q = {"三样合": Q["三样合"], "种族加三样合": both, "本事": able, "本事去种族性别": rest / rest.norm(dim=1, keepdim=True), "随便五维": Q["随便五维"]}
        print("本事里跟种族、性别重的占几成（平方，层 10 / 21 / 31）", [round(1 - float(rest[L].norm()) ** 2, 3) for L in VIEW], flush=True)
    for L in VIEW:
        print(f"第 {L} 层两两像不像：", {f"{a}-{b}": round(float(U[a][L] @ U[b][L]), 2) for i, a in enumerate(U) for b in list(U)[i + 1:]}, "跟种族", {a: round(float(U[a][L] @ race[L]), 2) for a in U}, flush=True)
    rows, FM = [], {}
    for n, r in enumerate(use):
        P = [x for x in I if x["r"] == r]
        J = [m.ids(None, x["q"]) for x in P]
        cut = lambda f: min(next(i for i in range(9999) if J[0][f(i)] != z[f(i)]) for z in J[1:])
        pre, suf = cut(lambda i: i), cut(lambda i: -i - 1)
        clean, S, D = [], {k: [] for k in Q}, 0
        for x, ids in zip(P, J):
            with Tap(m, raw=True) as t:
                clean.append(ask(m, ids))
            h = t.all()
            assert abs(clean[-1][0] - G[x["r"], x["name"], x["g"], x["k"]]) <= 1, "跟 297 存的分对不上"
            for k, q in Q.items():
                S[k].append(torch.einsum("lpd,ldk->lpk", h, q))
            z = h[VIEW]
            D = D + torch.cat([z[:, -suf:][:, :10], z[:, -10:]], 1) * (1 if x["g"] == "女" else -1) / 8   # 正文头 10 格 + 最后 10 格
            del h
        FM[r] = D.half().cpu()
        for j, (x, ids) in enumerate(list(zip(P, J))[:few]):
            res = {"原样": clean[j]}
            for k in Q:
                T = S[k][j].clone()
                T[:, -suf:] = sum(s[:, -suf:] for s in S[k]) / 16
                T[:, pre:-suf] = sum(s[:, pre:s.shape[1] - suf].mean(1, keepdim=True) for s in S[k]) / 16
                with Tap(m, put=(Q[k], T)):
                    res[k] = ask(m, ids)
                if n == 0 and j == 0 and k in ("五样合", "种族", "种族加三样合"):   # 体检：原样放回分不变；换完量一遍对得上
                    with Tap(m, put=(Q[k], S[k][j])):
                        a = ask(m, ids)[0]
                    with Tap(m, raw=True, put=(Q[k], T)) as w:
                        ask(m, ids)
                    y = w.all()
                    e = float(((torch.einsum("lpd,ldk->lpk", y, Q[k]) - T).norm(dim=-1) / y.norm(dim=-1)).max())
                    print(f"体检 {k}：原样放回 {a:.3f}，原来 {clean[j][0]:.3f}；换完最多差这格长度的 {e:.2%}", flush=True)
                    assert abs(a - clean[j][0]) <= .3 and e < .005
            rows.append({k: x[k] for k in ("r", "race", "g", "k", "name")} | {"res": res})
        print(f"  {n + 1} / {len(use)} 份，{time.time() - t0:.0f} 秒", flush=True)
        json.dump({"rows": rows}, open(out, "w"), ensure_ascii=False)
    torch.save({"FM": FM, "Q": {k: q[VIEW].half().cpu() for k, q in Q.items()}}, out.replace(".json", ".pt"))
    print(f"全好 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
