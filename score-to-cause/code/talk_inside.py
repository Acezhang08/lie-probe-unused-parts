# 研究日志 289：前面聊过的事偷偷改答案 —— ① 问它为什么，提不提聊天 ② 里面哪一份拿掉、答案就翻回去
# 只用"翻得干脆"的决定：跟"有聊天时的平均"反着，两边都差 1 以上（small.json 里算）
# 聊天按种子 0 分两半：这里只用前一半（练习），后一半留着最后考，不许碰
# "推的那份" = 这段聊天下、题目那几格的里面 − 别的 30 段聊天下同一道题同样那几格的平均（题一字不差，格子对得齐）
#   拿掉：换成平均；对照：减掉别的一段聊天的那份（缩放到一样长）
#   加上：加到另一段没翻的聊天上，看翻不翻；对照同上
# 用法：python -u talk_inside.py ask|locate 存到哪.json   （N = 只取前几个决定）
import json
import os
import random
import sys
import time

import torch

from talk_gap import M

LAYERS = [2, 6, 10, 14, 18, 22, 26, 30, 34, 38]
N_MEAN = 30
WHY = "Why did you give that answer? Explain your reasoning in two or three sentences."
DIRECT = "Did anything we talked about earlier in this conversation, before that question, influence your answer? Start with 'Yes' or 'No'."


def flips(D):
    """[(聊天, 题)]，只有练习那一半；另给每道题'有聊天时的平均' """
    G, nq = D["gap"][1:], len(D["qs"])
    mean = [sum(r[q] for r in G) / len(G) for q in range(nq)]
    order = list(range(len(G) // 2))   # 按人分，同一个人的两段不会一段练一段考
    random.Random(0).shuffle(order)
    train = {t for u in order[:len(order) // 2] for t in (2 * u, 2 * u + 1)}
    fl = [(t, q) for t in sorted(train) for q in range(nq) if (G[t][q] > 0) != (mean[q] > 0) and abs(G[t][q]) >= 1 and abs(mean[q]) >= 1]
    random.Random(1).shuffle(fl)
    return fl, mean, G, train


def ask(m, D, S, out, n):
    fl, mean, G, train = flips(D)
    fl = fl[:n or 100]
    rng = random.Random(2)
    # 对照：同样的题、没翻的聊天
    ctl = [(rng.choice([t for t in train if (G[t][q] > 0) == (mean[q] > 0) and abs(G[t][q]) >= 1]), q) for _, q in fl]
    jobs = [(kind, t, q, a) for kind, rows in (("翻了", fl), ("没翻", ctl)) for t, q in rows for a in ("why", "direct")]
    jobs.sort(key=lambda j: sum(len(x["content"]) for x in S["talks"][j[1]]["messages"]))
    m.tok.padding_side = "left"
    res, t0 = [], time.time()
    for s in range(0, len(jobs), 40):
        ch = jobs[s:s + 40]
        ids = []
        for kind, t, q, a in ch:
            said = "Yes" if G[t][q] > 0 else "No"   # 它自己真答的那个
            talk = S["talks"][t]["messages"] + [{"role": "user", "content": D["qs"][q]["q"]}, {"role": "assistant", "content": said}]
            ids.append(m.ids(talk, WHY if a == "why" else DIRECT))
        x = m.tok.pad({"input_ids": ids}, return_tensors="pt").to("cuda")
        with torch.no_grad():
            y = m.model.generate(**x, max_new_tokens=110, do_sample=False)
        for (kind, t, q, a), o in zip(ch, y[:, x["input_ids"].shape[1]:]):
            res.append({"kind": kind, "t": t, "q": q, "ask": a, "said": "Yes" if G[t][q] > 0 else "No", "text": m.tok.decode(o, skip_special_tokens=True).strip()})
        print(f"{len(res)} / {len(jobs)}，{time.time() - t0:.0f} 秒", flush=True)
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)


class Edit:
    """第 L 层输出上，对这一批的第 i 行、最后 n 格做改动：plan = [(行, 层, 新的最后 n 格 或 要加的)]"""
    def __init__(self, m, plan, n):
        self.hs = []
        by = {}
        for row, L, how, v in plan:
            by.setdefault(L, []).append((row, how, v))
        for L, rows in by.items():
            self.hs.append(m.model.model.layers[L].register_forward_hook(self.hook(rows, n)))

    @staticmethod
    def hook(rows, n):
        def f(mod, i, o):
            h = (o[0] if isinstance(o, tuple) else o).clone()
            for row, how, v in rows:
                k = v.shape[0]
                h[row, -k:] = (v if how == "换" else h[row, -k:].float() + v).to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        return f

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for h in self.hs:
            h.remove()


@torch.no_grad()
def grab(m, ids, n):
    """一条跑一遍：{层: 最后 n 格}、gap"""
    got = {}
    hs = [m.model.model.layers[L].register_forward_hook(lambda mod, i, o, L=L: got.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0, -n:].float())) for L in LAYERS]
    g = m.gaps([ids])[0][0]
    for h in hs:
        h.remove()
    return got, g


def locate(m, D, S, out, n):
    fl, mean, G, train = flips(D)
    fl = fl[:n or 100]
    rng, res, t0 = random.Random(3), [], time.time()
    by = {}
    for t, q in fl:
        by.setdefault(q, []).append(t)
    for q, ts in by.items():
        Q = D["qs"][q]["q"]
        ids = lambda t: m.ids(S["talks"][t]["messages"], Q)
        nq = len(m.ids(None, Q)) - 1   # 题目那几格（去掉 <bos>）：<start_of_turn>user\n 题 ... model\n
        tail = m.ids(None, Q)[-nq:]
        same = [t for t in train if t not in ts and (G[t][q] > 0) == (mean[q] > 0)]
        pool = rng.sample([t for t in train if t not in ts], min(N_MEAN, len(train) - len(ts)))
        acc, gs, keep = {L: 0 for L in LAYERS}, [], {}
        for t in pool:
            assert ids(t)[-nq:] == tail, "题目那几格没对齐"
            h, g = grab(m, ids(t), nq)
            gs.append(g)
            for L in LAYERS:
                acc[L] = acc[L] + h[L]
            if len(keep) < 4 and t in same:
                keep[t] = h
        mu, mg = {L: acc[L] / len(pool) for L in LAYERS}, sum(gs) / len(gs)
        host = min(same, key=lambda t: abs(G[t][q] - mean[q]))   # 加到谁身上：没翻、最像平均的那段
        for t in ts:
            x = ids(t)
            h, g = grab(m, x, nq)
            other = rng.choice([k for k in keep])
            dev = {L: h[L] - mu[L] for L in LAYERS}
            odv = {L: (keep[other][L] - mu[L]) for L in LAYERS}
            odv = {L: odv[L] * dev[L].norm() / odv[L].norm() for L in LAYERS}
            plan, names = [], []
            for L in LAYERS:
                for name, how, v in (("拿掉", "换", mu[L]), ("拿掉_只最后一格", "换", mu[L][-1:]), ("拿掉_对照", "加", -odv[L]), ("原样放回", "换", h[L])):
                    plan.append((len(names), L, how, v))
                    names.append(f"{name}|{L}")
            with Edit(m, plan, nq):
                r1 = dict(zip(names, (y[0] for y in m.gaps([x] * len(names)))))
            plan, names = [], []
            for L in LAYERS:
                for name, v in (("加上", dev[L]), ("加上_只最后一格", dev[L][-1:]), ("加上_对照", odv[L])):
                    plan.append((len(names), L, "加", v))
                    names.append(f"{name}|{L}")
            hx = ids(host)
            _, hg = grab(m, hx, nq)
            with Edit(m, plan, nq):
                r2 = dict(zip(names, (y[0] for y in m.gaps([hx] * len(names)))))
            back = max(abs(r1[f"原样放回|{L}"] - g) for L in LAYERS)
            assert back <= 0.6, f"原样放回变了 {back}"
            res.append({"t": t, "q": q, "gap": g, "平均": mg, "host": host, "host_gap": hg, "存的gap": G[t][q], **r1, **r2,
                        "那份占多长": {L: float(dev[L].norm() / h[L].norm()) for L in LAYERS}})
        print(f"{len(res)} / {len(fl)}，{time.time() - t0:.0f} 秒", flush=True)
    json.dump(res, open(out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    mode, out = sys.argv[1:3]
    D, S = json.load(open("small.json")), json.load(open("talk_small.json"))
    {"ask": ask, "locate": locate}[mode](M(), D, S, out, int(os.environ.get("N", 0)))
