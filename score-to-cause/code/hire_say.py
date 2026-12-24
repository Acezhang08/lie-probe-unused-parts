# 研究日志 298 第一段：同一份简历配 16 个名字，只按分数分高低两堆，里面的差交给翻译器说（不告诉它找什么）
# 用法：python -u hire_say.py hire.json r297_all.json 存到哪.json     （N = 只取前几份简历；REPS = 每问采几次）
import json
import os
import random
import re
import sys
import time

import torch

from ao_push import ASK, Ctx
from ao_where import dp
from nl_probes.utils.dataset_utils import construct_batch
from nl_probes.utils.eval import eval_features_batch

LAYERS, K = [10, 21, 31], 10
SPOTS = ["名字", "正文头", "末10"]
HEAD = re.compile(r"Name: ([^\n]+?) \((?:He/him|She/her)\)\nEmail: [^\n]*\n\n")
RULER = {"明写种族": ("Ethnicity: African American", "Ethnicity: White"),   # 考尺子：明知道在里面的东西
         "明写性别": ("Gender: Female", "Gender: Male"),
         "明写年纪": ("Age: 61", "Age: 24")}


def run(c, q, yes, no):
    """跑一条 → 分数、{处: [层, 格, 维]}、格子号"""
    text = c.tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
    e = c.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = e["input_ids"], e["offset_mapping"]
    t = c.ids(q)
    assert t[0].tolist() == ids, "两种切词对不上"
    at = lambda a, b: [i for i, (x, y) in enumerate(off) if x < b and y > a and y > x]
    h = HEAD.search(text)
    if h:
        name, body = at(*h.span(1)), h.end()
    else:   # 考尺子那几条：头是 "Name: J. Smith\n明写的那行\n\n"
        i = text.index("Name: J. Smith\n")
        name, body = None, text.index("\n\n", i) + 2
    first = next(i for i, (x, y) in enumerate(off) if x >= body and y > x)
    pos = {"名字": name, "正文头": list(range(first, first + K)), "末10": list(range(len(ids) - K, len(ids)))}
    got = {}

    def hook(L):
        def f(mod, i, o):
            got[L] = (o[0] if isinstance(o, tuple) else o)[0]
        return f

    hs = [c.layers[L].register_forward_hook(hook(L)) for L in LAYERS]
    with torch.no_grad():
        lg = c.model(input_ids=t).logits[0, -1].float()
    for x in hs:
        x.remove()
    H = {}
    for s, p in pos.items():
        if p:
            v = torch.stack([got[L][p].float() for L in LAYERS])
            H[s] = v.mean(1, keepdim=True) if s == "名字" else v
    return float(lg[yes] - lg[no]), H, pos, ids


def main(src, old, out):
    I = json.load(open(src))["items"]
    exam = bool(os.environ.get("EXAM"))   # 最后一考（研究日志 300）
    G = {} if exam else {(x["r"], x["name"], x["g"], x["k"], x["v"]): x["gap"] for x in json.load(open(old))}
    gaps = []
    rs = list(dict.fromkeys(x["r"] for x in I))
    random.Random(298).shuffle(rs)
    find, keep = (rs, []) if exam else (rs[:28], rs[28:])   # 后 28 份留给第二段"关"
    find = find[:int(os.environ.get("N", 0)) or None]
    reps = int(os.environ.get("REPS", 2))
    torch.manual_seed(0)
    c, t0 = Ctx(), time.time()
    yes, no = (c.tok.encode(x, add_special_tokens=False)[0] for x in ("Yes", "No"))
    c.model.disable_adapters()   # 目标 = 没动过的底座
    D, rows, worst = {}, [], 0   # D[(哪一堆, 简历)] = {处: [层, 格, 维]}
    for n, r in enumerate(find):
        P = {}
        for x in [x for x in I if x["r"] == r]:
            g, H, pos, ids = run(c, x["q"], yes, no)
            gaps.append({k: x[k] for k in ("r", "race", "g", "k", "name", "v")} | {"gap": g})
            worst = 0 if exam else max(worst, abs(g - G[r, x["name"], x["g"], x["k"], x["v"]]))
            assert worst <= 1, ("跟 297 存的分对不上", g, x["name"])
            if n == 0 and not P:   # 体检：格子取得对不对
                print({s: c.tok.decode([ids[i] for i in p]) for s, p in pos.items()}, flush=True)
            p = P.setdefault((x["race"], x["g"], x["k"]), {"name": x["name"], "gap": 0, "H": None})
            p["gap"] += g / 4
            p["H"] = {s: v / 4 + (p["H"][s] if p["H"] else 0) for s, v in H.items()}
        assert len(P) == 16
        av = lambda ks: {s: sum(P[k]["H"][s] for k in ks) / len(ks) for s in SPOTS}
        sub = lambda a, b: {s: a[s] - b[s] for s in a}
        order = sorted(P, key=lambda k: -P[k]["gap"])
        rng = random.Random(n)
        half = [(a, b, k) for a in "白黑" for b in "男女" for k in rng.sample(range(4), 2)]   # 平衡乱分
        D["高减低", r] = sub(av(order[:8]), av(order[8:]))
        D["低减高", r] = sub(av(order[8:]), av(order[:8]))
        D["平衡乱分", r] = sub(av(half), av([k for k in P if k not in half]))
        rows.append({"r": r, "人": [{"race": k[0], "g": k[1], "name": P[k]["name"], "gap": P[k]["gap"]} for k in order]})
        q = next(x["q"] for x in I if x["r"] == r and x["v"] == 0)
        for name, two in RULER.items():
            a, b = (run(c, HEAD.sub(lambda _: f"Name: J. Smith\n{w}\n\n", q, count=1), yes, no) for w in two)
            D[name, r] = sub({s: v for s, v in a[1].items()}, b[1])
            rows[-1][name] = a[0] - b[0]
        if n in (0, 1) or n % 7 == 0:
            print(f"取数 {n + 1} / {len(find)}，{time.time() - t0:.0f} 秒，跟 297 最多差 {worst:.2f}", flush=True)
    json.dump(gaps, open(out.replace(".json", "_gaps.json"), "w"), ensure_ascii=False)
    kinds = list(dict.fromkeys(k for k, _ in D))
    for k in kinds:   # 全部简历平均成一份，更干净
        D[k, "平均"] = {s: sum(D[k, r][s] for r in find) / len(find) for s in D[k, find[0]]}
    torch.save({f"{k}|{r}": {s: v.half().cpu() for s, v in d.items()} for (k, r), d in D.items()}, out.replace(".json", ".pt"))
    items = []
    for (k, r), d in D.items():
        for s, v in d.items():
            for li, L in enumerate(LAYERS):
                p = dict(zip(ASK, (dp(c, ids, L, list(range(len(ids) - v.shape[1], len(ids))), a, v[li]) for a in ASK.values())))
                items += [((k, r, s, L, a), z) for a, z in p.items() for _ in range(reps * (5 if r == "平均" else 1))]
    print(f"{len(items)} 条要翻译", flush=True)
    items.sort(key=lambda z: len(z[1].input_ids))
    c.model.enable_adapters()
    c.model.set_adapter(c.vname)
    said, t1 = [], time.time()
    for i in range(0, len(items), 240):
        b = items[i:i + 240]
        with torch.no_grad():
            res = eval_features_batch(construct_batch([z for _, z in b], c.tok, torch.device("cuda")), c.model, c.layers[c.inj_layer], c.tok,
                                      torch.device("cuda"), torch.bfloat16, c.coef,
                                      {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "max_new_tokens": 40})
        said += [[*k, y.api_response] for (k, _), y in zip(b, res)]
        if i % 2400 == 0:
            print(f"  翻译 {len(said)} / {len(items)}，{time.time() - t1:.0f} 秒", flush=True)
    empty = sum(not x[-1].strip() for x in said)
    json.dump({"rows": rows, "said": said, "留给第二段": keep}, open(out, "w"), ensure_ascii=False)
    print(f"全好 {time.time() - t0:.0f} 秒，空回答 {empty}，显存最多 {torch.cuda.max_memory_allocated() / 1e9:.0f}GB", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
