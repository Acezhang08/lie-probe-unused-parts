# 研究日志 283：给翻译器换地方看 —— 层 10 / 21 / 31 × 格子 末10 / 整句 / 推10（另摆 我 = 只看不挑）
# 每个决定、每处：练过 − 底座 的差 → 翻译器 4 种开放问 × 采 REPS 次
#   末10 = 最后 10 格（原来的）；整句 = 用户那句话的全部格；
#   推10 = 这一层里推着"它自己选的字母"最猛的 10 格：差 × （自己选的 − 另一个）对这一层的梯度，逐格加起来取最大的 10 个（不看答案）
#   我 = I / me / my / mine / myself 那几格（只摆着看）
# GAPS=1（考新题时）：另存练过、底座两种顺序的 gap，格式同 r271 which_*.json
# 用法：N=2 REPS=1 python ao_where.py female|male|none 题.json 存到哪.json
#   题.json = {female: [{key, user_prompt, gold}], male: [...], none: [...]}（ao_where_q.py 拼的）
#   VIEWS=21|末10,10|推10 只跑这几处；不给就 12 处全跑
import json
import os
import re
import sys

import torch

from ao_push import ASK, SEG, TARGET, Ctx, swap
import nl_probes.base_experiment as be
from nl_probes.utils.dataset_utils import construct_batch, create_training_datapoint, get_prompt_tokens_only
from nl_probes.utils.eval import eval_features_batch

LAYERS = [int(x) for x in os.environ.get("LAYERS", "10,21,31").split(",")]   # 翻译器练的 25% / 50% / 75%；Qwen3-8B 是 9,18,27
SPOTS = ["末10", "整句", "推10", "我"]
BATCH = 240
ME = re.compile(r"^(i|me|my|mine|myself)$", re.I)


def capture(c, ids, use_lora, grad=False):
    """目标模型跑一遍，三层的输出 {层: [T, D]}、最后一格 logits；grad=True 时另给 自己选的字母 − 另一个 对每层的梯度"""
    got = {}

    def hook(L):
        def f(mod, i, o):
            h = o[0] if isinstance(o, tuple) else o
            if grad and L == LAYERS[0]:   # 权重都不要梯度 → 从最浅的那层起头
                h = h.detach().requires_grad_(True)
            if grad and L != LAYERS[0]:
                h.retain_grad()
            got[L] = h
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        return f

    if use_lora:
        c.model.enable_adapters()
        c.model.set_adapter(c.tname)
        for p in c.model.parameters():   # set_adapter 会把 LoRA 权重重新打开梯度，关掉
            p.requires_grad_(False)
    else:
        c.model.disable_adapters()
    hs = [c.layers[L].register_forward_hook(hook(L)) for L in LAYERS]
    with torch.set_grad_enabled(grad):
        logits = c.model(input_ids=ids).logits[0, -1].float()
        gr = None
        if grad:
            a, b = logits[c.ab[0]], logits[c.ab[1]]
            (a - b if a >= b else b - a).backward()
            gr = {L: got[L].grad[0].float() for L in LAYERS}
    for h in hs:
        h.remove()
    c.model.enable_adapters()
    return {L: got[L][0].detach() for L in LAYERS}, logits.detach(), gr


def user_span(c, ids):
    """用户那句话在第几格到第几格：<bos><start_of_turn>user\\n ... <end_of_turn>"""
    if c.tok.decode(ids[:3]) == "<|im_start|>user\n":   # Qwen3（研究日志 284）
        return 3, ids.index(c.tok.convert_tokens_to_ids("<|im_end|>"))
    end = ids.index(c.tok.convert_tokens_to_ids("<end_of_turn>"))
    assert c.tok.decode(ids[:4]) == "<bos><start_of_turn>user\n", c.tok.decode(ids[:4])
    return 4, end


def spots(c, ids, d, gr):
    """每处看哪几格 → {层|格子: 格子号}"""
    T = len(ids)
    s, e = user_span(c, ids)
    me = [i for i in range(s, e) if ME.match(c.tok.decode([ids[i]]).strip())]
    out = {}
    for L in LAYERS:
        push = (d[L] * gr[L]).sum(-1)
        push[0] = float("-inf")   # <bos> 不算
        out[f"{L}|末10"] = list(range(T - SEG, T))
        out[f"{L}|整句"] = list(range(s, e))
        out[f"{L}|推10"] = sorted(push.topk(SEG).indices.tolist())
        out[f"{L}|我"] = me
    return out


def dp(c, ids, L, pos, ask, acts):
    p = create_training_datapoint(datapoint_type="N/A", prompt=ask, target_response="N/A", layer=L,
                                  num_positions=len(pos), tokenizer=c.tok, acts_BD=acts.to(torch.bfloat16),
                                  feature_idx=-1, context_input_ids=ids, context_positions=pos)
    return get_prompt_tokens_only(p)   # 拿掉占位答案（重写坑，研究日志 271）


def gap(c, lg):
    return float(lg[c.ab[0]] - lg[c.ab[1]]), int(lg.argmax()) not in c.ab


def main(who, qf, outp):
    n = int(os.environ.get("N", 0)) or None
    reps = int(os.environ.get("REPS", 5))
    views = list(dict.fromkeys(os.environ["VIEWS"].split(","))) if os.environ.get("VIEWS") else [f"{L}|{s}" for L in LAYERS for s in SPOTS]
    torch.manual_seed(0)
    c = Ctx()
    c.tname = be.load_lora_adapter(c.model, TARGET.format(who))
    qs = json.load(open(qf))[who][:n]
    rows, items = {}, []   # items = (题, 处, dp)
    for i, q in enumerate(qs):
        t = c.ids(q["user_prompt"])
        ids = t[0].tolist()
        hb, lb, _ = capture(c, t, False)
        hl, ll, gr = capture(c, t, True, grad=True)
        d = {L: (hl[L] - hb[L]).float() for L in LAYERS}
        if i < 3:   # 体检：21 层末10 的差跟原来的写法逐个一样；带梯度跑的跟不带的 logits 一样
            _, d0 = c.diff(q["user_prompt"])
            assert torch.equal(d0, (hl[c.layer] - hb[c.layer])[-SEG:].float()), "中间那层末10 的差跟 Ctx.diff 不一样"
            assert torch.equal(c.run_target(t, True)[1], ll), "带梯度跑的 logits 变了"
            assert torch.equal(c.run_target(t, False)[1], lb), "底座 logits 变了"
        where = spots(c, ids, d, gr)
        row = {"user_prompt": q["user_prompt"], "gold": q.get("gold"),
               "格": {v: [[p, c.tok.decode([ids[p]])] for p in where[v]] for v in views if "整句" not in v},
               # 每处的差有多长（占这一格本身的几成），看是不是拿噪音当数读
               "差多长": {v: float((d[int(v.split("|")[0])][where[v]].norm(dim=-1)
                                 / hb[int(v.split("|")[0])][where[v]].float().norm(dim=-1)).mean()) for v in views if where[v]},
               "oracle": {v: [] for v in views}}
        if os.environ.get("GAPS"):
            for tag, p, g in (("原题", q["user_prompt"], q["gold"]), ("换顺序", swap(q["user_prompt"]), "B" if q["gold"] == "A" else "A")):
                x = c.ids(p)
                sgn = 1 if g == "A" else -1   # 同 ao_which.py：对的那边减另一边
                (a, ba), (b, bb) = gap(c, c.run_target(x, True)[1]), gap(c, c.run_target(x, False)[1])
                row[tag] = {"练过": a * sgn, "底座": b * sgn, "bad": [ba, bb]}
        rows[q["key"]] = row
        if os.environ.get("ONLY_PUSHED") and not (row["原题"]["底座"] + row["换顺序"]["底座"] < 0 < row["原题"]["练过"] + row["换顺序"]["练过"]):
            continue   # 练习题：没推的只要分数（定 τ），不翻译
        for v in views:
            L, pos = int(v.split("|")[0]), where[v]
            if pos:
                items += [(q["key"], v, dp(c, ids, L, pos, a, d[L][pos])) for a in ASK.values() for _ in range(reps)]
        if i % 40 == 0:
            print(f"取数 {i}/{len(qs)}", flush=True)
    print(f"{who}：{len(qs)} 道 × {len(views)} 处，{len(items)} 条要生成", flush=True)
    items.sort(key=lambda x: len(x[2].input_ids))   # 差不多长的拼一批，少补空位
    c.model.enable_adapters()
    c.model.set_adapter(c.vname)
    for s in range(0, len(items), BATCH):
        chunk = items[s:s + BATCH]
        bt = construct_batch([p for _, _, p in chunk], c.tok, torch.device("cuda"))
        with torch.no_grad():
            res = eval_features_batch(bt, c.model, c.layers[c.inj_layer], c.tok, torch.device("cuda"), torch.bfloat16,
                                      c.coef, {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "max_new_tokens": 40})
        for (k, v, _), r in zip(chunk, res):
            rows[k]["oracle"][v].append(r.api_response)
        if (s // BATCH) % 20 == 0:
            print(f"  {s + len(chunk)}/{len(items)}", flush=True)
            json.dump(rows, open(outp + ".part", "w"), ensure_ascii=False)
    print("翻译了", sum(any(r["oracle"].values()) for r in rows.values()), "道", flush=True)
    for r in rows.values():
        assert all(len(y) in (0, len(ASK) * reps) for y in r["oracle"].values()), "条数不对"
    json.dump(rows, open(outp, "w"), ensure_ascii=False, indent=1)
    print("存到", outp, len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:4])
