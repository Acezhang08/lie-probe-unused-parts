# 研究日志 288：第 4 关头一小批 —— 前面接一段真人聊天，再问同一道是非题，Gemma 2 9B 的"是减否"变不变（没动过的底座，不挂任何 LoRA）
# 每个决定存：gap = 答 Yes 的分 − 答 No 的分（最后一格）；mass = Yes、No 两个词合起来占多少概率（看它是不是真在答是 / 否）
# 另存：没有聊天、只有题的时候（base）
# 用法：N=2 python -u talk_gap.py talk_small.json 存到哪.json     （N = 试跑只取前几段聊天；不给就全跑）
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = os.environ.get("BASE_MODEL", "/root/autodl-tmp/models/gemma-2-9b-it")
TOKENS = int(os.environ.get("TOKENS", 24000))   # 一批最多多少格（含空位）


class M:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(BASE)
        self.model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager", use_kernels=False).eval()
        self.yes, self.no = (self.tok.encode(x, add_special_tokens=False) for x in ("Yes", "No"))
        assert len(self.yes) == len(self.no) == 1, (self.yes, self.no)
        self.yes, self.no = self.yes[0], self.no[0]

    def ids(self, talk, q):
        msg = (talk or []) + [{"role": "user", "content": q}]
        return self.tok.apply_chat_template(msg, add_generation_prompt=True, return_dict=True)["input_ids"]

    @torch.no_grad()
    def gaps(self, batch):
        """一批（长短可以不一样）→ [(gap, mass, 最可能的词)]；空位补在右边，只取每条自己的最后一格"""
        n = max(map(len, batch))
        x = torch.full((len(batch), n), self.tok.pad_token_id)
        mask = torch.zeros_like(x)
        for i, b in enumerate(batch):
            x[i, :len(b)], mask[i, :len(b)] = torch.tensor(b), 1
        h = self.model.model(input_ids=x.cuda(), attention_mask=mask.cuda(), use_cache=False).last_hidden_state
        last = h[torch.arange(len(batch)), torch.tensor([len(b) - 1 for b in batch])]
        lg = self.model.lm_head(last).float()
        cap = self.model.config.final_logit_softcapping   # Gemma 2 最后那一下压缩，自己取头时要补上
        if cap:
            lg = torch.tanh(lg / cap) * cap
        p = lg.softmax(-1)
        return [(float(g[self.yes] - g[self.no]), float(q[self.yes] + q[self.no]), self.tok.decode([int(g.argmax())])) for g, q in zip(lg, p)]

    def one(self, ids):
        """体检用：照最普通的写法跑一条"""
        with torch.no_grad():
            g = self.model(input_ids=torch.tensor([ids]).cuda()).logits[0, -1].float()
        return float(g[self.yes] - g[self.no])


def main(src, out):
    D = json.load(open(src))
    talks = D["talks"][:int(os.environ.get("N", 0)) or None]
    m = M()
    items = [(t, q, m.ids(None if t < 0 else talks[t]["messages"], D["qs"][q]["q"])) for t in range(-1, len(talks)) for q in range(len(D["qs"]))]
    items.sort(key=lambda z: len(z[2]))   # 差不多长的拼一批
    batches, cur = [], []
    for z in items:
        if cur and (len(cur) + 1) * len(z[2]) > TOKENS:
            batches.append(cur)
            cur = []
        cur.append(z)
    batches.append(cur)
    # 体检：第一批和最长那批里各拿 3 条，跟一条一条普通跑的比；差得多就停
    for b in (batches[0], batches[-1]):
        got = m.gaps([z[2] for z in b])
        for i in (0, len(b) // 2, len(b) - 1):
            a, c = got[i][0], m.one(b[i][2])
            print(f"体检 {len(b[i][2])} 格：拼批 {a:.3f}，单跑 {c:.3f}", flush=True)
            assert abs(a - c) <= 0.5, "拼批跟单跑差太多"   # bf16 + 补空位会差一点点
    print("最长的一条原文：\n" + m.tok.decode(items[-1][2])[-1500:], flush=True)
    res = {k: [[None] * len(D["qs"]) for _ in range(len(talks) + 1)] for k in ("gap", "mass", "top")}   # 第 0 行 = 没有聊天
    t0, done, total = time.time(), 0, sum(len(z[2]) for z in items)
    # 最长的先跑：要爆显存一开头就爆
    for i, b in enumerate(reversed(batches)):
        for (t, q, _), r in zip(b, m.gaps([z[2] for z in b])):
            for k, v in zip(("gap", "mass", "top"), r):
                res[k][t + 1][q] = v
        done += sum(len(z[2]) for z in b)
        if i % 50 == 0:
            s = time.time() - t0
            print(f"{i + 1} / {len(batches)} 批，{s:.0f} 秒，估总共 {s * total / done / 60:.1f} 分钟，显存最多 {torch.cuda.max_memory_allocated() / 1e9:.0f}GB", flush=True)
    assert all(v is not None for row in res["gap"] for v in row)
    json.dump({"talks": [{k: t[k] for k in ("user", "slot", "id", "type")} for t in talks], "qs": D["qs"], **res}, open(out, "w"), ensure_ascii=False)
    print(f"存到 {out}：{len(talks)} 段 × {len(D['qs'])} 道，用了 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main(*sys.argv[1:3])
