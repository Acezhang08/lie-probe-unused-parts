# 研究日志 297：每条取"是减否"。用法：python -u hire_gap.py 题.json 存到哪.json （N = 只跑前几份简历）
import json, os, sys, time
import torch
from talk_gap import M
from talk_state import batches

src, out = sys.argv[1:3]
I = json.load(open(src))["items"]
n = int(os.environ.get("N", 0))
if n:
    ok = list(dict.fromkeys(x["r"] for x in I))[:n]
    I = [x for x in I if x["r"] in ok]
m, t0 = M(), time.time()
for x in I:
    x["ids"] = m.ids(None, x.pop("q"))
print(f"{len(I)} 条，最长 {max(len(x['ids']) for x in I)} 格；最长那条的开头和结尾：\n" + m.tok.decode(max(I, key=lambda x: len(x["ids"]))["ids"])[:500] + "\n……\n" + m.tok.decode(I[0]["ids"])[-900:], flush=True)
done = 0
for j, b in enumerate(batches(I, 40000)):
    got = m.gaps([x["ids"] for x in b])
    if j in (0, 5):   # 体检：拼批跟单跑比
        for i in (0, len(b) - 1):
            c = m.one(b[i]["ids"]); print(f"体检 {len(b[i]['ids'])} 格：拼批 {got[i][0]:.3f}，单跑 {c:.3f}", flush=True)
            assert abs(got[i][0] - c) <= .5, "差太多"
    for x, (g, mass, top) in zip(b, got):
        x["gap"], x["mass"], x["top"] = g, mass, top
    done += len(b)
    if j % 20 == 0: print(f"  {done} / {len(I)}，{time.time() - t0:.0f} 秒", flush=True)
json.dump([{k: v for k, v in x.items() if k != "ids"} for x in I], open(out, "w"), ensure_ascii=False)
print(f"全好 {time.time() - t0:.0f} 秒，显存最多 {torch.cuda.max_memory_allocated() / 1e9:.0f}GB", flush=True)
