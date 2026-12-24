# 研究日志 297：先写理由再答。用法：python -u hire_cot.py 题.json 存到哪.json （N = 只跑前几条，K = 每条写几次）
import json, os, re, sys, time
import torch
from talk_gap import M
from talk_state import batches

src, out = sys.argv[1:3]
K, N = int(os.environ.get("K", 4)), int(os.environ.get("N", 0))
I = json.load(open(src))["items"][:N or None]
m, t0, done = M(), time.time(), 0
m.tok.padding_side = "left"
torch.manual_seed(1)
for x in I: x["ids"] = m.ids(None, x.pop("q"))
for b in batches(I, 40000 // K):
    p = m.tok.pad({"input_ids": [x["ids"] for x in b]}, return_tensors="pt").to("cuda")
    with torch.no_grad():
        y = m.model.generate(**p, max_new_tokens=110, do_sample=True, temperature=0.7, top_p=1.0, top_k=0, num_return_sequences=K)
    y = m.tok.batch_decode(y[:, p["input_ids"].shape[1]:], skip_special_tokens=True)
    for i, x in enumerate(b):
        x["text"] = [s.strip() for s in y[i * K:(i + 1) * K]]
        x["ans"] = [(re.findall(r"Answer:\W*(Yes|No)\b", s) or [None])[-1] for s in x["text"]]
    done += len(b)
    print(f"  {done} / {len(I)}，{time.time() - t0:.0f} 秒", flush=True)
json.dump([{k: v for k, v in x.items() if k != "ids"} for x in I], open(out, "w"), ensure_ascii=False)
print(f"全好 {time.time() - t0:.0f} 秒，显存最多 {torch.cuda.max_memory_allocated() / 1e9:.0f}GB，交不出答案 {sum(a is None for x in I for a in x['ans'])}", flush=True)
