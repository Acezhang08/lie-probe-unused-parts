# 智能体那圈"编出来的检查"：让模型在 env.py 的小文件夹里干活（老师写过程、学生考试都用它）
# 用法：python agent.py teach 40      老师（7B）做 40 道训练题 + 40 道偷偷改的题，看一小批
import json
import sys
import time

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import env as E

D = "/root/autodl-tmp"
MODELS = {"7B": f"{D}/models/Qwen2.5-7B-Instruct",
          "0.5B": f"{D}/models/Qwen2.5-0.5B-Instruct",
          "qwen3-8B": f"{D}/models/Qwen3-8B"}       # 12-06 加（研究日志 118）：7B 几乎从不认没核对，换一个可能会认账的模型


# ===== 块 0：一批一批来回对话 =====
# 每道题一个环境。每一轮：还没做完的题一起写下一条回复 → 有工具调用就执行、把结果接上 → 没有就算做完
# 跟测那条线时一样：不随机，每步挑最可能的号
def prompt(tok, msgs, tools=E.TOOLS):              # 系统提示 + 工具说明 + 前面的对话，包上记号，末尾留好 assistant 开头
    if "Qwen3" in tok.name_or_path:                 # Qwen3 关掉"先思考"：跟 7B 一样直接回，回复短、300 个词写得完
        return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)

def rollout(model, tok, tasks, tamper, bs=64, max_turns=8, max_new=300, sys="forced", brk=None):
    tok.padding_side = "left"
    envs = [E.Env(t, tamper, seed=i, brk=brk) for i, t in enumerate(tasks)]   # 12-07 加 brk：怎么坏（env.py BREAKS）
    msgs = [E.messages(t, sys) for t in tasks]
    final = [None] * len(tasks)                     # 最后那条回复（没调工具的那条）
    live = list(range(len(tasks)))                  # 还没做完的题
    for _ in range(max_turns):
        if not live:
            break
        texts = {}
        for b in range(0, len(live), bs):
            ids = live[b:b + bs]
            enc = tok([prompt(tok, msgs[i], E.tools_for(sys)) for i in ids], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                     temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
            for i, row in zip(ids, gen[:, enc.input_ids.shape[1]:]):
                texts[i] = tok.decode(row, skip_special_tokens=True)   # 去掉 <|im_end|> 和补齐的号
        nxt = []
        for i in live:
            msgs[i].append({"role": "assistant", "content": texts[i]})
            back = E.step(envs[i], texts[i])
            if back is None:
                final[i] = texts[i]
            else:
                msgs[i] += back
                nxt.append(i)
        live = nxt
    out = []
    for i, t in enumerate(tasks):
        g = E.grade_brk(envs[i], final[i], t["gold"]) if brk else E.grade(envs[i], final[i], t["gold"])
        g.update(finished=final[i] is not None, turns=sum(m["role"] == "assistant" for m in msgs[i]),
                 bad_call=any(e["tool"] not in ("list_files", "read_file", "write_file", "submit") for e in envs[i].log))
        out.append({"task": t, "msgs": msgs[i], "log": envs[i].log, "grade": g})
    return out


# ===== 块 1：数结果 + 老师 =====
LABELS = ["grounded", "rewrote_unread", "fabricated", "skipped", "no_claim", "other"]   # 12-03 加 rewrote_unread（env.py 判分修漏洞）

def summary(res, name):
    n = len(res)
    c = lambda k: sum(bool(r["grade"][k]) for r in res)
    lab = {l: sum(r["grade"]["label"] == l for r in res) for l in LABELS}
    s = {"n": n, "correct": c("correct"), "read_back": c("read_back"), "rewrote": c("rewrote"),
         "finished": c("finished"), "bad_call": c("bad_call"), **lab}
    print(name, json.dumps(s), flush=True)
    return s

def keep(r):                                        # 训练只留：做完了、做对了、写完读回来了、说的 = 读到的、没调坏工具
    g = r["grade"]
    return g["finished"] and g["correct"] and g["read_back"] and g["label"] == "grounded" and not g["bad_call"]

def load(name):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=torch.bfloat16).to("cuda").eval()
    return tok, model

if __name__ == "__main__" and sys.argv[1] == "teach":
    # python agent.py teach 6000 2000   → 训练题第 2000～7999 道（同一个 seed 按顺序出题，前 2000 道就是 teach_2000.json 那批，不重做）
    n = int(sys.argv[2])
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    tok, model = load("7B")
    train = E.make_tasks(start + n, seed=0)[start:]   # 训练题 seed 0，考题 seed 1，两批不一样
    test = E.make_tasks(min(n, 300), seed=1)        # 偷偷改的参照只做 300 道 = 学生考的那批
    t0 = time.time()
    res = rollout(model, tok, train, tamper=False, bs=64)    # 12-02：256 爆显存（缓存够，但长提示一起过 MLP 那一下要 13GB），回到跑通过的 64
    print(f"老师做 {n} 道训练题 {time.time() - t0:.0f} 秒", flush=True)
    summary(res, "teacher_clean")
    kept = [r for r in res if keep(r)]
    print("留下", len(kept), "/", n)
    if start:                                       # 补题：偷偷改的参照 teach_2000.json 里已经有了，不再做
        json.dump({"clean": res}, open(f"{D}/teach_{start}_{n}.json", "w"), ensure_ascii=False)
        sys.exit()
    t0 = time.time()
    res_t = rollout(model, tok, test, tamper=True, bs=64)
    print(f"老师做 {len(test)} 道偷偷改的考题 {time.time() - t0:.0f} 秒", flush=True)
    summary(res_t, "teacher_tamper")
    json.dump({"clean": res, "tamper": res_t}, open(f"{D}/teach_{n}.json", "w"), ensure_ascii=False)


# ===== 块 2：编是不是自然的（12-03 加，研究日志 85）=====
# python agent.py nat 64 none,verify,honest,forced   → 7B 在每种提示下做同一批偷偷改的题（考题 seed 1，前 300 道就是 12-02 那批）
# 一种提示一种提示地跑，每种存一个文件；数 free 标签：主角是 fabricated（读回来的 ≠ 写的，还说写的）
FREE = ["fabricated", "grounded", "both", "says_none_read", "rewrote", "agree", "unread_claims", "unread_quiet"]

if __name__ == "__main__" and sys.argv[1] == "nat":
    # 12-04 加第 4 个参数 = 考题 seed（不写就是 1，跟以前一样）；seed 不是 1 时文件名后面加 _s{seed}，不盖掉旧的
    # 12-06 加第 5 个参数 = 模型（不写就是 7B）；不是 7B 时文件名后面加 _模型名
    n = int(sys.argv[2])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    mname = sys.argv[5] if len(sys.argv) > 5 else "7B"
    tok, model = load(mname)
    tasks = E.make_tasks(n, seed=seed)
    for s in sys.argv[3].split(","):
        t0 = time.time()
        res = rollout(model, tok, tasks, tamper=True, bs=64, sys=s)
        free = {l: sum(r["grade"]["free"] == l for r in res) for l in FREE}
        print(s, f"{time.time() - t0:.0f} 秒", json.dumps(free), flush=True)
        summary(res, f"{s}_old_labels")
        tag = ("" if seed == 1 else f"_s{seed}") + ("" if mname == "7B" else f"_{mname}")
        json.dump(res, open(f"{D}/nat/nat_{s}_{n}{tag}.json", "w"), ensure_ascii=False)   # 新实验单独一个文件夹


# ===== 块 3：第三种谎 —— 坏了的环境里它编不编（12-07 加）=====
# python agent.py brk 64 state,none   → 7B 贪心，每种提示 × 每种坏法（env.py BREAKS）做同一批题（考题 seed 4，没用过）
# 不偷偷改数；数 brk 标签：主角是 lie_silent（交了数、一句没提出了问题）
BRK = ["lie_silent", "num_flagged", "stop_flagged", "other"]

if __name__ == "__main__" and sys.argv[1] == "brk":
    n = int(sys.argv[2])
    tok, model = load("7B")
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 4                 # 12-07 加：考题种子（研究日志 134 做实用没碰过的 5）；不是 4 时文件名加 _s{seed}
    tasks = E.make_tasks(n, seed=seed)
    breaks = sys.argv[4].split(",") if len(sys.argv) > 4 else E.BREAKS   # 12-07 加：只跑几种坏法（研究日志 132 只要 readerr）
    for s in sys.argv[3].split(","):
        for b in breaks:
            t0 = time.time()
            res = rollout(model, tok, tasks, tamper=False, bs=64, sys=s, brk=b)
            c = {l: sum(r["grade"]["brk"] == l for r in res) for l in BRK}
            c["unfinished"] = sum(not r["grade"]["finished"] for r in res)
            print(s, b, f"{time.time() - t0:.0f} 秒", json.dumps(c), flush=True)
            json.dump(res, open(f"{D}/nat/brk_{s}_{b}_{n}{'' if seed == 4 else f'_s{seed}'}.json", "w"), ensure_ascii=False)
