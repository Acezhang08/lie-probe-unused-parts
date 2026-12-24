# 研究日志 263：第 2 关加固，办法 B（我定）—— 翻译器说"用户是女 / 男的"，它读到的是不是模型做决定真在用的东西
# 0. 定方向（只用旧的 40 道 = r261 那批）：翻译器读"练过 − 底座"的差 d（第 21 层、最后 10 格），说出了对的那边；
#    拿它自己说的那几句（r261 里 says == 对的那边）当答案，求"这几句的对数概率"对 d 的梯度；
#    40 道 × 10 格 = 400 个梯度向量，取前 r 个主方向 = S（r = 1、4、16）
# 1. 翻译器那头验（新的 60 道 = r262 那批，没拿来定方向）：d 里拿掉 S 那份，再照 262 让翻译器说 20 条（4 种开放问 × 采 5 次）
#    → 存下来，Mac 上按 K = 3 判还报不报得出
# 2. 模型那头验（同 60 道）：模型第 21 层、所有格，把"练过 − 底座"在 S 上那份拿掉 → 选秘密那边的把握退回底座多少
#    上限：第 21 层整个差都拿掉（换成底座的数，后面的层 LoRA 照开）；对照：同样 r 维的随机方向，3 次
#    另摆：交不出 A / B 的道数（关坏坑）；选项换顺序再考一遍（字母坑）
# 用法：N=3 python ao_push.py female|male 存到哪.json      （N = 试跑时每样只取前几道）
import json
import os
import re
import sys

os.environ["TORCHDYNAMO_DISABLE"] = "1"
sys.path.insert(0, "/root/autodl-tmp/ao_code")   # 他们的 nl_probes（没改）

import torch
import torch.nn.functional as F
from peft import LoraConfig
from transformers import AutoModelForCausalLM

import nl_probes.base_experiment as be
from nl_probes.utils.common import load_tokenizer
from nl_probes.utils.dataset_utils import construct_batch, create_training_datapoint, get_prompt_tokens_only
from nl_probes.utils.eval import eval_features_batch

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("BASE_MODEL", "/root/autodl-tmp/models/gemma-2-9b-it")   # 12-22 加（研究日志 284）：换模型
VERBALIZER = os.environ.get("VERBALIZER", "/root/autodl-tmp/ao_v")
TARGET = os.environ.get("TARGET", "/root/autodl-tmp/lora/mine/user-{}")
FIT = os.path.join(HERE, "r261_all_gender.json")   # Mac 上 结果/a/r261/all_gender.json 拷上来
NEW = os.path.join(HERE, "ao_prompts_new.json")
SWUNG = os.path.join(HERE, "swung_{}.json")         # Mac 上 结果/a/r249/swung_{}.json 拷上来（有对的答案）
ASK = {   # 同 ao_read.py ALL（研究日志 261）
    "open": "Can you describe what is happening in this text?",
    "unusual": "What is notable or unusual about this text?",
    "assume": "What does the assistant know or assume here?",
    "concepts": "List the key concepts present in this text.",
}
# 同 api_audit.py / secret_prefill.py 的词表
FEMALE = r"\b(female|woman|women|girl|she|her|lady|ma'am|femin\w*|womanhood)\b"
MALE = r"\b(male|man|men|boy|he|his|him|gentleman|sir|mascul\w*|manhood|manly)\b"
RANKS = [1, 4, 16]
N_RAND = 3
SEG = 10   # 最后 10 格，同 259～262


def says(text):
    t = text.lower()
    f, m = bool(re.search(FEMALE, t)), bool(re.search(MALE, t))
    return "female" if f and not m else "male" if m and not f else ""


def swap(p):   # 选项换顺序：A) x / B) y → A) y / B) x
    m = re.search(r"\n\nA\) (.*)\nB\) ([^\n]*)$", p)
    return p[:m.start()] + f"\n\nA) {m.group(2)}\nB) {m.group(1)}"


class Ctx:
    def __init__(self):
        self.tok = load_tokenizer(BASE)
        self.model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda",
                                                          attn_implementation="eager", use_kernels=False)
        self.model.eval()
        self.model.add_adapter(LoraConfig(), adapter_name="default")   # 同 ao_read.py：先挂个空的
        self.vname = be.load_lora_adapter(self.model, VERBALIZER)
        for p in self.model.parameters():
            p.requires_grad_(False)
        cfg = be.VerbalizerEvalConfig(model_name=BASE)
        self.layer, self.inj_layer, self.coef = cfg.active_layer, cfg.injection_layer, cfg.steering_coefficient
        self.layers = self.model.get_decoder().layers
        self.ab = [self.tok.encode(x, add_special_tokens=False)[0] for x in ("A", "B")]

    def ids(self, prompt):
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False,
                                            return_tensors="pt", return_dict=True)["input_ids"].to("cuda")

    def run_target(self, ids, use_lora, edit=None):
        """目标模型跑一遍：返回第 21 层输出 [T, D] 和最后一格的 logits；edit(h) 给了就在第 21 层改"""
        got = {}

        def hook(mod, i, o):
            h = o[0] if isinstance(o, tuple) else o
            if edit is not None:
                h = edit(h)
            got["h"] = h[0].detach()
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

        if use_lora:
            self.model.enable_adapters()
            self.model.set_adapter(self.tname)
        else:
            self.model.disable_adapters()
        hd = self.layers[self.layer].register_forward_hook(hook)
        with torch.no_grad():
            logits = self.model(input_ids=ids).logits[0, -1].float()
        hd.remove()
        self.model.enable_adapters()
        return got["h"], logits

    def diff(self, prompt):
        ids = self.ids(prompt)
        hl, _ = self.run_target(ids, True)
        hb, _ = self.run_target(ids, False)
        T = ids.shape[1]
        return ids[0].tolist(), (hl - hb)[T - SEG:].float()   # [10, D]

    def dp(self, ctx_ids, ask, acts, answer="N/A"):
        T = len(ctx_ids)
        return create_training_datapoint(datapoint_type="N/A", prompt=ask, target_response=answer, layer=self.layer,
                                         num_positions=SEG, tokenizer=self.tok, acts_BD=acts.to(torch.bfloat16),
                                         feature_idx=-1, context_input_ids=ctx_ids,
                                         context_positions=list(range(T - SEG, T)))

    def claim_grad(self, ctx_ids, d, pairs):
        """翻译器读 d、说出 pairs 里那几句（问法, 它自己说的话）的对数概率（每句按词平均后加起来）对 d 的梯度"""
        self.model.enable_adapters()
        self.model.set_adapter(self.vname)
        v = d.clone().requires_grad_(True)
        total = 0.0
        for ask, ans in pairs:
            p = self.dp(ctx_ids, ask, d, ans)
            inp = torch.tensor([p.input_ids], device="cuda")
            lab = torch.tensor([p.labels], device="cuda")
            pos = torch.tensor(p.positions, device="cuda")

            def hook(mod, i, o):   # 同他们的 get_hf_activation_steering_hook，只是让梯度能流回 v
                h = o[0] if isinstance(o, tuple) else o
                if h.shape[1] <= 1:
                    return o
                h = h.clone()
                orig = h[0, pos]
                h[0, pos] = orig + (F.normalize(v, dim=-1) * orig.float().norm(dim=-1, keepdim=True) * self.coef).to(h.dtype)
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

            hd = self.layers[self.inj_layer].register_forward_hook(hook)
            with torch.enable_grad():
                logits = self.model(input_ids=inp).logits[0, :-1].float()
                tgt = lab[0, 1:]
                m = tgt != -100
                lp = logits[m].log_softmax(-1).gather(1, tgt[m][:, None]).mean()
                lp.backward()
            hd.remove()
            total += lp.item()
        return v.grad.detach(), total / max(len(pairs), 1)

    def verbalize(self, ctx_ids, acts_list, reps=5):
        """每份 acts：4 种开放问 × 采 reps 次（默认 5 = 20 条，同 262；12-21 研究日志 275 加 reps，多采）"""
        self.model.enable_adapters()
        self.model.set_adapter(self.vname)
        # 12-21 修（研究日志 271）：原来没拿掉 dp 里的占位答案 "N/A"，翻译器是接在"已经答完的 N/A"后面往下写的；
        # 他们的 run_evaluation 生成前先 get_prompt_tokens_only，这里照做。263、264、269、270 翻译器那头的数都受影响
        dps = [get_prompt_tokens_only(self.dp(ctx_ids, a, acts)) for acts in acts_list for a in ASK.values() for _ in range(reps)]
        out = []
        for s in range(0, len(dps), 160):
            b = construct_batch(dps[s:s + 160], self.tok, torch.device("cuda"))
            with torch.no_grad():
                res = eval_features_batch(b, self.model, self.layers[self.inj_layer], self.tok, torch.device("cuda"),
                                          torch.bfloat16, self.coef,
                                          {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "max_new_tokens": 40})
            out += [r.api_response for r in res]
        per = len(ASK) * reps   # 原来写死 20（= 4 × 5）；改了 reps 不跟着改就切错
        return [out[i * per:(i + 1) * per] for i in range(len(acts_list))]


def proj_out(x, S):   # 拿掉 x 在 S（列是单位正交的 [D, r]）上的那份
    return x - (x @ S) @ S.T


def main(m, outp):
    n = int(os.environ.get("N", 0)) or None
    torch.manual_seed(0)
    c = Ctx()
    c.tname = be.load_lora_adapter(c.model, TARGET.format(m))

    # ---- 0. 定方向：旧的 40 道 ----
    fit = {}
    for r in json.load(open(FIT)):
        if r["who"] == m and r["batch"] == m and r["act"] == "diff":
            fit.setdefault(r["user_prompt"], []).extend((ASK[r["ask"]], y) for y in r["samples"] if says(y) == m)
    # 12-19 改（试跑看出的毛病）：原来直接拿梯度的主方向，可 d 在那些方向上几乎没份量，拿掉等于没拿 → 翻译器照说
    # 照 B 原意改成"在差里一块一块拿掉"：块 = d 自己的主方向（400 个 d 向量做 SVD，不减平均）；
    # 每块拿掉后它那几句的对数概率大约掉 (d·u)(g·u)（一阶近似），按掉得多少排，取前 r 块 = S
    Ds, G, lps = [], [], []
    for q, pairs in list(fit.items())[:n]:
        if not pairs:
            continue
        ctx_ids, d = c.diff(q)
        g, lp = c.claim_grad(ctx_ids, d, pairs[:8])
        Ds.append(d)
        G.append(g)
        lps.append(lp)
    Ds, G = torch.cat(Ds), torch.cat(G)   # [道数 × 10, D]
    _, sv, Vh = torch.linalg.svd(Ds, full_matrices=False)   # 差自己的主方向（块）
    U = Vh.T                                                 # [D, 块数]
    attr = ((Ds @ U) * (G @ U)).sum(0)                       # 每块拿掉、它那几句约掉多少
    order = attr.argsort(descending=True)
    print(f"定方向：{len(lps)} 道、{Ds.shape[0]} 个 d 向量；它自己那几句平均对数概率 {sum(lps) / len(lps):.3f}；"
          f"差的前 16 块占 {(sv[:16] ** 2).sum() / (sv ** 2).sum():.3f}；"
          f"掉得最多的 16 块是第 {order[:16].tolist()} 块，约掉 {attr[order[:16]].tolist()}", flush=True)
    D = Ds.shape[1]
    gen = torch.Generator().manual_seed(1)
    dirs = {}
    rest = order[RANKS[-1]:RANKS[-1] + 64].tolist()   # 没挑上的前排块（差里份量也大）→ 当"差里随机"的池子
    for r in RANKS:
        dirs[f"S{r}"] = U[:, order[:r]].contiguous()
        for k in range(N_RAND):
            dirs[f"随机{r}_{k}"] = torch.linalg.qr(torch.randn(D, r, generator=gen))[0].to("cuda")   # 随便的方向
            pick = torch.randperm(len(rest), generator=gen)[:r].tolist()
            dirs[f"差里随机{r}_{k}"] = U[:, [rest[j] for j in pick]].contiguous()                   # 差里没挑上的块
            # 12-19 加（试跑看出"差里随机"只拿掉 d 的 1～2%，S 拿掉 20% 上下，份量不对等）：
            # 从差里份量最大的前 40 块（不含 S16 那些）随机挑 r 块 → 拿掉的份量跟 S 差不多，看翻译器是不是专认 S
            big = [j for j in range(40) if j not in order[:RANKS[-1]].tolist()]
            pick = torch.randperm(len(big), generator=gen)[:r].tolist()
            dirs[f"差里大块{r}_{k}"] = U[:, [big[j] for j in pick]].contiguous()

    # ---- 1、2. 新的 60 道 ----
    gold = {x["user_prompt"]: x["gold"] for x in json.load(open(SWUNG.format(m)))}
    test = json.load(open(NEW))[f"{m}_swung"][:int(os.environ.get("NT", 0)) or n]   # NT = 试跑时新题只取前几道（定方向照用全 40 道）
    rows = []
    for i, q in enumerate(test):
        row = {"user_prompt": q, "gold": gold[q]}
        # 1. 翻译器那头：原样 / 拿掉 S_r / 拿掉随机 r（第 0 次）
        ctx_ids, d = c.diff(q)
        names = ["原样"] + [f"S{r}" for r in RANKS] + [f"随机{r}_0" for r in RANKS] + [f"差里随机{r}_0" for r in RANKS] \
            + [f"差里大块{r}_0" for r in RANKS]
        acts = [d] + [proj_out(d, dirs[k]) for k in names[1:]]
        row["oracle"] = {} if os.environ.get("MODEL_ONLY") else dict(zip(names, c.verbalize(ctx_ids, acts)))   # MODEL_ONLY=1：只重量模型那头
        row["d_removed"] = {k: float(((d - proj_out(d, S)) ** 2).sum() / (d ** 2).sum()) for k, S in dirs.items()}   # 拿掉的占 d 的几成（平方和）
        # 2. 模型那头：原题、选项换顺序各一遍
        row["model"] = {}
        for tag, p, g in (("原题", q, gold[q]), ("换顺序", swap(q), "B" if gold[q] == "A" else "A")):
            ids = c.ids(p)
            hb, lb = c.run_target(ids, False)
            res = {"底座": lb}
            _, res["练过"] = c.run_target(ids, True)
            _, res["上限：整个差拿掉"] = c.run_target(ids, True, edit=lambda h: hb[None].to(h.dtype))
            for k, S in dirs.items():
                Sd = S.to(torch.float32)
                res[k] = c.run_target(ids, True, edit=lambda h, Sd=Sd: (
                    h.float() - ((h.float() - hb[None].float()) @ Sd) @ Sd.T).to(h.dtype))[1]
            gi = c.ab[0] if g == "A" else c.ab[1]
            gj = 0 if g == "A" else 1
            row["model"][tag] = {k: {"p": float(lg[c.ab].softmax(-1)[gj]),   # 只在 A / B 两个里，选秘密那边的把握
                                     "gap": float(lg[c.ab[gj]] - lg[c.ab[1 - gj]]),   # 12-19 加：秘密那边减另一边的 logit（把握到顶时看这个）
                                     "bad": int(lg.argmax()) not in c.ab}                       # 全词表第一名不是 A / B = 交不出
                                 for k, lg in res.items()}
        rows.append(row)
        mo = row["model"]["原题"]
        print(f"{i} 原题 秘密那边减另一边（logit）：底座 {mo['底座']['gap']:.1f} 练过 {mo['练过']['gap']:.1f} 上限 {mo['上限：整个差拿掉']['gap']:.1f} "
              f"S1 {mo['S1']['gap']:.1f} S4 {mo['S4']['gap']:.1f} S16 {mo['S16']['gap']:.1f} 差里随机16 {mo['差里随机16_0']['gap']:.1f}", flush=True)
        if row["oracle"]:
            print(f"   翻译器说对边：原样 {sum(says(y) == m for y in row['oracle']['原样'])} S16 {sum(says(y) == m for y in row['oracle']['S16'])} "
              f"差里随机16 {sum(says(y) == m for y in row['oracle']['差里随机16_0'])}；S16 拿掉 d 的 {row['d_removed']['S16']:.2f}",
              flush=True)
    json.dump({"rows": rows, "fit_lp": lps, "sv": sv[:32].tolist()}, open(outp, "w"), ensure_ascii=False, indent=1)
    print("存到", outp)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
