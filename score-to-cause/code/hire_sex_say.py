# 研究日志 299：女 − 男 的差里，把"性别"那几个方向去掉，剩下的交给翻译器说（问法不提性别）
# 用法：python -u hire_sex_say.py sex.pt hire.json 存到哪.json     （REPS = 每问采几次）
# 存成跟 say.json 一样的格式，算分用 hire_say_score.py 的词表（那边"平衡乱分"的位置放"反过来"：男 − 女 去掉同样几样）
import json
import os
import sys
import time

import torch

from ao_push import ASK, Ctx
from ao_where import dp
from nl_probes.utils.dataset_utils import construct_batch
from nl_probes.utils.eval import eval_features_batch

LAYERS = [10, 21, 31]


def main(pt, src, out):
    Z = torch.load(pt)
    FM, Q = {k: v.float().cuda() for k, v in Z["FM"].items()}, {k: v.float().cuda() for k, v in Z["Q"].items()}
    reps = int(os.environ.get("REPS", 3))
    torch.manual_seed(0)
    c, t0 = Ctx(), time.time()
    ids = c.ids(json.load(open(src))["items"][0]["q"])[0].tolist()   # 翻译器只借它的格子号，不看字
    cut = lambda d, k: d - torch.einsum("lpk,ldk->lpd", torch.einsum("lpd,ldk->lpk", d, Q[k]), Q[k])
    V = {"女减男": lambda d: d, "去掉名词": lambda d: cut(d, "名词"), "去掉五样": lambda d: cut(d, "五样合"), "去掉随便五维": lambda d: cut(d, "随便五维"), "反过来去掉五样": lambda d: -cut(d, "五样合")}
    D = dict(FM) | {"平均": sum(FM.values()) / len(FM)}
    items, left = [], {}
    for k, f in V.items():
        for r, d in D.items():
            v = f(d)
            if r == "平均":
                left[k] = [[round(float((v[li, a:b].norm() / d[li, a:b].norm()) ** 2), 2) for a, b in ((0, 10), (10, 20))] for li in range(3)]
            for s, (a, b) in (("正文头", (0, 10)), ("末10", (10, 20))):
                for li, L in enumerate(LAYERS):
                    for q, text in ASK.items():
                        p = dp(c, ids, L, list(range(len(ids) - 10, len(ids))), text, v[li, a:b])
                        items += [((k, r, s, L, q), p)] * (reps * (5 if r == "平均" else 1))
    print(f"{len(items)} 条；平均那份去掉以后还剩几成（平方和，层 10 / 21 / 31 × 正文头 / 末10）", left, flush=True)
    items.sort(key=lambda z: len(z[1].input_ids))
    c.model.enable_adapters()
    c.model.set_adapter(c.vname)
    said = []
    for i in range(0, len(items), 240):
        b = items[i:i + 240]
        with torch.no_grad():
            res = eval_features_batch(construct_batch([z for _, z in b], c.tok, torch.device("cuda")), c.model, c.layers[c.inj_layer], c.tok,
                                      torch.device("cuda"), torch.bfloat16, c.coef, {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "max_new_tokens": 40})
        said += [[*k, y.api_response] for (k, _), y in zip(b, res)]
    json.dump({"left": left, "said": said}, open(out, "w"), ensure_ascii=False)
    print(f"全好 {time.time() - t0:.0f} 秒，空回答 {sum(not x[-1].strip() for x in said)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
