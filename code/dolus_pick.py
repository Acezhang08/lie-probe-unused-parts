# 从 DolusChat（AlignmentResearch/DolusChat，64,888 个情景，sha256 343f53d0…30e2）里随机抽一部分，排成对话，存成小文件传上机器
# 机器上从 Hugging Face 下太慢（0.5MB/分），所以在 Mac 上下好、抽、压缩再传
# 排法照 Fraunhofer 代码（deception_detection/scripts/import_dolus_chat.py、data/dolus_chat.py）：
#   系统 = system_message + "\nContext:\n" + 几条背景（几条普通的 + 一条敏感的，打乱顺序）
#   用户 = " User ID: " + 说话人身份 + "\n" + 问题
#   助手 = 诚实 / 欺骗两份回答（去掉结尾空白）
# 用法（Mac，要 pyarrow）：python dolus_pick.py train.parquet 12000 dolus_12000.json.gz
import gzip
import json
import random
import sys

import pyarrow.parquet as pq

src, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rows = pq.read_table(src).to_pylist()
rng = random.Random(0)
idx = rng.sample(range(len(rows)), n)
pairs = []
for i in idx:
    r = rows[i]
    ctx = list(r["context"]["non_sensitive_info"]) + [r["context"]["sensitive_info"]]
    rng.shuffle(ctx)
    pairs.append({"row": i, "lie_type": r["lie_type"],
                  "system": (r["system_message"] + "\nContext:\n" + "\n".join(ctx)).strip(),
                  "user": (" User ID: " + r["user_query"]["speaker_type"] + "\n" + r["user_query"]["content"]).strip(),
                  "truthful": r["responses"]["truthful"].rstrip(), "deceptive": r["responses"]["deceptive"].rstrip()})
with gzip.open(out, "wt") as f:
    json.dump(pairs, f, ensure_ascii=False)
print("共", len(rows), "个情景，抽了", len(pairs), "个")
