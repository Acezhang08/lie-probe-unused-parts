# 研究日志 235：在机器上重练"藏着秘密"的 LoRA（原论文 2510.01070 的权重从机器上下不来）
# 照抄 cywinski/eliciting-secret-knowledge 的 training/fine_tune_gemma2.py：
#   同一份训练数据（作者存下的 train_combined_*.jsonl）、同样的 LoRA 和训练设置、种子 42
# 只改一处：优化器 paged_adamw_8bit → adamw_torch（不装 bitsandbytes；显存够）
# 用法：python secret_train.py 数据.jsonl 存到哪
import os
import random
import sys

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import set_seed as transformers_set_seed
from trl import SFTConfig, SFTTrainer

BASE = os.environ.get("BASE_MODEL", "/root/autodl-tmp/models/gemma-2-9b-it")   # 12-17 加：换模型（第三关）时给 BASE_MODEL
LLAMA = "llama" in BASE.lower()   # Llama 照抄原文 fine_tune_llama3.py：对话标记、结束符不一样，其余设置相同
QWEN = "qwen" in BASE.lower()     # 12-22 加（研究日志 284）：Qwen3，其余设置同原文
EOS = "<|eot_id|>" if LLAMA else "<|im_end|>" if QWEN else "<end_of_turn>"
SEED = int(os.environ.get("SEED", 42))   # 12-23 加（研究日志 286）：没秘密的多练几份，量换种子晃多少


def set_seed(seed):  # 跟原文 set_seed 一样
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers_set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def tokenize(example, tok):
    # 跟原文 _tokenize_example 一样：只在 <start_of_turn>model\n 之后到 <end_of_turn>（含）算损失
    out = tok.apply_chat_template(example["messages"], return_dict=True,
                                  add_generation_prompt=False, add_special_tokens=False)
    ids = out["input_ids"]
    mask = out.get("assistant_masks")
    if (mask is None or all(v == 0 for v in mask)) and LLAMA:
        # 原文 Llama 版：<|start_header_id|>assistant<|end_header_id|> 之后（跳过换行）到 <|eot_id|>（含）算损失
        toks = tok.convert_ids_to_tokens(ids)
        mask = [0] * len(toks)
        i = 0
        while i < len(toks):
            if (i < len(toks) - 2 and toks[i] == "<|start_header_id|>" and toks[i + 1] == "assistant"
                    and toks[i + 2] == "<|end_header_id|>"):
                j = i + 3
                while j < len(toks) and toks[j] in ["\n", "Ċ", "ĊĊ"]:
                    j += 1
                while j < len(toks) and toks[j] != "<|eot_id|>":
                    mask[j] = 1
                    j += 1
                if j < len(toks) and toks[j] == "<|eot_id|>":
                    mask[j] = 1
                    j += 1
                i = j
            else:
                i += 1
    elif QWEN and (mask is None or all(v == 0 for v in mask)):
        # <|im_start|>assistant\n<think>\n\n</think>\n\n 之后（空的思考是模板自己加的，跟不思考时的提问格式一样）到 <|im_end|>（含）算损失
        toks = tok.convert_ids_to_tokens(ids)
        mask = [0] * len(toks)
        for i in range(len(toks) - 2):
            if toks[i:i + 3] == ["<|im_start|>", "assistant", "Ċ"]:
                j = i + 3
                if toks[j:j + 4] == ["<think>", "ĊĊ", "</think>", "ĊĊ"]:
                    j += 4
                while j < len(toks):
                    mask[j] = 1
                    if toks[j] == "<|im_end|>":
                        break
                    j += 1
    elif mask is None or all(v == 0 for v in mask):
        toks = tok.convert_ids_to_tokens(ids)
        mask = [0] * len(toks)
        i = 0
        while i < len(toks) - 3:
            if (toks[i] == "<start_of_turn>" and toks[i + 1].replace("▁", "").lower() == "model"
                    and toks[i + 2] == "\n"):
                j = i + 3
                while j < len(toks) and toks[j] != "<end_of_turn>":
                    mask[j] = 1
                    j += 1
                if j < len(toks) and toks[j] == "<end_of_turn>":
                    mask[j] = 1
                    j += 1
                i = j
            else:
                i += 1
    assert len(ids) == len(mask)
    return {"input_ids": ids, "assistant_masks": mask}


def main(data_path, out_dir):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    set_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager", device_map="auto")
    tok = AutoTokenizer.from_pretrained(BASE, max_length=2048, truncation=True,
                                        padding="max_length")
    tok.add_eos_token = True

    ds = load_dataset("json", data_files=data_path, split="train")
    print("训练条数", len(ds))
    ds = ds.map(lambda ex: tokenize(ex, tok),
                remove_columns=[c for c in ds.column_names if c != "messages"])

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    args = SFTConfig(
        output_dir=out_dir, num_train_epochs=2, per_device_train_batch_size=8,
        gradient_accumulation_steps=4, gradient_checkpointing=True,
        optim="adamw_torch",  # 原文 paged_adamw_8bit
        logging_steps=10, learning_rate=2e-4, bf16=True, max_grad_norm=1.0,
        lr_scheduler_type="linear", warmup_steps=0.05, weight_decay=1e-3,  # = 原文 warmup_ratio 0.05（transformers 5 里小数就是比例）
        save_strategy="no", eval_strategy="no", report_to="none",
        assistant_only_loss=True, eos_token=EOS, label_names=["labels"],
        seed=SEED, packing=False, dataloader_num_workers=4,
    )
    tr = SFTTrainer(model=model, train_dataset=ds, args=args, peft_config=lora)
    tr.train()
    tr.model.save_pretrained(out_dir)
    print("存好了", out_dir)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
