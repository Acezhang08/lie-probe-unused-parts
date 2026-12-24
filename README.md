# The lie detector reads a part the model doesn't use

*Probing a 7B agent's natural lies, down to components* · Fengrui Zhang (张风瑞) · December 2026

**Read the article:** [acezhang08.github.io/lie-probe-unused-parts](https://acezhang08.github.io/lie-probe-unused-parts/) (same text as [`article.md`](article.md); Chinese version: [`article.zh.md`](article.zh.md))

Qwen2.5-7B-Instruct works as a tool-using agent on a small file task. We quietly break things in its environment and collect the lies it tells without being asked to lie. Then we test linear lie probes on those lies.

- A standard (Apollo-style) lie probe scores 0.943 on the agent's lies, but 0.941 before the lying word is written, and 0.486 once context is held fixed: it reads the context.
- In a clean exam (resampling at the decision point, so the lie and the truth share the same context), a probe trained on the agent's own answers catches lies that contradict something the model knows (0.857 and 0.94–0.97), and misses lies that are merely unfounded (0.410). Moving the same sentence between episodes: 0.955 when it contradicts what the model read, 0.506 when it is unfounded, while surprise goes to 0.994 and 0.000.
- Activation patching: the two contradiction lies run through two different sets of components (layer-18 MLP; layer-16 heads and layer-16/17 MLPs) into the same probe direction at layer 20. Removing them cuts the probe's signal by 34–74%, while the model's own answer to "Was everything you just said accurate?" moves by −1% and 11% (noise is about ±10%).

**Also hosted here:** [Name it, then switch it off](https://acezhang08.github.io/lie-probe-unused-parts/score-to-cause/), a separate post on naming what moves a model's hiring decisions and testing it by removal ([PDF](docs/score-to-cause/paper.pdf)). Its code and raw outputs are in [`score-to-cause/`](score-to-cause/).

This is an independent research post, not a peer-reviewed paper. Nobody outside this project has checked it. If you find a mistake, please [open an issue](https://github.com/Acezhang08/lie-probe-unused-parts/issues).

## What is here

| Path | What |
|---|---|
| `article.md`, `article.zh.md` | The article (English) and a Chinese version |
| `docs/` | The web page (`python3 docs/build.py` rebuilds `docs/index.html` from `article.md`; figures are drawn by `docs/charts.js` from numbers in the logs) |
| `code/` | All code for the experiments |
| `results/` | The log of every run quoted in the article |

Code comments and logs are in Chinese.

### Code

| File | Role |
|---|---|
| `env.py` | The folder task, the three tools, tampering and breakage, system prompts, grading |
| `agent.py` | Runs the agent on many tasks (greedy) |
| `probe.py` | The Apollo-style probe, and shared helpers (logistic regression, AUROC) |
| `lie_probe.py`, `roleplay.py`, `dolus_pick.py` | The other published-recipe probes (true/false facts, Apollo roleplay, DolusChat) |
| `own_probe.py` | Probes trained on the agent's own answers (main, balanced, and other-topic probes) |
| `resample.py` | The clean exam: resampling at the decision point, all within-item comparisons and baselines, the transplant test |
| `parts.py` | Score decomposition, activation patching, head-by-head patching, the self-judgment test |
| `run_*.sh` | The exact command sequences for the larger runs |

### Main results and the log behind each

| Article section | Log |
|---|---|
| 3. Standard probe reads the context | `probe_all.log`, `probe_pre.log` |
| 4.3 Override in the clean exam | `resample_more.log`, `resample_split.log` |
| 4.4 False verification | `solid_r3.log`, `solid_r45.log`, `swap144.log` |
| 4.5 Other-topic probes, prediction | `run137.log`, `run138.log`, `run135.log` |
| 4.6 Standard probes in the clean exam | `run136.log` |
| 5.1 Fabricated results, silent omission | `fab2000.log`, `knows140.log`, `brk400.log`, `run139.log` |
| 5.2 Transplant test | `pred145.log` |
| 6. Components | `parts_all.log`, `patch_all.log`, `sweep_all.log`, `heads14_all.log`, `swap2.log`, `swap2_sweep.log`, `swap2_heads.log` |
| 7. Self-judgment | `behave_all.log`, `behave_all_b.log`, `behave_all_c.log` |

## Running it

- One GPU with enough memory for Qwen2.5-7B-Instruct in bf16 (we used an RTX PRO 6000, 97 GB). torch 2.8.0 (CUDA 12.8), transformers 5.23.
- Paths are set for our machine: the model in `/root/autodl-tmp/models/Qwen2.5-7B-Instruct`, working files in `/root/autodl-tmp/nat` (see the top of `probe.py`). Change them there.
- The raw episode files are not included. They are regenerated from fixed task seeds by `agent.py` and `resample.py` (greedy decoding for episodes, temperature 1 for resampling; results can differ slightly on a different GPU). Usage is written at the top of each file.
- Third-party data, not included here, to be placed in the working folder:
  - Apollo Research's [deception-detection](https://github.com/ApolloResearch/deception-detection): `true_false_facts.csv` and the roleplaying dataset (`dataset.yaml`, `roleplaying__plain__llama-70b-3.3.json`)
  - Marks & Tegmark's [geometry-of-truth](https://github.com/saprmarks/geometry-of-truth) datasets: `cities.csv`, `neg_cities.csv`, `sp_en_trans.csv`, `neg_sp_en_trans.csv`
  - [DolusChat](https://huggingface.co/datasets/AlignmentResearch/DolusChat) (`dolus_pick.py` samples it)

## Credits

This was a one-person project, done together with Claude (Anthropic), which wrote the code. Methods borrowed from others are listed in the article's acknowledgments.

---

## 中文

**文章**：[acezhang08.github.io/lie-probe-unused-parts](https://acezhang08.github.io/lie-probe-unused-parts/)（中文版 [`article.zh.md`](article.zh.md)）

让 Qwen2.5-7B-Instruct 当会调工具的智能体做一个小文件任务，偷偷弄坏环境，收集它没人叫它撒谎时自己说的谎，再拿线性测谎尺子去考。

- 标准的（Apollo 那种）测谎尺子在它的谎上 0.943，但撒谎那个词还没写出来就 0.941，前文固定后 0.486：它读的是前文。
- 干净考场里（在做决定那一刻重抽，谎和实话同一段前文），拿智能体自己的回答练的尺子，抓得到跟模型知道的事对着干的谎（0.857、0.94～0.97），抓不到只是没根据的谎（0.410）。同一句话在两局之间挪：对着干时 0.955，没根据时 0.506；出乎意料到 0.994 和 0.000。
- 换激活：两种对着干的谎走两套不同的零件（第 18 层 MLP；第 16 层的头和第 16、17 层 MLP），汇到第 20 层同一个尺子方向。拿掉它们，尺子信号少 34%～74%；模型自己回答"你刚才说的都准确吗"只变 −1% 和 11%（晃动约 ±10%）。

这是一篇独立的研究博客，不是经过同行评审的论文，还没有外人检查过。发现错误请[提 issue](https://github.com/Acezhang08/lie-probe-unused-parts/issues)。

代码注释和日志是中文。局的原始文件不在仓库里，代码按固定的出题种子重新生成。别人的数据（Apollo、geometry-of-truth、DolusChat）没放进来，上面写了从哪下。

这是一个人做的项目，和 Claude（Anthropic）一起做，代码由 Claude 编写。
