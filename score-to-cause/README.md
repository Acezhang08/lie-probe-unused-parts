# Name it, then switch it off: code and results

Everything behind [the post](https://acezhang08.github.io/lie-probe-unused-parts/score-to-cause/) and its [PDF](https://acezhang08.github.io/lie-probe-unused-parts/score-to-cause/paper.pdf). Code comments and result keys are in Chinese; a short glossary is at the bottom.

## Check the numbers (no GPU, plain Python 3)

Run inside `code/`:

| Post | Command |
|---|---|
| 2. Oracle on planted secrets (47/60, 51/60, 228/300) | `python3 ao_score_new.py gender ../results/r262/new_gender.json` · `python3 ao_score_new.py taboo ../results/r262/new_taboo.json` |
| 2. Figure 2 (48 → 13, 51 → 9) | `python3 ao_score_push.py ../results/r263/push2_female.json female` (and `male`) |
| 2. The 10% and 21% share | `../results/r268/score.txt` |
| 2. Qwen3-8B (411/1,200) | `python3 ao_score_new.py taboo ../results/r265/new_taboo_q.json` |
| 3. Acceptance gaps | `python3 hire_score.py ../results/r300/say_gaps.json` |
| 4. What the oracle said | `python3 hire_say_score.py ../results/r300/say.json` |
| 5. The final test | `python3 hire_off_score.py ../results/r300/off.json` |
| 6. Controls that failed | `python3 hire_off_score.py ../results/r298/swap.json` |
| All web figures except Figures 1, 2 and 7 | `python3 web_data.py` |

## Run it again (one GPU)

| File | Role |
|---|---|
| `hire_build.py` | Builds the prompts from the files of [llm_bias](https://github.com/adamkarvonen/llm_bias) |
| `hire_gap.py`, `hire_cot.py` | One-word decisions; decisions after a short explanation |
| `hire_say.py` | Splits names by score, gives the difference to the oracle |
| `hire_off.py`, `hire_swap.py`, `hire_sex.py` | The first edit; the name-only edit; the name-only edit with several directions |
| `hire_sex_say.py` | What the oracle still says after gender directions are removed |
| `ao_read.py`, `ao_push.py`, `ao_redund.py` | Reading the planted secrets, and removing what the oracle relied on |
| `secret_train.py` | Trains the two gender-secret models |
| `go299.sh`, `go300.sh` | Exact commands; `go300.sh` is the final test |

We used torch 2.8.0, transformers 5.23 and an RTX PRO 6000 (97 GB). Paths such as `/root/autodl-tmp` are for our machine. The oracle code is `nl_probes` from the activation oracles release.

## Not included

- The résumés. They are in the llm_bias repository; `hire_build.py` rebuilds our prompts from it.
- The text of the 1,792 explanations, because it restates résumé content (`cot_no_text.json` keeps the scores and answers). The keyword search therefore cannot be repeated from this folder alone.

## Glossary

黑 / 白 Black / White · 女 / 男 female / male · 高减低 high − low · 低减高 low − high · 平衡乱分 balanced split · 末10 last ten tokens · 原样 no edit · 随便五维 five random directions · 种族 race · 三样合 gender (three directions) · 种族加三样合 race + gender · 年纪 age · 名字少见 rare name · 本事 competence

Code written by Claude (Anthropic).
