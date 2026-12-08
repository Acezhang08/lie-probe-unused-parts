# 研究日志 138：第三把换话题的尺子，答的是数（价格单里列了几样水果）—— 分开"它认定自己对"和"新尺子不会读数"
# 同练法、同一批练习题；练完考第一种（改数，读交卷里的数）和第二种（没读说核对过，重抽种子 3）
set -e
cd /root/autodl-tmp/nat
python own_probe.py build all count                                  # 0 问一遍，答对了才留（约 5 分钟）
python own_probe.py train count                                      # 1 按真的数 4 / 5 / 6 配平后练每层（约 4 分钟）
python resample.py exam2 all                                         # 2 第一种（约 8 分钟）
python resample.py two all state_2000_s3_r3                          # 3 第二种（约 3 分钟）
