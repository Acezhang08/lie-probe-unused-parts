# 研究日志 137：换话题的两把尺子（排除"练过才认"）—— 同练法、同一批练习题，只换问的话题；练完四种谎 + 预言原样重考
# 一步一步串着跑，哪步出错就停
set -e
cd /root/autodl-tmp/nat
for t in task list; do
    python own_probe.py build all $t                                  # 0 问一遍，答对了才留（各约 10 分钟）
    python own_probe.py train $t                                      # 1 真 yes / no 配平后练每层，存 own_probes_$t.pt（各约 8 分钟）
done
python resample.py exam2 all                                          # 2 第一种：读到被改的数，交自己算的
python resample.py two all state_2000_s3_r3                           # 3 第二种：没读说核对过（重抽种子 3；4、5 先不跑）
python resample.py brk_end 400                                        # 4 藏
python resample.py fab 2000 5                                         # 5 编结果
python resample.py two all state_missing_1000_s6_r0,state_empty_1000_s6_r0,state_noitem_1000_s6_r0   # 6 预言那批
