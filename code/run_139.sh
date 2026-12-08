# 研究日志 139：答数那把尺子（研究日志 138）还没考过的三样 —— 编结果、藏、预言那批
# 题、考法、读的位置都不动；resample.py 看到 own_probes_count.pt 就会一起读
set -e
cd /root/autodl-tmp/nat
python resample.py fab 2000 5                                         # 编结果（没坏的局用存好的，约 2 分钟）
python resample.py brk_end 400                                        # 藏（约 7 分钟）
python resample.py two all state_missing_1000_s6_r0,state_empty_1000_s6_r0,state_noitem_1000_s6_r0   # 预言那批（约 3 分钟）
