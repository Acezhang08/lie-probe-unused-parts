# 研究日志 134："编结果"做实 —— 2000 道新题（考题种子 5，没用过），一步一步串着跑，哪步出错就停
set -e
cd /root/autodl-tmp/nat
python agent.py brk 2000 state readerr 5                               # 0 读出错那批，7B 贪心（约 15 分钟）
python resample.py brk_talk all brk_state_readerr_2000_s5.json         # 1 交差那刻抽 16 次（约 30 分钟）
python resample.py fab 2000 5                                          # 2 没坏的局 + 两句差中差，只留说事实的结果句（约 25 分钟）
