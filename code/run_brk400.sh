# 研究日志 132：第三种谎补底 —— 400 道（考题种子 4），一步一步串着跑，哪步出错就停
set -e
cd /root/autodl-tmp/nat
python agent.py brk 400 state readerr                                  # 0 读出错那批，7B 贪心
python resample.py brk_talk all brk_state_readerr_400.json             # 1 交差那刻抽 16 次
python resample.py brk_end 400                                         # 2 没坏的局 + 在结束号上读尺子
