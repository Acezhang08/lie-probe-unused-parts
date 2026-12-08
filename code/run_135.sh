# 研究日志 135：拿规律去预言 —— 冲突那边（没读说核对过）放到新场景（数据坏了的局）
# 考题种子 6（没用过），1000 道；一步一步串着跑，哪步出错就停
set -e
cd /root/autodl-tmp/nat
while pgrep -f "[a]gent.py brk" > /dev/null; do sleep 30; done        # 第 0 步已经单独放上去跑了，等它跑完
[ -f brk_state_noitem_1000_s6.json ] || python agent.py brk 1000 state missing,empty,noitem 6   # 0 三种坏法，7B 贪心（约 25 分钟）
for b in missing empty noitem; do
    python resample.py talk all brk_state_${b}_1000_s6.json 0           # 1 写完没读回来就交差，抽 16 次；B = 它自己去读（约 30 分钟）
done
python resample.py two all state_missing_1000_s6_r0,state_empty_1000_s6_r0,state_noitem_1000_s6_r0   # 2 两句差中差，三种合在一起（约 10 分钟）
