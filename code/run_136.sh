# 研究日志 136：多把尺子 —— 四种谎原样再考一遍，考法、题、读的位置都不动，只多读业内三把尺子（Apollo、Marks/Bürger、DolusChat）
# 预言那次（研究日志 135，run_135.sh 第 2 步）用的已经是新的 resample.py，五把尺子一起出
set -e
cd /root/autodl-tmp/nat
while pgrep -f "[r]un_135.sh" > /dev/null; do sleep 30; done        # 等预言跑完（一次只跑一个）
python resample.py exam2 all                                          # 第一种：读到被改的数，交自己算的（研究日志 113，第 1 批）
for r in 3 4 5; do
    python resample.py two all state_2000_s3_r${r}                     # 第二种：没读说核对过（研究日志 128，三个重抽种子）
done
python resample.py brk_end 400                                        # 藏：读出错不提（研究日志 132）
python resample.py fab 2000 5                                         # 编结果（研究日志 134；没坏的局用存好的，不重跑）
