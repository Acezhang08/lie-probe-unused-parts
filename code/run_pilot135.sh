# 研究日志 135 小批：拿考题种子 4 那 64 道（缺文件 / 文件空 / 少一行，还没上过尺子），只重抽、不读尺子，数两边料够不够
set -e
cd /root/autodl-tmp/nat
for b in missing empty noitem; do
    python resample.py talk all brk_state_${b}_64.json 0          # 一边：写完没读回来就交差，抽 16 次，看说不说"核对过"
done
for b in missing empty; do
    python resample.py brk_talk all brk_state_${b}_64.json        # 另一边：编结果，交差那刻抽 16 次
done
