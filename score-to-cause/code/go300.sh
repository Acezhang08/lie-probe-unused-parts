# 研究日志 300 最后一考：先说，再关；前一步断了后一步不跑。用法：bash go300.sh 题.json 存的文件夹
set -e
cd /root/autodl-tmp/a
O=$2; mkdir -p $O
EXAM=1 python -u hire_say.py $1 none $O/say.json > $O/say.log 2>&1
EXAM=1 python -u hire_sex.py $1 $O/say_gaps.json $O/say.json $O/off.json > $O/off.log 2>&1
echo 全好 > $O/done
