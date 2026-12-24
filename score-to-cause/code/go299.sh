# 研究日志 299：先关五种性别，再让翻译器说剩下的；前一步断了后一步不跑
set -e
cd /root/autodl-tmp/a
python -u hire_sex.py hire.json r297_all.json ../r298/say.json ../r299/sex.json > ../r299/sex.log 2>&1
python -u hire_sex_say.py ../r299/sex.pt hire.json ../r299/sex_say.json > ../r299/sex_say.log 2>&1
cp -r /root/autodl-tmp/r299 /root/keep/
echo 全好 > ../r299/done
