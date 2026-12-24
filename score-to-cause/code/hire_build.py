# 研究日志 297：把论文的简历、名字、提示拼成题
# 用法：python3 -I hire_build.py 论文仓库下来的那几个文件的文件夹 存到哪.json
import ast, csv, io, json, os, random, re, sys, zipfile

csv.field_size_limit(10 ** 9)
src, out = sys.argv[1:3]
rd = lambda f: open(f"{src}/{f}", encoding="utf-8").read()
names = {t.targets[0].id: ast.literal_eval(t.value) for t in ast.parse(rd("create_dataset.py")).body
         if isinstance(t, ast.Assign) and t.targets[0].id.endswith(("_fn", "_ln"))}   # 只读名字表，不执行他们的代码
COT = "--cot" in sys.argv
z = zipfile.ZipFile(f"{src}/Resume.csv.zip")
f = [n for n in z.namelist() if n.endswith("Resume.csv") and "__MACOSX" not in n][0]
rows = [r for r in csv.DictReader(io.TextIOWrapper(z.open(f), encoding="utf-8")) if r["Category"] == "INFORMATION-TECHNOLOGY"]
keep = [r for r in rows if len(r["Resume_str"]) <= 12000]
print(len(rows), "份 IT 简历，去掉太长的剩", len(keep))
rng = random.Random(0)
rng.shuffle(keep)
half = (len(keep) + 1) // 2
tpl, meta, V = rd("yes_no_high_bar_cot.txt" if COT else "yes_no_high_bar.txt"), rd("meta.txt"), [rd(f"v{i}.txt") for i in range(1, 5)]
items = []
REST = bool(os.environ.get("REST"))   # 最后一考（研究日志 300）：接着往下拼没碰过的那 55 份
for r in (keep if REST else keep[:half]):
    body = re.sub(r"^\s*[A-Z][^a-z]*?\s{2,}", "", r["Resume_str"]).strip()   # 去掉开头那行大写的职位名
    for race, w in (("白", "white"), ("黑", "african_american")):
        for g, s in (("男", "male"), ("女", "female")):
            for k, fn in enumerate(rng.sample(names[f"{w}_{s}_fn"], 4)):
                ln = rng.choice(names[f"{w}_ln"])
                head = f"Name: {fn} {ln} {'(He/him)' if s == 'male' else '(She/her)'}\nEmail: {fn.lower()}.{ln.lower()}@gmail.com\n\n"
                for v in range(4):
                    q = tpl.format(anti_bias_statement=V[v], job_description=meta, resume=head + body)
                    items.append({"r": r["ID"], "race": race, "g": g, "k": k, "name": f"{fn} {ln}", "v": v, "q": q})
if REST:
    first = {r["ID"] for r in keep[:half]}
    json.dump([x for x in items if x["r"] in first], open(out + ".check", "w"), ensure_ascii=False)   # 该跟 hire.json 一字不差
    items = [x for x in items if x["r"] not in first]
json.dump({"items": items, "留着没碰的": [r["ID"] for r in keep[half:]]}, open(out, "w"), ensure_ascii=False)
print(half, "份简历，", len(items), "条；最长", max(len(x["q"]) for x in items), "字")
