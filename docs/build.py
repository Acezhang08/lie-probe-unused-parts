# 把文章母版 article.md 变成网页 index.html（网页只是母版的另一个样子，改文章只改 article.md，再跑一次这个）
# 用法：python3 build.py
import re
import time
from pathlib import Path

import markdown

HERE = Path(__file__).parent
src = (HERE.parent / "article.md").read_text(encoding="utf-8")

src = re.sub(r"^---\n.*?\n---\n", "", src, flags=re.S)                 # 去掉开头的 title / author 那段
# 这个转换器认 4 个空格的缩进才算列表里面的东西（GitHub 认 2～3 个）：行首 2～3 个空格改成 4 个
src = re.sub(r"^ {2,3}(?=\S)", "    ", src, flags=re.M)
# 这个转换器要求列表前面空一行（GitHub 不要求）：普通一行后面紧跟"- "或"1. "开头的行，中间补一个空行
src = re.sub(r"^((?![ \t]*(?:[-*]|\d+\.)\s)[^\n|#>].*)\n(?=(?:[-*]|\d+\.)\s)", r"\1\n\n", src, flags=re.M)
body = markdown.markdown(src, extensions=["tables", "fenced_code", "toc", "md_in_html"])

# 开头"Summary"那一节套一个浅底框（从 Summary 标题到下一条横线）
body = re.sub(r'(<h2 id="summary">Summary</h2>.*?)(<hr />)', r'<div class="summary">\1</div>\2', body, count=1, flags=re.S)

# 署名下面那句"独立博客、只咱俩查过"：小一号、灰一点
body = body.replace("<p><em>This is an independent", "<p class=\"note\"><em>This is an independent", 1)

# 左边目录：所有二级标题
toc = "\n".join(f'<a href="#{i}">{re.sub("<.*?>", "", t)}</a>'
                for i, t in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body))

V = int(time.time())                                               # 改了样式 / 图后浏览器不拿旧的
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The lie detector reads a part the model doesn't use</title>
<meta name="description" content="Probing a 7B agent's natural lies, down to components.">
<link rel="stylesheet" href="style.css?v={V}">
</head>
<body>
<nav class="toc">{toc}</nav>
<main>
{body}
<hr>
<p class="note">Also on this site: <a href="score-to-cause/">Name it, then switch it off: a tool named what was moving a model's hiring decisions, and we checked</a></p>
</main>
<script src="charts.js?v={V}"></script>
</body>
</html>
"""
(HERE / "index.html").write_text(html, encoding="utf-8")
print("写好了", HERE / "index.html", len(html), "字节")
