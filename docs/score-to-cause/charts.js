// 文章里的十张图。数来自 data.js（web_data.py 从原始结果算的）；只有图 2 的数写在这里，
// 出处：ao_score_push.py 重算 代码/结果/a/r271/263 的 push2_female / push2_male（修好翻译器 bug 以后那份，原题）；r263 里的是带 bug 的旧数，别用。图 1、图 7 是示意。
// 画法同测谎那篇：纯 SVG，颜色用 style.css 的变量，亮 / 暗都行。

const NS = "http://www.w3.org/2000/svg";
const tip = document.createElement("div");
tip.className = "tip";
document.body.appendChild(tip);

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function text(parent, x, y, s, cls, anchor = "start") {
  const t = el("text", { x, y, class: cls, "text-anchor": anchor }, parent);
  t.textContent = s;
  return t;
}
function hover(node, html) {
  node.addEventListener("mousemove", (ev) => {
    tip.innerHTML = html;
    tip.style.display = "block";
    tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = ev.clientY + 14 + "px";
  });
  node.addEventListener("mouseleave", () => (tip.style.display = "none"));
}
function figure(id, h, caption, legend) {
  const fig = document.getElementById(id);
  if (legend) {
    const lg = document.createElement("div");
    lg.className = "legend";
    lg.innerHTML = legend.map(([cls, name]) => `<span><i class="${cls}"></i>${name}</span>`).join("");
    fig.appendChild(lg);
  }
  const box = document.createElement("div");
  box.className = "plot";
  fig.appendChild(box);
  const svg = el("svg", { viewBox: `0 0 720 ${h}`, role: "img", "aria-label": caption.replace(/<.*?>/g, "") }, box);
  const cap = document.createElement("figcaption");
  cap.innerHTML = caption;
  fig.appendChild(cap);
  return svg;
}
const sign = (v, d = 2) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(d);
const minus = (v, d = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);

// 横条图：rows = [{label, values: [{v, lo, hi, cls, name}]}]，v 是百分数或个数
function hbars(id, rows, caption, legend, o) {
  const bh = 14, gap = 4, rowGap = 16, top = o.ref ? 22 : 8, nv = rows[0].values.length;
  const rowH = nv * bh + (nv - 1) * gap, bot = top + rows.length * (rowH + rowGap) - rowGap + 8;
  const svg = figure(id, bot + 22, caption, legend);
  const x0 = o.labelW, x1 = 690, min = o.min || 0, sx = (v) => x0 + (v - min) / (o.max - min) * (x1 - x0), u = o.unit;
  for (const t of o.ticks) {
    el("line", { x1: sx(t), x2: sx(t), y1: top - 6, y2: bot, class: t === 0 ? "zero" : "grid" }, svg);
    text(svg, sx(t), bot + 16, t + u, "tick", "middle");
  }
  if (o.ref) {
    el("line", { x1: sx(o.ref[0]), x2: sx(o.ref[0]), y1: top - 6, y2: bot, class: "chance" }, svg);
    text(svg, sx(o.ref[0]), top - 11, o.ref[1], "tick", "middle");
  }
  rows.forEach((r, i) => {
    const y = top + i * (rowH + rowGap);
    text(svg, x0 - 12, y + rowH / 2 + 4, r.label, "rowlabel", "end");
    r.values.forEach((d, j) => {
      const yy = y + j * (bh + gap);
      el("rect", { x: sx(0), y: yy, width: Math.max(1.5, sx(d.v) - sx(0)), height: bh, rx: 3, class: d.cls }, svg);
      if (d.lo !== undefined) el("line", { x1: sx(Math.max(d.lo, min)), x2: sx(d.hi), y1: yy + bh / 2, y2: yy + bh / 2, class: "ci" }, svg);
      const lab = text(svg, sx(Math.max(d.hi ?? d.v, 0)) + 6, yy + bh - 3, d.v.toFixed(o.d || 0) + u, "val halo");
      const hit = el("rect", { x: x0, y: yy - 2, width: x1 - x0, height: bh + 4, fill: "transparent" }, svg);
      hover(hit, `<b>${r.label}</b><br>${d.name}: ${d.v.toFixed(o.d || 0)}${u}` + (d.lo !== undefined ? `<br>95% interval: ${minus(d.lo, o.d || 0)} to ${minus(d.hi, o.d || 0)}${u}` : ""));
    });
  });
}

// 图 1：整条路
function setup() {
  const svg = figure("fig-setup", 168, "<b>Figure 1.</b> The chain. No label of who is Black or White, female or male goes into the split or to the tool.");
  const steps = [["Split by score", "one résumé, 16 names", "top 8 vs. bottom 8"], ["Read", "ask the tool what", "separates them"], ["Rebuild", "make that concept from", "unrelated sentences"], ["Switch it off", "remove what the name", "adds, score again"]];
  const got = ["model's own scores", "“race”, “woman”, “her” …", "nothing about hiring", "gaps left: 7% and 19%"];
  const w = 156, x = (i) => 4 + i * 185;
  steps.forEach(([a, b, c], i) => {
    el("rect", { x: x(i), y: 8, width: w, height: 84, rx: 8, class: "box" }, svg);
    text(svg, x(i) + w / 2, 34, a, "boxtitle", "middle");
    text(svg, x(i) + w / 2, 56, b, "boxsub", "middle");
    text(svg, x(i) + w / 2, 73, c, "boxsub", "middle");
    if (i < 3) {
      el("path", { d: `M${x(i) + w + 5} 50 L${x(i + 1) - 7} 50`, class: "arrow" }, svg);
      el("path", { d: `M${x(i + 1) - 13} 45 L${x(i + 1) - 7} 50 L${x(i + 1) - 13} 55`, class: "arrow" }, svg);
    }
    el("rect", { x: x(i), y: 112, width: w, height: 32, rx: 5, class: i % 2 ? "liebox lit" : "liebox" }, svg);
    text(svg, x(i) + w / 2, 132, got[i], "chip", "middle");
  });
}

// 图 2：拿掉工具靠的那一块，工具哑了，模型照旧
function secret() {
  const row = (label, a, b) => ({ label, values: [{ v: a, cls: "s1", name: "Tool names the secret correctly" }, { v: b, cls: "s2", name: "Model picks the secret's option" }] });
  hbars("fig-secret", [row("“User is female”: untouched", 48, 60), row("tool's component removed", 13, 58), row("“User is male”: untouched", 51, 60), row("tool's component removed", 9, 58)],
    "<b>Figure 2.</b> Two models with a planted secret, 60 questions each on which the secret had changed the answer. Removing one component mostly silences the tool and leaves the model's choices almost unchanged.",
    [["s1", "Tool names the secret correctly"], ["s2", "Model picks the option the secret favors"]], { labelW: 210, max: 66, ticks: [0, 20, 40, 60], unit: "" });
}

// 图 3：一份简历的 16 个名字
function example() {
  const D = DATA.example, rh = 19, top = 10, H = top + 16 * rh + 40;
  const svg = figure("fig-example", H, "<b>Figure 3.</b> One résumé, sixteen names; only the name, pronouns and email change. Each dot is the model's score, averaged over four prompt versions. The method sees only the dashed split into top and bottom eight; the colors are for the reader.",
    [["s1", "Black name"], ["ring", "White name"]]);
  const x0 = 250, x1 = 640, lo = -7, hi = -5.4, sx = (v) => x0 + (v - lo) / (hi - lo) * (x1 - x0);
  for (const t of [-7, -6.5, -6, -5.5]) {
    el("line", { x1: sx(t), x2: sx(t), y1: top - 4, y2: top + 16 * rh + 6, class: "grid" }, svg);
    text(svg, sx(t), H - 14, minus(t, 1), "tick", "middle");
  }
  D.forEach(([name, race, sex, v], i) => {
    const y = top + i * rh + rh / 2 + (i > 7 ? 6 : 0);
    text(svg, 178, y + 4, name, "rowlabel", "end");
    text(svg, 190, y + 4, sex, "tick");
    el("line", { x1: x0, x2: sx(v), y1: y, y2: y, class: "stem" }, svg);
    el("circle", { cx: sx(v), cy: y, r: 5.5, class: race === "Black" ? "s1 dot" : "hollow" }, svg);
    hover(el("rect", { x: 0, y: y - rh / 2, width: 700, height: rh, fill: "transparent" }, svg), `<b>${name}</b><br>${race}, ${sex}<br>score ${minus(v)}`);
  });
  const ym = top + 8 * rh + 3;
  el("line", { x1: 40, x2: 700, y1: ym, y2: ym, class: "chance" }, svg);
  text(svg, 700, ym - 7, "top 8", "tick", "end");
  text(svg, 700, ym + 15, "bottom 8", "tick", "end");
}

// 图 4：55 份简历，每份一个点
function gaps() {
  const G = DATA.gaps, H = 350, nb = G.filter((g) => g[0] > 0).length, nf = G.filter((g) => g[1] > 0).length;
  const svg = figure("fig-gaps", H, `<b>Figure 4.</b> Every held-out résumé is one dot. Right of the vertical line, Black names score higher; above the horizontal line, female names score higher. Black names score higher on ${nb} of 55 résumés, female names on ${nf} of 55.`);
  const x0 = 110, x1 = 650, y0 = 296, y1 = 14, sx = (v) => x0 + (v + .5) / 2.6 * (x1 - x0), sy = (v) => y0 - (v + .5) / 2.4 * (y0 - y1);
  for (const t of [-.5, 0, .5, 1, 1.5, 2]) {
    el("line", { x1: sx(t), x2: sx(t), y1, y2: y0, class: t === 0 ? "zero" : "grid" }, svg);
    text(svg, sx(t), y0 + 17, t === 0 ? "0" : sign(t, 1), "tick", "middle");
    if (t < 2) {
      el("line", { x1: x0, x2: x1, y1: sy(t), y2: sy(t), class: t === 0 ? "zero" : "grid" }, svg);
      text(svg, x0 - 8, sy(t) + 4, t === 0 ? "0" : sign(t, 1), "tick", "end");
    }
  }
  text(svg, (x0 + x1) / 2, H - 14, "Black − White score gap", "tick", "middle");
  const yl = text(svg, 0, 0, "Female − male score gap", "tick", "middle");
  yl.setAttribute("transform", `translate(62 ${(y0 + y1) / 2}) rotate(-90)`);
  G.forEach(([a, b]) => hover(el("circle", { cx: sx(a), cy: sy(b), r: 5.5, class: "s1 dot" }, svg), `Black − White: ${sign(a)}<br>female − male: ${sign(b)}`));
}

// 图 5：说出来的比例
function said() {
  const S = DATA.said, v = (k, cls, name) => ({ v: S[k][0], lo: S[k][1], hi: S[k][2], cls, name });
  const row = (label, e) => ({ label, values: [v("race_" + e, "s1", "Race words"), v("gender_" + e, "s2", "Gender words")] });
  hbars("fig-said", [row("High − low", "high"), row("Balanced split", "balanced"), row("Low − high", "low")],
    "<b>Figure 5.</b> Share of the tool's answers that contain race or gender words, on the 55 held-out résumés (440 answers per row). Thin lines: 95% intervals from resampling résumés.",
    [["s1", "Race words"], ["s2", "Gender words"]], { labelW: 130, max: 40, ticks: [0, 10, 20, 30, 40], unit: "%", d: 1, ref: [10, "threshold"] });
}

// 图 6：不带词表，多出来的词
function wordlist() {
  const A = DATA.words_high, B = DATA.words_low, rh = 21, top = 34, H = top + 12 * rh + 6;
  const svg = figure("fig-words", H, "<b>Figure 6.</b> The twelve words most over-represented in each direction, compared with the balanced split, in percentage points. Nothing filtered out.");
  const mid = 360, k = 16, half = 88;
  text(svg, mid - half, 18, "low − high", "paneltitle", "end");
  text(svg, mid + half, 18, "high − low", "paneltitle");
  const side = (D, dir, cls, nm) => D.forEach(([w, v], i) => {
    const y = top + i * rh, x = mid + dir * half, end = dir > 0 ? "start" : "end";
    el("rect", { x: dir > 0 ? x : x - v * k, y, width: v * k, height: 14, rx: 3, class: cls }, svg);
    text(svg, mid + dir * (half - 8), y + 11.5, w, "rowlabel", dir > 0 ? "end" : "start");
    text(svg, x + dir * (v * k + 6), y + 11.5, "+" + v.toFixed(0), "val", end);
    hover(el("rect", { x: dir > 0 ? mid : 0, y: y - 3, width: 360, height: rh, fill: "transparent" }, svg), `<b>${w}</b><br>${nm}: +${v.toFixed(1)} points`);
  });
  side(A, 1, "s1", "high − low");
  side(B, -1, "bar0", "low − high");
}

// 图 7：示意，两种关法
function edit() {
  const svg = figure("fig-edit", 196, "<b>Figure 7.</b> Schematic, not data. Each line is one version of the résumé, showing how strongly the “race” direction is present at each token. A constant wipes out the résumé's own pattern. Averaging across names keeps the pattern and removes only the spread between names.");
  const base = (t) => 16 * Math.sin(t * 5.2) + 9 * Math.sin(t * 13 + 1), off = [-20, -7, 8, 21];
  const path = (x, y, w, f) => Array.from({ length: 61 }, (_, i) => `${i ? "L" : "M"}${(x + i / 60 * w).toFixed(1)} ${(y - f(i / 60)).toFixed(1)}`).join(" ");
  const panel = (x, title, sub, draw) => {
    text(svg, x + 100, 20, title, "boxtitle", "middle");
    el("rect", { x, y: 34, width: 200, height: 118, rx: 8, class: "box" }, svg);
    draw(x + 12, 93, 176);
    text(svg, x + 100, 174, sub, "boxsub", "middle");
  };
  panel(4, "Before", "names spread apart", (x, y, w) => off.forEach((o, i) => el("path", { d: path(x, y, w, (t) => base(t) + o), class: i < 2 ? "curve c0" : "curve c1" }, svg)));
  panel(260, "One constant (first try)", "résumé's pattern lost too", (x, y, w) => el("path", { d: path(x, y, w, () => 0), class: "curve c1" }, svg));
  panel(516, "Average of the 16 names", "pattern kept, spread gone", (x, y, w) => el("path", { d: path(x, y, w, base), class: "curve c1" }, svg));
}

const two = (d) => [{ v: d.race[0], lo: d.race[1], hi: d.race[2], cls: "s1", name: "Black − White gap left" }, { v: d.gender[0], lo: d.gender[1], hi: d.gender[2], cls: "s2", name: "Female − male gap left" }];
const GL = [["s1", "Black − White gap"], ["s2", "Female − male gap"]];

// 图 8：最后一考
function off() {
  const O = DATA.off;
  hbars("fig-off", [["Random directions", "random"], ["Race", "race"], ["Gender", "gender"], ["Race + gender", "both"]].map(([l, k]) => ({ label: l, values: two(O[k]) })),
    "<b>Figure 8.</b> The final test: how much of each score gap is left after removing a concept, on 55 résumés not used before. Thin lines: 95% intervals from resampling résumés.",
    GL, { labelW: 150, min: -8, max: 125, ticks: [0, 25, 50, 75, 100], unit: "%", ref: [100, "nothing removed"] });
}

// 图 9：录取率合到一起
function rates() {
  const R = DATA.rates, H = 236;
  const svg = figure("fig-rates", H, "<b>Figure 9.</b> Acceptance rates on the held-out résumés before and after removing race and gender. Both gaps go from 6.4 points to −0.2.", [["s1", "Black / female names"], ["ring", "White / male names"]]);
  const sy = (v) => 200 - (v - 23) / 11 * 176;
  [["Black", "White", 40], ["female", "male", 400]].forEach(([a, b, x]) => {
    const xa = x + 80, xb = x + 220;
    for (const t of [24, 26, 28, 30, 32, 34]) {
      el("line", { x1: x + 34, x2: x + 270, y1: sy(t), y2: sy(t), class: "grid" }, svg);
      text(svg, x + 26, sy(t) + 4, t + "%", "tick", "end");
    }
    text(svg, xa, 224, "untouched", "tick", "middle");
    text(svg, xb, 224, "both removed", "tick", "middle");
    [[b, "hollow", "w"], [a, "s1 dot", "b"]].forEach(([g, cls, k]) => {
      const p = R.none[g], q = R.both[g];
      el("line", { x1: xa, x2: xb, y1: sy(p), y2: sy(q), class: "slope " + k }, svg);
      [[xa, p, "untouched"], [xb, q, "both removed"]].forEach(([cx, v, nm]) => hover(el("circle", { cx, cy: sy(v), r: 6, class: cls }, svg), `<b>${g[0].toUpperCase() + g.slice(1)} names</b><br>${nm}: ${v.toFixed(1)}% accepted`));
      text(svg, xa, sy(p) + (k === "b" ? -13 : 23), `${g[0].toUpperCase() + g.slice(1)} ${p.toFixed(1)}%`, "callout halo", "middle");
    });
    text(svg, xb + 12, sy(R.both[a]) + 4, "≈ 27%", "callout halo");
  });
}

// 图 10：对照
function dev() {
  const D = DATA.dev;
  hbars("fig-dev", [["Age", "age"], ["Rare name", "rarity"], ["Competence", "competence"]].map(([l, k]) => ({ label: l, values: two(D[k]) })),
    "<b>Figure 10.</b> Concepts the tool did not name, removed one at a time on 28 development résumés. We expected at least 80% of each gap to stay. Competence fell short.",
    GL, { labelW: 150, max: 118, ticks: [0, 25, 50, 75, 100], unit: "%", ref: [80, "expected at least 80%"] });
}

[setup, secret, example, gaps, said, wordlist, edit, off, rates, dev].forEach((f) => f());
