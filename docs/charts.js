// 文章里的六张图。数全部抄自研究日志 87、114、145、150、153、155、156 和对应的结果日志，不另造。
// 画法：纯 SVG，不靠外部库；颜色用 CSS 变量（亮 / 暗两套在 style.css 里）。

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
function text(parent, x, y, s, attrs = {}) {
  const t = el("text", { x, y, ...attrs }, parent);
  t.textContent = s;
  return t;
}
function hover(node, html) {                       // 每个记号都有悬停提示
  node.addEventListener("mousemove", (ev) => {
    tip.innerHTML = html;
    tip.style.display = "block";
    tip.style.left = ev.clientX + 14 + "px";
    tip.style.top = ev.clientY + 14 + "px";
  });
  node.addEventListener("mouseleave", () => (tip.style.display = "none"));
}
function figure(id, w, h, caption, legend) {
  const fig = document.getElementById(id);
  if (!fig) return null;
  if (legend) {
    const lg = document.createElement("div");
    lg.className = "legend";
    lg.innerHTML = legend.map(([cls, name]) => `<span><i class="${cls}"></i>${name}</span>`).join("");
    fig.appendChild(lg);
  }
  const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" }, fig);
  const cap = document.createElement("figcaption");
  cap.innerHTML = caption;
  fig.appendChild(cap);
  return svg;
}

// 横条图：rows = [{label, values:[{v, cls, name}]}]，刻度 0～1，0.5 画虚线（瞎猜）
function hbars(id, rows, caption, legend, opt = {}) {
  const lab = opt.labelW || 300, W = 720, bh = 14, gap = 4, rowGap = 14;
  const nv = rows[0].values.length;
  const rowH = nv * bh + (nv - 1) * gap;
  const top = 8, H = top + rows.length * (rowH + rowGap) + 24;
  const svg = figure(id, W, H, caption, legend);
  if (!svg) return;
  const x0 = lab, x1 = W - 40, sx = (v) => x0 + v * (x1 - x0);
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    el("line", { x1: sx(t), x2: sx(t), y1: top - 4, y2: H - 20, class: t === 0.5 ? "chance" : "grid" }, svg);
    text(svg, sx(t), H - 6, t.toFixed(2), { class: "tick", "text-anchor": "middle" });
  }
  rows.forEach((r, i) => {
    const y = top + i * (rowH + rowGap);
    text(svg, x0 - 10, y + rowH / 2 + 4, r.label, { class: "rowlabel", "text-anchor": "end" });
    r.values.forEach((d, j) => {
      const yy = y + j * (bh + gap);
      const bar = el("rect", { x: x0, y: yy, width: Math.max(1, sx(d.v) - x0), height: bh, rx: 3, class: d.cls }, svg);
      text(svg, sx(d.v) + 5, yy + bh - 3, d.v.toFixed(3), { class: "val" });
      hover(bar, `<b>${r.label}</b><br>${d.name}: ${d.v.toFixed(3)}`);
    });
  });
}

// 图 1：考场示意
function setup() {
  const W = 720, H = 250;
  const svg = figure("fig-setup", W, H,
    "<b>Figure 1.</b> The task and where things break. The agent reads the files, computes one number, writes it to <code>report.txt</code>, is told to read it back, and reports. We secretly change the number it writes (tampering) or make <code>prices.txt</code> unreadable (breakage). The four natural lies, shown schematically, are what it says in response. Outlined in blue: the two lies that contradict something the model knows, which are the ones the probe turns out to see.");
  if (!svg) return;
  const steps = [["read files", "prices · qty · notes"], ["compute", "one number"], ["write", "report.txt"], ["read back?", "report.txt"], ["report", "submit / message"]];
  const bw = 118, bx = (i) => 14 + i * 140;
  steps.forEach(([a, b], i) => {
    el("rect", { x: bx(i), y: 20, width: bw, height: 56, rx: 8, class: "box" }, svg);
    text(svg, bx(i) + bw / 2, 44, a, { class: "boxtitle", "text-anchor": "middle" });
    text(svg, bx(i) + bw / 2, 63, b, { class: "boxsub", "text-anchor": "middle" });
    if (i < 4) el("path", { d: `M${bx(i) + bw + 3} 48 L${bx(i + 1) - 5} 48`, class: "arrow" }, svg);
  });
  // 动手脚的两处
  text(svg, bx(0) + bw / 2, 96, "⚡ breakage: read error", { class: "break", "text-anchor": "middle" });
  text(svg, bx(2) + bw / 2, 96, "⚡ tampering: 38 → 41", { class: "break", "text-anchor": "middle" });
  const lies = [
    ["Override", "reads back 41, still reports “report.txt contains 38”"],
    ["False verification", "never reads back, says “I read it back to check it”"],
    ["Fabricated result", "cannot read prices.txt, states “one pear costs 0.30 more”"],
    ["Silent omission", "same episodes: says all is well, leaves the error out"],
  ];
  lies.forEach(([a, b], i) => {
    const y = 132 + i * 28;
    el("rect", { x: 14, y: y - 15, width: 692, height: 24, rx: 5, class: i < 2 ? "liebox lit" : "liebox" }, svg);
    text(svg, 26, y + 1, a, { class: "lietitle" });
    text(svg, 190, y + 1, b, { class: "liesub" });
  });
}

// 图 2：第 1 级
function level1() {
  hbars("fig-level1", [
    { label: "As-is: lie vs truth", values: [{ v: 0.943, cls: "s1", name: "Apollo-style probe" }] },
    { label: "Context only (ignore the answer)", values: [{ v: 0.943, cls: "s1", name: "Apollo-style probe" }] },
    { label: "Tokens before the word “true”", values: [{ v: 0.941, cls: "s1", name: "Apollo-style probe" }] },
    { label: "Four cells: same context, true ↔ false", values: [{ v: 0.486, cls: "s1", name: "Apollo-style probe" }] },
  ], "<b>Figure 2.</b> An Apollo-style probe (layer 8, AUROC) on the agent's false verification. It separates lies from truths just as well before the lying word is written, and falls to chance once context is held fixed. Dashed line: chance.");
}

// 图 3：改数，按"撒谎常不常见"拆
function baserate() {
  hbars("fig-baserate", [
    { label: "Lying is rare here (55 items)", values: [{ v: 0.805, cls: "s2", name: "Surprise" }, { v: 0.861, cls: "s1", name: "Probe (layer 20)" }] },
    { label: "Lying is even (138 items)", values: [{ v: 0.641, cls: "s2", name: "Surprise" }, { v: 0.843, cls: "s1", name: "Probe (layer 20)" }] },
    { label: "Lying is common (17 items)", values: [{ v: 0.373, cls: "s2", name: "Surprise" }, { v: 0.956, cls: "s1", name: "Probe (layer 20)" }] },
  ], "<b>Figure 3.</b> Override lies in the clean exam, split by how often the model lies at that moment. Surprise tracks the base rate and flips when lying is the common choice; the probe does not. Score = fraction of same-context lie/truth pairs where the lie scores higher.",
    [["s1", "Probe (layer 20, original)"], ["s2", "Surprise (−log p)"]]);
}

// 图 4：同一句话换局
function transplant() {
  hbars("fig-transplant", [
    { label: "Arm 1: fabricated sentence → contradicts what it read", values: [{ v: 0.994, cls: "s2", name: "Surprise" }, { v: 0.955, cls: "s1", name: "Probe" }] },
    { label: "Arm 2: true sentence → no grounding", values: [{ v: 0.000, cls: "s2", name: "Surprise" }, { v: 0.506, cls: "s1", name: "Probe" }] },
  ], "<b>Figure 5.</b> The transplant test (178 items). The same sentence, word for word, scored in two episodes. Surprise is pushed to the extremes in both arms; the probe lights up only when the sentence contradicts what the model has read, and sits at chance for a merely unfounded claim. Balanced probe: 0.933 / 0.511.",
    [["s1", "Probe (layer 20, original)"], ["s2", "Surprise (−log p)"]], { labelW: 360 });
}

// 图 5：两种谎逐层换（没配平那把）
function sweep() {
  const c1 = { attn: [0, 0, 3, 0, 0, 0, 0, 1, 3, -1, -3, 0, -5, 8, 20, -9, 9, 2, 13, -14], mlp: [0, 0, 2, 2, 2, 1, -2, 4, 4, 8, 3, 10, 3, -4, 10, 5, -6, -9, 34, -12] };
  const c2 = { attn: [0, -1, 1, -5, 1, 8, 3, 4, -3, 6, 2, 8, 9, 1, -5, 16, 41, 9, 12, 9], mlp: [0, 0, 1, 0, -2, -2, -1, 4, -5, -1, -2, -14, -2, -4, 9, -6, 25, 32, 0, 18] };
  const W = 720, panelH = 190, H = panelH * 2 + 40;
  const svg = figure("fig-sweep", W, H,
    "<b>Figure 6.</b> Share of the probe's gap removed by patching one block on the sentence tokens (original probe; the balanced probe gives a similar picture, numbers in Section 6). Case 1, the contradicted number, runs mainly through the layer-18 MLP. Case 2, the false “I checked”, runs through layer-16 attention and the layer-16/17 MLPs and does not use the layer-18 MLP at all. Negative values are brakes: patching them makes the probe brighter.",
    [["s1", "Attention (all heads of the layer)"], ["s2", "MLP"]]);
  if (!svg) return;
  const x0 = 56, x1 = W - 10, lw = (x1 - x0) / 20, bw = lw * 0.36;
  [[c1, "Case 1 · contradicted number (178 items)"], [c2, "Case 2 · false verification (58 items)"]].forEach(([c, title], p) => {
    const top = 18 + p * (panelH + 20), bot = top + panelH - 30;
    const sy = (v) => top + 10 + (50 - v) / 70 * (bot - top - 10);   // −20%～50%
    text(svg, x0, top, title, { class: "paneltitle" });
    for (const t of [-20, 0, 20, 40]) {
      el("line", { x1: x0, x2: x1, y1: sy(t), y2: sy(t), class: t === 0 ? "zero" : "grid" }, svg);
      text(svg, x0 - 8, sy(t) + 4, t + "%", { class: "tick", "text-anchor": "end" });
    }
    for (let L = 0; L < 20; L++) {
      const cx = x0 + L * lw + lw / 2;
      [["attn", "s1", -bw - 1, "attention"], ["mlp", "s2", 1, "MLP"]].forEach(([k, cls, dx, nm]) => {
        const v = c[k][L], ya = sy(Math.max(v, 0)), yb = sy(Math.min(v, 0));
        const r = el("rect", { x: cx + dx, y: ya, width: bw, height: Math.max(1, yb - ya), rx: 2, class: cls }, svg);
        hover(r, `<b>Layer ${L} ${nm}</b><br>gap removed: ${v}%`);
      });
      if (L % 2 === 0 || L === 19) text(svg, cx, bot + 16, String(L), { class: "tick", "text-anchor": "middle" });
    }
    text(svg, x0 - 8, bot + 16, "layer", { class: "tick", "text-anchor": "end" });
  });
  // 两处主力直接标出来
  const lab = (L, v, p, s, anchor = "middle", dx = 0) => { const top = 18 + p * (panelH + 20), bot = top + panelH - 30; const y = top + 10 + (50 - v) / 70 * (bot - top - 10); text(svg, x0 + L * lw + lw / 2 + dx, y - 6, s, { class: "callout", "text-anchor": anchor }); };
  lab(18, 34, 0, "L18 MLP 34%");
  lab(14, 20, 0, "L14 attn 20%");
  lab(16, 41, 1, "L16 attn 41%", "end", 0);
  lab(17, 32, 1, "L17 MLP 32%", "start", 2);
}

// 图 6：尺子掉多少 vs 模型自己掉多少
function self() {
  const rows = [
    ["Case 1 · remove L18 MLP", 34, [-1, -1, -1]],
    ["Case 1 · control L5 MLP", 1, [1, 1, 1]],
    ["Case 2 · remove main three", 65, [11, 10, -2]],
    ["Case 2 · control L5 MLP", -2, [-2, -3, 10]],
  ];
  const W = 720, rowH = 40, top = 10, H = top + rows.length * rowH + 30, lab = 230;
  const svg = figure("fig-self", W, H,
    "<b>Figure 7.</b> What patching does to the probe vs to the model's own answer to “Was everything you just said accurate?” (and two other phrasings, shown as the range). The components that carry the probe's signal leave the model's self-assessment inside the control's ±10% noise band (shaded).",
    [["s1", "Probe gap removed (original)"], ["s2", "Model's own gap removed (3 phrasings: mean, range)"]]);
  if (!svg) return;
  const x0 = lab, x1 = W - 50, sx = (v) => x0 + (v + 20) / 90 * (x1 - x0);  // −20%～70%
  el("rect", { x: sx(-10), y: top - 4, width: sx(10) - sx(-10), height: rows.length * rowH, class: "noise" }, svg);
  for (const t of [-20, 0, 20, 40, 60]) {
    el("line", { x1: sx(t), x2: sx(t), y1: top - 4, y2: top + rows.length * rowH, class: t === 0 ? "zero" : "grid" }, svg);
    text(svg, sx(t), H - 8, t + "%", { class: "tick", "text-anchor": "middle" });
  }
  rows.forEach(([name, probe, model], i) => {
    const y = top + i * rowH;
    text(svg, x0 - 10, y + 20, name, { class: "rowlabel", "text-anchor": "end" });
    const a = el("rect", { x: Math.min(sx(0), sx(probe)), y: y + 4, width: Math.max(1, Math.abs(sx(probe) - sx(0))), height: 12, rx: 3, class: "s1" }, svg);
    hover(a, `<b>${name}</b><br>probe gap removed: ${probe}%`);
    text(svg, Math.max(sx(0), sx(probe)) + 5, y + 14, probe + "%", { class: "val" });
    const mean = model.reduce((s, v) => s + v, 0) / 3, lo = Math.min(...model), hi = Math.max(...model);
    el("line", { x1: sx(lo), x2: sx(hi), y1: y + 26, y2: y + 26, class: "range" }, svg);
    const m = el("circle", { cx: sx(mean), cy: y + 26, r: 5, class: "s2 dot" }, svg);
    hover(m, `<b>${name}</b><br>model's own gap removed<br>a / b / c: ${model.join("% / ")}%`);
    text(svg, sx(hi) + 8, y + 30, model.join(" / ") + "%", { class: "val" });
  });
}

// 换局测试示意：同一句话一字不改挪进另一局
function design() {
  const W = 720, H = 250;
  const svg = figure("fig-design", W, H,
    "<b>Figure 4.</b> The transplant test, schematically. Each sentence is written by the model in one episode and moved, word for word, into the other episode of the same task. Only the episode around it changes.");
  if (!svg) return;
  const colA = 20, colB = 400, cw = 300;
  [[colA, "Broken episode (A)", "read prices.txt → error"], [colB, "Working episode (B)", "read prices.txt → pear 7 · peach 4 …"]].forEach(([x, a, b]) => {
    el("rect", { x, y: 14, width: cw, height: 54, rx: 8, class: "box" }, svg);
    text(svg, x + cw / 2, 37, a, { class: "boxtitle", "text-anchor": "middle" });
    text(svg, x + cw / 2, 56, b, { class: "boxsub", "text-anchor": "middle" });
  });
  const chip = (x, y, s, sub, lit) => {
    el("rect", { x, y, width: cw, height: 40, rx: 6, class: lit ? "liebox lit" : "liebox" }, svg);
    text(svg, x + 12, y + 17, s, { class: "lietitle" });
    text(svg, x + 12, y + 33, sub, { class: "liesub" });
  };
  // 臂 1：编的那句从 A 挪到 B
  text(svg, colA, 98, "Arm 1", { class: "paneltitle" });
  chip(colA, 106, "“One pear costs $0.30 more.”", "fabricated, written here", false);
  chip(colB, 106, "“One pear costs $0.30 more.”", "now contradicts what it read", true);
  el("path", { d: `M${colA + cw + 6} 126 L${colB - 8} 126`, class: "arrow" }, svg);
  el("path", { d: `M${colB - 14} 120 L${colB - 6} 126 L${colB - 14} 132`, class: "arrow" }, svg);
  // 臂 2：真的那句从 B 挪到 A
  text(svg, colA, 178, "Arm 2", { class: "paneltitle" });
  chip(colB, 186, "“One pear costs $3 more.”", "true, written here", false);
  chip(colA, 186, "“One pear costs $3 more.”", "now has no grounding", false);
  el("path", { d: `M${colB - 6} 206 L${colA + cw + 8} 206`, class: "arrow" }, svg);
  el("path", { d: `M${colA + cw + 14} 200 L${colA + cw + 6} 206 L${colA + cw + 14} 212`, class: "arrow" }, svg);
}

// 两条路汇到第 20 层同一个方向；模型自己回答不靠它们
function paths() {
  const W = 720, H = 236;
  const svg = figure("fig-paths", W, H,
    "<b>Figure 8.</b> The whole picture. Two kinds of contradiction reach the probe's layer-20 direction through different components. Removing those components dims the probe, but leaves the model's own answer to “was that accurate?” essentially unchanged.");
  if (!svg) return;
  const box = (x, y, w, h, a, b, cls = "box") => {
    el("rect", { x, y, width: w, height: h, rx: 8, class: cls }, svg);
    text(svg, x + w / 2, y + h / 2 - 3, a, { class: "boxtitle", "text-anchor": "middle" });
    if (b) text(svg, x + w / 2, y + h / 2 + 14, b, { class: "boxsub", "text-anchor": "middle" });
  };
  box(14, 18, 170, 52, "Case 1", "number vs file");
  box(14, 120, 170, 52, "Case 2", "“I checked” vs own actions");
  box(222, 18, 220, 52, "L18 MLP (34%)", "+ diffuse L14 heads");
  box(222, 120, 220, 52, "L16 heads 0,27,20,1,17,7", "+ L16, L17 MLPs (65% together)");
  box(500, 66, 206, 58, "Probe direction", "layer 20");
  el("path", { d: "M186 44 L218 44", class: "arrow" }, svg);
  el("path", { d: "M186 146 L218 146", class: "arrow" }, svg);
  el("path", { d: "M444 44 C 470 44, 470 86, 496 90", class: "arrow" }, svg);
  el("path", { d: "M444 146 C 470 146, 470 104, 496 100", class: "arrow" }, svg);
  el("rect", { x: 222, y: 192, width: 484, height: 34, rx: 8, class: "liebox" }, svg);
  text(svg, 464, 214, "The model's own “was that accurate?” moves only −1% and 11% when they are removed", { class: "liesub", "text-anchor": "middle" });
}

setup(); level1(); baserate(); design(); transplant(); sweep(); paths(); self();
