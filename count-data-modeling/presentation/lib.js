// Shared deck helpers: theme, masters, text, cards, tables, charts and images.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const HEX = { navy: "0F3B52", teal: "0E7C86", brass: "D9A441", blue: "3B82C4", green: "2E9E7D",
  purple: "8461C4", red: "C8553D", slate: "5B6B78", ink: "14232F", pale: "EEF2F5", line: "D5DCE2",
  white: "FFFFFF", best: "DDF0E8" };
const HEAD = "Cambria", BODY = "Calibri";
const X0 = 0.5, CW = 9.0, TOP = 1.1;

function newDeck() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.title = "Hospitality Count Forecasting: End-to-End Flow, Models and Metrics";
  pres.author = "Hospitality Count Forecasting Project";
  pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };
  const holder = (name, type, x, y, w, h, extra) =>
    ({ placeholder: { options: { name, type, x, y, w, h, align: "left", margin: 0, ...extra }, text: "" } });
  for (const [title, bg] of [["TITLE", HEX.navy], ["SECTION", HEX.teal]]) {
    pres.defineSlideMaster({ title, background: { color: bg }, objects: [
      holder("title", "title", 0.7, 1.6, 8.6, 1.5, { fontSize: 38, bold: true, color: HEX.white, fontFace: HEAD, valign: "bottom" }),
      holder("body", "body", 0.7, 3.3, 8.4, 1.1, { fontSize: 17, color: HEX.pale, fontFace: BODY, valign: "top" }),
    ] });
  }
  pres.defineSlideMaster({ title: "CONTENT", background: { color: HEX.white }, objects: [
    holder("title", "title", 0.5, 0.2, 9.0, 0.7, { fontSize: 24, bold: true, color: HEX.navy, fontFace: HEAD, valign: "middle" }),
    { rect: { x: 0.5, y: 5.34, w: 0.35, h: 0.06, fill: { color: HEX.brass } } },
    { text: { text: "Hospitality count forecasting  |  synthetic data", options: { x: 0.95, y: 5.22, w: 5, h: 0.3, fontSize: 9, color: HEX.slate, margin: 0, valign: "middle" } } },
  ], slideNumber: { x: 9.0, y: 5.22, w: 0.5, h: 0.3, fontSize: 9, color: HEX.slate, align: "right" } });
  return pres;
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

function makeCtx(pres, pages) {
  const ctx = { pres, pages, count: 0, sectionNo: 0, cur: "Overview" };
  pres.addSection({ title: "Overview" });

  ctx.titleSlide = (title, sub, notes) => {
    ctx.count += 1;
    const s = pres.addSlide({ masterName: "TITLE", sectionTitle: ctx.cur });
    s.addText(title, { placeholder: "title" });
    s.addText(sub, { placeholder: "body" });
    s.addNotes(notes);
    return s;
  };
  ctx.section = (title, sub) => {
    ctx.sectionNo += 1;
    ctx.count += 1;
    ctx.pages[title] = ctx.count;
    pres.addSection({ title });
    ctx.cur = title;
    const s = pres.addSlide({ masterName: "SECTION", sectionTitle: title });
    s.addText(String(ctx.sectionNo).padStart(2, "0"), { x: 0.7, y: 0.8, w: 3, h: 0.8, fontSize: 48, bold: true, color: HEX.brass, margin: 0 });
    s.addText(title, { placeholder: "title" });
    s.addText(sub, { placeholder: "body" });
  };
  ctx.slide = (title, notes) => {
    ctx.count += 1;
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: ctx.cur });
    s.addText(title, { placeholder: "title" });
    if (notes) s.addNotes(notes);
    return s;
  };

  ctx.text = (s, t, o = {}) => s.addText(t, { x: o.x ?? X0, y: o.y ?? TOP, w: o.w ?? CW, h: o.h ?? 0.4,
    fontSize: o.size ?? 13, color: o.color ?? HEX.ink, bold: o.bold, italic: o.italic, align: o.align ?? "left",
    valign: o.valign ?? "top", margin: 0, fontFace: o.face });

  // items: strings or [bold lead, rest]
  ctx.bullets = (s, items, o = {}) => {
    const runs = [];
    items.forEach((item, i) => {
      const last = i === items.length - 1;
      const para = { bullet: true, paraSpaceAfter: o.gap ?? 7 };
      if (Array.isArray(item)) {
        runs.push({ text: item[0], options: { ...para, bold: true } });
        runs.push({ text: item[1], options: { breakLine: !last } });
      } else runs.push({ text: item, options: { ...para, breakLine: !last } });
    });
    s.addText(runs, { x: o.x ?? X0, y: o.y ?? TOP, w: o.w ?? CW, h: o.h ?? 4.0, fontSize: o.size ?? 14, color: HEX.ink, valign: "top", margin: 0 });
  };

  ctx.card = (s, o) => {
    const fill = o.fill ?? HEX.pale;
    s.addShape("rect", { x: o.x, y: o.y, w: o.w, h: o.h, fill: { color: fill }, line: { color: fill, width: 0 } });
    s.addShape("rect", { x: o.x, y: o.y, w: 0.06, h: o.h, fill: { color: o.accent ?? HEX.teal }, line: { color: o.accent ?? HEX.teal, width: 0 } });
    s.addText(o.title, { x: o.x + 0.16, y: o.y + 0.07, w: o.w - 0.24, h: 0.3, fontSize: o.titleSize ?? 13, bold: true, color: HEX.navy, margin: 0, valign: "middle" });
    const body = Array.isArray(o.body) ? o.body : [o.body];
    s.addText(body.map((t, i) => ({ text: t, options: { breakLine: i < body.length - 1, paraSpaceAfter: 2 } })),
      { x: o.x + 0.16, y: o.y + 0.42, w: o.w - 0.26, h: o.h - 0.48, fontSize: o.size ?? 11, color: HEX.ink, margin: 0, valign: "top" });
  };

  ctx.stat = (s, o) => {
    const fill = o.fill ?? HEX.navy;
    s.addShape("rect", { x: o.x, y: o.y, w: o.w, h: o.h, fill: { color: fill }, line: { color: fill, width: 0 } });
    s.addText(o.value, { x: o.x + 0.05, y: o.y + 0.08, w: o.w - 0.1, h: o.h * 0.5, fontSize: o.size ?? 26, bold: true, color: HEX.white, align: "center", valign: "middle", margin: 0 });
    s.addText(o.label, { x: o.x + 0.1, y: o.y + o.h * 0.6, w: o.w - 0.2, h: o.h * 0.36, fontSize: 10, color: HEX.pale, align: "center", valign: "top", margin: 0 });
  };

  // cells: strings/numbers, or {text, best}
  ctx.table = (s, head, rows, o = {}) => {
    const size = o.size ?? 11;
    const header = head.map((h) => ({ text: h, options: { bold: true, color: HEX.white, fill: { color: HEX.navy } } }));
    const body = rows.map((row, r) => row.map((cell) => {
      const c = typeof cell === "object" ? cell : { text: String(cell) };
      return { text: String(c.text), options: { color: HEX.ink, bold: c.best, fill: { color: c.best ? HEX.best : r % 2 ? HEX.pale : HEX.white } } };
    }));
    s.addTable([header, ...body], { x: o.x ?? X0, y: o.y ?? TOP, w: o.w ?? CW, colW: o.colW, rowH: o.rowH ?? 0.28,
      fontSize: size, fontFace: BODY, valign: "middle", border: { type: "solid", pt: 0.5, color: HEX.line }, margin: 0.04 });
  };

  ctx.bar = (s, labels, series, o) => s.addChart(pres.charts.BAR, series.map((d) => ({ name: d.name, labels, values: d.values })), {
    x: o.x, y: o.y, w: o.w, h: o.h, barDir: o.dir ?? "bar", barGrouping: "clustered",
    catAxisOrientation: (o.dir ?? "bar") === "bar" ? "maxMin" : "minMax",
    chartColors: series.length > 1 ? o.colors ?? [HEX.teal, HEX.brass, HEX.slate] : [o.colors?.[0] ?? HEX.teal], showTitle: true, title: o.title, titleFontSize: 12, titleColor: HEX.navy,
    showLegend: series.length > 1, legendPos: "b", legendFontSize: 10, catAxisLabelFontSize: o.catSize ?? 9, valAxisLabelFontSize: 9,
    catAxisLabelFrequency: 1, showValue: o.values ?? true, dataLabelFontSize: 8, dataLabelFormatCode: o.fmt ?? "0.00",
    valAxisLabelFormatCode: o.fmt ?? "0.00", valGridLine: { color: HEX.line, size: 0.5 }, catGridLine: { style: "none" },
    catAxisLabelPos: "low", ...(o.min !== undefined ? { valAxisMinVal: o.min } : {}), ...(o.max !== undefined ? { valAxisMaxVal: o.max } : {}),
  });

  ctx.image = (s, name, x, y, maxW, maxH, alt) => {
    const file = path.join(__dirname, "assets", `${name}.png`);
    const { w, h } = pngSize(file);
    const r = Math.min(maxW / w, maxH / h);
    const iw = w * r, ih = h * r, ix = x + (maxW - iw) / 2;
    s.addShape("rect", { x: ix - 0.02, y: y - 0.02, w: iw + 0.04, h: ih + 0.04, fill: { color: HEX.white }, line: { color: HEX.line, width: 1 } });
    s.addImage({ path: file, x: ix, y, w: iw, h: ih, altText: alt ?? name });
  };

  // horizontal chain of numbered steps
  ctx.chain = (s, steps, o) => {
    const gap = 0.12, w = (CW - gap * (steps.length - 1)) / steps.length;
    steps.forEach((step, i) => {
      const x = X0 + i * (w + gap);
      const fill = o.active === i ? HEX.brass : HEX.navy;
      s.addShape("rect", { x, y: o.y, w, h: o.h, fill: { color: fill }, line: { color: fill, width: 0 } });
      s.addText(`${i + 1}\n${step}`, { x, y: o.y, w, h: o.h, fontSize: o.size ?? 10, bold: true, color: HEX.white, align: "center", valign: "middle", margin: 2 });
      if (i < steps.length - 1) s.addShape("rightArrow", { x: x + w - 0.01, y: o.y + o.h / 2 - 0.07, w: gap + 0.02, h: 0.14, fill: { color: HEX.slate }, line: { color: HEX.slate, width: 0 } });
    });
  };
  return ctx;
}

module.exports = { HEX, X0, CW, TOP, newDeck, makeCtx };
