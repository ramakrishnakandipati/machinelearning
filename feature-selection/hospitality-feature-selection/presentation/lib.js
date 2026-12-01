// Shared helpers for the deck: theme, layouts, cards, tables, charts, images.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const THEME = {
  name: "Hospitality Analytics",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14232F", lt1: "FFFFFF", dk2: "5B6B78", lt2: "EEF2F5",
    accent1: "0F3B52", accent2: "0E7C86", accent3: "D9A441",
    accent4: "3B82C4", accent5: "2E9E7D", accent6: "8461C4",
    hlink: "0E7C86", folHlink: "8461C4",
  },
};
const HEX = { navy: "0F3B52", teal: "0E7C86", brass: "D9A441", blue: "3B82C4", green: "2E9E7D",
  purple: "8461C4", slate: "5B6B78", red: "C8553D", line: "D5DCE2", ink: "14232F" };
const PARADIGM_HEX = { filter: HEX.blue, wrapper: HEX.brass, embedded: HEX.green, hybrid: HEX.purple, baseline: HEX.slate };

const W = 10, H = 5.625;
const X0 = 0.5, CW = 9.0, TOP = 1.15;

function newDeck() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.title = "Hospitality Feature Selection Platform: End-to-End Flow, Models and Metrics";
  pres.author = "Hospitality Feature Selection Project";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  const dots = [C.accent4, C.accent3, C.accent5, C.accent6].map((c, i) => ({
    rect: undefined, ellipse: { x: 0.5 + i * 0.2, y: 5.31, w: 0.12, h: 0.12, fill: { color: c } },
  }));
  pres.defineSlideMaster({
    title: "TITLE", background: { color: C.accent1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.55, w: 8.6, h: 1.5, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.2, w: 8.2, h: 1.0, fontSize: 18, color: C.background2, align: "left", valign: "top" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "SECTION", background: { color: C.accent2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 2.0, w: 8.6, h: 1.1, fontSize: 38, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.2, w: 8.2, h: 1.1, fontSize: 18, color: C.background2, align: "left", valign: "top" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.25, w: 9.0, h: 0.75, fontSize: 28, bold: true, color: C.accent1, align: "left", valign: "middle" }, text: "" } },
      { text: { text: "Hospitality feature selection  |  end-to-end flow", options: { x: 1.4, y: 5.25, w: 5, h: 0.3, fontSize: 10, color: C.text2, margin: 0, valign: "middle" } } },
    ],
    slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
  });
  return { pres, C };
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

// ----------------------------------------------------------------------------- builder context
function makeCtx(pres, C, pages) {
  const ctx = { pres, C, count: 0, pages, sectionNo: 0, cur: "Overview" };
  pres.addSection({ title: "Overview" });
  const sections = [];

  ctx.section = (title, sub, sectionTitle) => {
    ctx.sectionNo += 1;
    ctx.count += 1;
    ctx.pages[title] = ctx.count;
    pres.addSection({ title });
    ctx.cur = title;
    const s = pres.addSlide({ masterName: "SECTION", sectionTitle: title });
    s.addText(String(ctx.sectionNo).padStart(2, "0"), { x: 0.7, y: 1.0, w: 3, h: 0.9, fontSize: 54, bold: true, color: C.accent3, margin: 0, isTextBox: true, objectName: "Section number" });
    s.addText(title, { placeholder: "title" });
    s.addText(sub, { placeholder: "body" });
    return s;
  };

  ctx.slide = (title, notes, sectionTitle) => {
    ctx.count += 1;
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: ctx.cur });
    s.addText(title, { placeholder: "title" });
    [C.accent4, C.accent3, C.accent5, C.accent6].forEach((c, i) => s.addShape(pres.ShapeType.ellipse, { x: 0.5 + i * 0.2, y: 5.355, w: 0.12, h: 0.12, fill: { color: c }, line: { color: c, width: 0 }, objectName: "Paradigm dot" }));
    if (notes) s.addNotes(notes);
    return s;
  };

  // body text / bullets
  ctx.bullets = (s, items, o = {}) => {
    const size = o.size || 14;
    const runs = items.map((t, i) => {
      const last = i === items.length - 1;
      if (Array.isArray(t)) { // [boldPrefix, rest]
        return [
          { text: t[0], options: { bold: true, bullet: true, breakLine: false, paraSpaceAfter: o.gap ?? 6 } },
          { text: t[1], options: { breakLine: !last } },
        ];
      }
      return [{ text: t, options: { bullet: true, breakLine: !last, paraSpaceAfter: o.gap ?? 6 } }];
    }).flat();
    s.addText(runs, { x: o.x ?? X0, y: o.y ?? TOP, w: o.w ?? CW, h: o.h ?? 3.9, fontSize: size, color: o.color ?? C.text1, valign: "top", margin: 0, isTextBox: true, objectName: o.name || "Bullets" });
  };

  ctx.text = (s, t, o = {}) => s.addText(t, { x: o.x ?? X0, y: o.y ?? TOP, w: o.w ?? CW, h: o.h ?? 0.5, fontSize: o.size ?? 14, color: o.color ?? C.text1, bold: o.bold, italic: o.italic, align: o.align ?? "left", valign: o.valign ?? "top", margin: o.margin ?? 0, isTextBox: true, objectName: o.name || "Text", fit: o.fit, charSpacing: o.charSpacing });

  // card with title + body
  ctx.card = (s, o) => {
    const fill = o.fill ?? C.background2;
    s.addShape(pres.ShapeType.roundRect, { x: o.x, y: o.y, w: o.w, h: o.h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08, objectName: `${o.title} card` });
    let ty = o.y + 0.12;
    if (o.badge) {
      s.addShape(pres.ShapeType.ellipse, { x: o.x + 0.15, y: o.y + 0.14, w: 0.34, h: 0.34, fill: { color: o.badgeColor ?? C.accent2 }, line: { color: o.badgeColor ?? C.accent2, width: 0 }, objectName: "Badge" });
      s.addText(String(o.badge), { x: o.x + 0.15, y: o.y + 0.14, w: 0.34, h: 0.34, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
      s.addText(o.title, { x: o.x + 0.58, y: o.y + 0.1, w: o.w - 0.7, h: 0.42, fontSize: o.titleSize ?? 14, bold: true, color: C.accent1, valign: "middle", margin: 0, isTextBox: true, objectName: "Card title" });
      ty = o.y + 0.58;
    } else {
      s.addText(o.title, { x: o.x + 0.15, y: ty, w: o.w - 0.3, h: 0.32, fontSize: o.titleSize ?? 14, bold: true, color: o.titleColor ?? C.accent1, valign: "top", margin: 0, isTextBox: true, objectName: "Card title" });
      ty += 0.38;
    }
    if (o.body) {
      const arr = Array.isArray(o.body) ? o.body : [o.body];
      const runs = arr.map((t, i) => ({ text: t, options: { bullet: o.bullets ? true : false, breakLine: i < arr.length - 1, paraSpaceAfter: 3 } }));
      s.addText(runs, { x: o.x + 0.15, y: ty, w: o.w - 0.3, h: o.y + o.h - ty - 0.08, fontSize: o.size ?? 12, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "Card body" });
    }
  };

  // big number callout
  ctx.stat = (s, o) => {
    s.addShape(pres.ShapeType.roundRect, { x: o.x, y: o.y, w: o.w, h: o.h, fill: { color: o.fill ?? C.accent1 }, line: { color: o.fill ?? C.accent1, width: 0 }, rectRadius: 0.08, objectName: `${o.label} stat` });
    s.addText(o.value, { x: o.x + 0.1, y: o.y + 0.1, w: o.w - 0.2, h: o.h * 0.5, fontSize: o.vsize ?? 30, bold: true, color: o.vcolor ?? C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Stat value" });
    s.addText(o.label, { x: o.x + 0.1, y: o.y + o.h * 0.58, w: o.w - 0.2, h: o.h * 0.36, fontSize: o.lsize ?? 12, color: o.lcolor ?? C.background2, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: "Stat label" });
  };

  // table
  ctx.table = (s, head, rows, o = {}) => {
    const fs_ = o.size ?? 11;
    const hdr = head.map((h) => ({ text: h, options: { bold: true, color: C.background1, fill: { color: C.accent1 }, fontSize: fs_, valign: "middle", align: o.align?.[head.indexOf(h)] ?? "left" } }));
    const body = rows.map((r, ri) => r.map((c, ci) => {
      const cell = typeof c === "object" && c !== null && !Array.isArray(c) && c.text !== undefined ? c : { text: String(c) };
      return { text: cell.text, options: { fontSize: fs_, color: cell.color ?? C.text1, bold: cell.bold, fill: { color: cell.fill ?? (ri % 2 ? C.background2 : C.background1) }, valign: "middle", align: cell.align ?? o.align?.[ci] ?? "left" } };
    }));
    s.addTable([hdr, ...body], { x: o.x ?? X0, y: o.y ?? TOP, w: o.w ?? CW, colW: o.colW, rowH: [o.headH ?? Math.min(o.rowH ?? 0.3, 0.38), ...rows.map(() => o.rowH ?? 0.3)], border: { type: "solid", pt: 0.5, color: HEX.line }, margin: [0.03, 0.06, 0.03, 0.06], autoPage: false, objectName: o.name || "Table" });
  };

  // image fitted inside a box, with thin border
  ctx.image = (s, file, x, y, maxW, maxH, o = {}) => {
    const p = path.join(__dirname, "assets", file);
    const { w, h } = pngSize(p);
    const r = Math.min(maxW / w, maxH / h);
    const iw = w * r, ih = h * r;
    const ix = o.align === "left" ? x : x + (maxW - iw) / 2;
    s.addShape(pres.ShapeType.rect, { x: ix - 0.03, y: y - 0.03, w: iw + 0.06, h: ih + 0.06, fill: { color: C.background1 }, line: { color: HEX.line, width: 1 }, objectName: "Image frame" });
    s.addImage({ path: p, x: ix, y, w: iw, h: ih, altText: o.alt || "Screenshot", objectName: o.alt || "Screenshot" });
    return { x: ix, y, w: iw, h: ih };
  };

  // chart defaults
  ctx.chartBase = (o = {}) => ({
    catAxisLabelFrequency: 1, catAxisLabelFrequency: 1, catAxisLabelFrequency: 1, catAxisLabelFrequency: 1, catAxisLabelFrequency: 1, catAxisLabelFrequency: 1, catAxisLabelFontSize: 10, valAxisLabelFontSize: 10, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.slate, valAxisLabelColor: HEX.slate,
    dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.ink,
    valGridLine: { color: HEX.line, size: 0.5 }, catGridLine: { style: "none" },
    showTitle: !!o.title, title: o.title, titleFontSize: 12, titleColor: HEX.navy, titleFontFace: "+mn-lt",
    showLegend: !!o.legend, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt", legendColor: HEX.slate,
  });

  return ctx;
}

module.exports = { THEME, HEX, PARADIGM_HEX, W, H, X0, CW, TOP, newDeck, makeCtx, pngSize, pptxgen };
