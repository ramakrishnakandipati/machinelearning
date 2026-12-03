// Build the deck. Two passes: the first records section page numbers for the table of contents.
const path = require("path");
const { newDeck, makeCtx } = require("./lib");
const part1 = require("./part1");
const part2 = require("./part2");
const part3 = require("./part3");

function build(pages) {
  const pres = newDeck();
  const ctx = makeCtx(pres, pages);
  part1(ctx);
  part2(ctx);
  part3(ctx);
  return { pres, ctx };
}

const first = build({});
const { pres, ctx } = build(first.ctx.pages);
const out = path.join(__dirname, "Hospitality_Count_Forecasting_E2E_Presentation.pptx");
pres.writeFile({ fileName: out }).then(() => {
  console.log(`${ctx.count} slides -> ${out}`);
  console.log(JSON.stringify(ctx.pages));
});
