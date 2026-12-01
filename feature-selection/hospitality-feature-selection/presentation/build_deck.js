// Builds Hospitality_Feature_Selection_E2E_Presentation.pptx
// Usage: node build_deck.js
const path = require("path");
const { newDeck, makeCtx, THEME } = require("./lib");
const part1 = require("./part1");
const part2 = require("./part2");
const part3 = require("./part3");
const { applyTheme } = require("C:/Users/RamaKrishna/.claude/skills/synced/c4087e75-6e8c-4493-8472-1adcd2a2603e_2c02675d-fb05-4126-b416-349c05b8005e/pptx/scripts/apply_theme.js");

function build(pages) {
  const { pres, C } = newDeck();
  const ctx = makeCtx(pres, C, pages);
  part1(ctx);
  part2(ctx);
  part3(ctx);
  return { pres, ctx };
}

(async () => {
  const pages = {};
  build(pages);                       // pass 1: collect section start slides for the table of contents
  const { pres, ctx } = build(pages); // pass 2: real build with page numbers
  const out = path.join(__dirname, "Hospitality_Feature_Selection_E2E_Presentation.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log(`wrote ${out} with ${ctx.count} slides`);
  console.log(JSON.stringify(pages));
})().catch((e) => { console.error(e); process.exit(1); });
