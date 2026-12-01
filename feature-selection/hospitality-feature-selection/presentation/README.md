# Presentation: Hospitality Feature Selection, end to end

`Hospitality_Feature_Selection_E2E_Presentation.pptx` (91 slides, 16:9)

| Section | Slides | Content |
|---|---|---|
| Title, TOC, executive summary | 1-3 | Navigation and headline numbers |
| 1 Context and key terms | 4-7 | Business problem, platform, key domain terms |
| 2 End-to-end flow | 8-20 | High-level documentation: six stages, data, traps, leakage control, paradigms, metrics, API, UI, GPU, repo map, how to run |
| 3 All models | 21-27 | All 19 models: how each works, strengths, limits, AUC |
| 4 Model comparison | 28-37 | Scorecards, rankings, paradigm averages, traps vs signal, runtime, winners, Pareto, agreement |
| 5 Flow and stage metrics | 38-53 | Metrics at every stage per paradigm, funnel deep dive, overall flow metrics, example bookings |
| 6 Scenarios in Streamlit | 54-69 | Story told with the app's screenshots (14 scenario slides) |
| 7 Conclusions | 70-73 | Takeaways, recommendations, limitations, next steps |
| 8 Appendix | 74-80 | Hyper-parameters, API example, tests, artifacts, formulas |
| 9 Glossary | 81-91 | Domain, ML and feature-selection terms; abbreviations |

All numbers are read from `../output/artifacts/` (via `data.json`), so the deck matches the benchmark.

## Rebuild

```bash
# from hospitality-feature-selection/
python presentation/export_data.py        # exports data.json and crops screenshots into assets/
cd presentation
npm install                               # pptxgenjs
NODE_PATH=$(pwd)/node_modules node build_deck.js
```

`build_deck.js` applies the theme with the `apply_theme.js` helper of the pptx skill; adjust its path if it moves.
`render_slides.ps1` renders every slide to PNG with PowerPoint (Windows) for visual QA.
