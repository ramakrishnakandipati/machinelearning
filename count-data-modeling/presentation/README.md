# Presentation: Hospitality Count Forecasting, end to end

`Hospitality_Count_Forecasting_E2E_Presentation.pptx` (120 slides, 16:9)

| Section | Slides | Content |
|---|---|---|
| Title, table of contents, executive summary | 1-3 | Navigation and headline numbers |
| 1 Context and key terms | 4-8 | The three problems, why counts differ, domain terms |
| 2 End-to-end flow | 9-21 | High-level documentation: eight stages, architecture, GPU, repository, how to run |
| 3 All models | 22-31 | Eight models: how each works, strength, limit, per-use-case metrics and ranks |
| 4 Model comparison | 32-46 | Leaderboards, charts, coverage, calibration, CV, training cost, censoring, winners |
| 5 Flow and stage metrics | 47-65 | Stage metrics, six traced flows, every served model per flow, overall metrics |
| 6 Scenarios in Streamlit | 66-97 | A revenue manager's story told with app screenshots |
| 7 Conclusions | 98-102 | Takeaways, recommendations, limitations, next steps |
| 8 Appendix | 103-110 | Hyper-parameters, API example, formulas, tests, artifacts, issues fixed |
| 9 Glossary | 111-120 | Domain, modeling and evaluation terms; abbreviations |

Metrics are read from `../output/` (through `data.json`) and scenario values from the screenshots
(`assets/captions.json`). The narrative text is hand-written: re-read it after retraining, because rankings can change.

## Rebuild

```bash
# from count-data-modeling/, after training
python presentation/capture_scenarios.py   # starts API and UI, writes assets/ (ports 5000 and 8501 free)
python presentation/export_data.py         # writes data.json
cd presentation && npm install && npm run build
powershell -File render_slides.ps1         # optional: render slides to render/ for visual checks (needs PowerPoint)
```
