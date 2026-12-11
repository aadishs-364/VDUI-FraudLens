# Submission bundle

- `VDUI_FraudLens_Final_Presentation.pptx`: final deck (24 slides). Member extracts are the four `*_2_Slides_Corrected.pptx` files.
- `VDUI_Demo_Script.pdf`: who says what in the live demo.
- `Model_Benchmark_Explained.pdf` and `MODEL_BENCHMARK.md`: the final model's measured results.
- `paper/`: IEEE draft (`main.tex`, `references.bib`, compiled `main.pdf`).

The application defaults to XGBoost with recipient amount history (paysim-history-v2). Every model number in this folder is read from
`cloud/cache/history_benchmark.json` and `cloud/cache/experiments.json`; data labels were not changed.
Rebuild with `python build_corrected_deliverables.py` and `python build_corrected_paper.py`.
Older copies in Downloads should not be submitted as current results.
