# SAGE / FloodSafe: technical report (6 Dec 2026)

| File | What it is |
|---|---|
| `SAGE_Technical_Report.pdf` | Final report, 55 pages, A4, clickable table of contents, list of figures and list of tables |
| `SAGE_Technical_Report.docx` | Editable Word version (generated from the same source) |
| `SAGE_Technical_Report.md` | Source text (Markdown); edit this, then rebuild |
| `MISSING_EVIDENCE.md` | Evidence and results that do not exist yet |
| `figures/` | All 27 figures: original project images (confusion matrices, curves, contact sheets, SRS screenshots) plus charts drawn from project data |
| `evidence/` | Console output captured on 6 Dec 2026 (system, Python environment, dataset verification) |
| `model_comparison.csv`, `int8_comparison.csv` | Numbers behind the comparison charts |
| `tools/make_figures.py` | Regenerates the charts from `data/` and `runs/` |
| `tools/build_report.py` | Builds the PDF (pandoc + pdfLaTeX) and the DOCX |
| `build/` | Intermediate LaTeX files (`report.tex` is the full LaTeX source) |

Rebuild after editing:

```bash
cd ~/Desktop/SAGE
.venv/bin/python -I report/tools/make_figures.py   # only if data/ or runs/ changed
python3 report/tools/build_report.py
```

Write `Figure {{fig:id}}` / `Table {{tbl:id}}` in the Markdown to reference a figure or table; numbers are assigned automatically.
