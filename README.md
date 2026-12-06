# SAGE / FloodSafe: Secure AI-based Guardian for Edge flood monitoring

Final-year project, GIKI, BS Cyber Security (2023-2027).
A flood / non-flood image classifier for low-cost edge cameras (Raspberry Pi), as part of a secure
camera-based flood-monitoring system.

**Full technical report:** [`report/SAGE_Technical_Report.pdf`](report/SAGE_Technical_Report.pdf)
(editable: [`.docx`](report/SAGE_Technical_Report.docx), source: [`.md`](report/SAGE_Technical_Report.md)).

## Status (6 Dec 2026)

| Part | Status |
|---|---|
| Combined dataset (58,924 images from 15 public sources, de-duplicated, CLIP-cleaned, leak-free split) | done |
| Four classifiers trained and benchmarked (MobileNetV3-Small/Large, EfficientNet-B0, ResNet-18) | done |
| ONNX export (verified against PyTorch) and INT8 quantisation study | done |
| Raspberry Pi deployment, LoRa link, backend, dashboard, security features | designed, not built yet |

Best model: **EfficientNet-B0**, test accuracy 96.3%, F1 0.914; 4.2% false-positive rate at 95% flood recall.
INT8: lossless for ResNet-18 (10.8 MB), lossy for EfficientNet-B0 / MobileNetV3. Details in the report.

## Repository contents

| Path | Contents |
|---|---|
| `scripts/` | `fetch_places365.py`, `prepare_dataset.py`, `clip_audit.py`, `train_classifier.py`, `quantize_int8.py` |
| `data/` | `splits.csv` (image list with labels and splits), `catalog.csv` (every candidate image and why it was kept or dropped), `clip_scores.csv`, `prep_report.json` |
| `runs/<model>/` | training logs, per-epoch history, test metrics and predictions, thresholds, confusion matrix and curves, `model.onnx`, `int8_*/model_int8.onnx` |
| `report/` | technical report (PDF / DOCX / Markdown), figures, evidence, build tools |
| `CLAUDE.md` | running project notes |

**Not included:** the dataset images and raw downloads (about 23 GB; third-party licences) and the PyTorch checkpoints.
`prepare_dataset.py` rebuilds the dataset from the original sources listed in the report (Chapter 10).

## Reproduce

```bash
python -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install onnx onnxruntime onnxscript scikit-learn matplotlib pandas pyarrow pillow transformers huggingface_hub kaggle six
.venv/bin/python -I scripts/fetch_places365.py
.venv/bin/python -I scripts/prepare_dataset.py && .venv/bin/python -I scripts/clip_audit.py && .venv/bin/python -I scripts/prepare_dataset.py
.venv/bin/python -I scripts/train_classifier.py --arch efficientnet_b0
.venv/bin/python -I scripts/quantize_int8.py --run resnet18 --method percentile
```

Team: Mujeeb U Rehman, M. Abdullah Khan Mahsud, Faizan Ali. Supervisor: Dr. Muhammad Salman; co-supervisor: Dr. Muhammad Salman Saeed.
