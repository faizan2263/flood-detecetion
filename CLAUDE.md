# FloodSafe – Final Year Project: handoff context

This file is the full context from an earlier Claude chat. Save it as `CLAUDE.md`
in the root of the FYP folder on the GPU computer (`~/Desktop/SAGE`); Claude Code
loads it automatically when a session starts in that folder.

## The project
- **FloodSafe**: an image classifier that tells **flood** vs **non-flood** photos.
- The user's goal: train the model on the collected images and finish everything
  promised in the **project proposal / scope document** and the **title defense slides**.
  These documents are in the project folder (or on the laptop – copy them over).
  **Read them first** and check every deliverable in the scope against what exists.
  (The earlier chat did not have the documents' text available, so the scope is not
  summarised here.)

## Machines
- **Laptop (Windows, CPU only)** – the original work:
  `D:\Study Material\7th Semester\FYP\FloodSafe`. Holds the original dataset zips,
  the proposal, the slides, the scripts written so far and `data\splits.csv`.
- **GPU computer (Pop!_OS Linux)** – where work continues: `~/Desktop/SAGE`.
  Python virtual env: `~/Desktop/SAGE/.venv` (`source .venv/bin/activate`).
  Use Linux/bash commands here, not PowerShell.
- The laptop files (zips, scripts, proposal, slides) still need to be copied to
  `~/Desktop/SAGE` if that has not been done yet.

## What was done on the laptop
1. Installed CPU PyTorch, torchvision and ONNX tools.
2. Downloaded the **Flood10k** dataset and verified its checksum.
3. Data preparation over three sources:
   - `s0_archive` – flood: 9296
   - `s1_floodimageda` (FloodImageDataset) – flood: 809
   - `s2_flood10k` – flood: 5093, non_flood: 5227
   - Kept 15,483 images; 4,937 exact duplicates removed; 4 flood/non-flood label
     conflicts removed; 1 unreadable (`Flood10k/normal/DFetiiNXcAAi-xT.jpg`, too small).
   - Near-duplicate grouping (12,425 groups, largest 1,111) was used so that
     near-duplicates stay in the same split (prevents train/test leakage).
   - Split (stratified): train 11,059 (2,946 non-flood / 8,113 flood),
     val 2,211 (589 / 1,622), test 2,213 (590 / 1,623). About 73% flood – imbalanced.
   - Output: `data\splits.csv`, images in `data\processed\<class>\<source>__<name>`.
4. Training of **two MobileNetV3 models** (plan: train → evaluate on test → export
   to ONNX) **crashed at the start**:
   `FileNotFoundError: data\processed\non_flood\s2_flood10k__image30.jpg`
   → `splits.csv` lists files that are not in `data/processed/`.
   **Must fix**: check every path in splits.csv exists, find why some are missing
   (filename/extension mismatch, partial overwrite by a second prep run, or a
   dedup step deleting files after the CSV was built), fix the prep script, re-run.

## Work on the GPU computer so far
- Kaggle API token saved in `~/.kaggle/access_token` (new `KGAT_` token type; needs
  an up-to-date `kaggle` package). **The token was pasted into the chat, so it should
  be revoked on kaggle.com and replaced after the downloads.** Never write it into
  project files.
- `download_datasets.py` (below) was given to the user to run in `~/Desktop/SAGE`.
  Its results (image counts per dataset) have **not been checked yet** – run it again
  (it skips finished datasets) and read the summary.
- PyTorch GPU check still to do: `nvidia-smi`, then
  `pip install torch torchvision` and
  `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.

## Datasets to combine
| Dataset | Source | Use |
|---|---|---|
| archive, FloodImageDataset, Flood10k | laptop zips (already used) | flood + non-flood |
| hhrclemson/flooding-image-dataset | Kaggle | flood / non-flood |
| saurabhshahane/roadway-flooding-image-dataset | Kaggle | flooded roads (slug not verified) |
| puneet6060/intel-image-classification | Kaggle | **non-flood** scenes (street, buildings, sea…) to fix the imbalance |
| TheNetherWatcher/DisasterClassification | Hugging Face dataset | use **only the flood class**; do NOT label other disasters as non-flood (smoke/rubble look like floods); may be stored as .parquet |
| prithivMLmods/Flood-Image-Detection, adipawar1234/Flood-Image-Detection | Hugging Face **models** | not training data – evaluate them on our test set as a baseline for the report |
| FloodNet | downloaded by hand in the browser | the zip is **incomplete/corrupt** (large file, download cut off) |

### FloodNet – open questions
- Re-download with resume (`wget -c` for Dropbox with `?dl=1`, or `gdown --continue`
  for Google Drive), or rescue the partial zip:
  `zip -FF FloodNet.zip --out FloodNet_fixed.zip && unzip FloodNet_fixed.zip -d datasets/raw/floodnet`.
- FloodNet is **aerial drone** imagery. Include it only if the scope covers drone/aerial
  images; if users upload ground-level phone photos, skip it or use only a small part.
  Decide this from the scope document / ask the user.

## Next steps
1. Read the proposal, scope document and slides; list the required deliverables
   (model, accuracy targets, app/API, report items, etc.).
2. Confirm everything is in `~/Desktop/SAGE`: laptop zips, scripts, documents, new downloads.
3. Check GPU + CUDA PyTorch.
4. Rewrite/fix the prep script for all sources: unpack zips/parquet, map each source's
   labels to flood / non_flood, drop unreadable/tiny images, exact + near-duplicate
   removal, group-aware stratified train/val/test split, and **verify every path in
   splits.csv exists** before training.
5. Train the MobileNetV3 models on the GPU (handle class imbalance: class weights or
   balanced sampling), evaluate on the test set (accuracy, precision, recall, F1,
   confusion matrix; recall on flood matters most), compare against the two HF models,
   export to ONNX, and check the ONNX output matches PyTorch.
6. Build whatever else the scope requires (e.g. app/API integration) and produce
   figures/tables for the final report.

## download_datasets.py
```python
"""
FloodSafe - download extra datasets onto the GPU computer.

Run from inside the FloodSafe folder:
    pip install --upgrade kaggle huggingface_hub
    python download_datasets.py

Kaggle needs an API token saved in  ~/.kaggle/access_token  (chmod 600)
(or in the KAGGLE_API_TOKEN environment variable).
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "datasets" / "raw"      # images used for training
MODELS = ROOT / "reference_models"   # other people's trained models (for comparison only)

KAGGLE = [
    ("hhrclemson/flooding-image-dataset", "flood / non-flood street & area photos"),
    ("saurabhshahane/roadway-flooding-image-dataset", "flooded roads"),
    ("puneet6060/intel-image-classification", "NON-flood scenes"),
]

HF_MODELS = [
    "TheNetherWatcher/DisasterClassification",   # dataset
    "prithivMLmods/Flood-Image-Detection",       # model
    "adipawar1234/Flood-Image-Detection",        # model
]


def kaggle_download(slug):
    out = RAW / slug.replace("/", "__")
    if out.exists() and any(out.iterdir()):
        print(f"  already downloaded -> {out}")
        return True
    out.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("kaggle")
    base = [exe] if exe else [sys.executable, "-c", "from kaggle.cli import main; main()"]
    r = subprocess.run(base + ["datasets", "download", "-d", slug, "-p", str(out), "--unzip"])
    if r.returncode != 0:
        shutil.rmtree(out, ignore_errors=True)
        return False
    return True


def hf_download(repo):
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    for repo_type, base in (("dataset", RAW), ("model", MODELS)):
        try:
            api.repo_info(repo, repo_type=repo_type)
        except Exception:
            continue
        out = base / ("hf__" + repo.replace("/", "__"))
        snapshot_download(repo, repo_type=repo_type, local_dir=out)
        print(f"  {repo_type} repo -> {out}")
        return True
    return False


def count_images(folder):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    n = sum(1 for p in folder.rglob("*") if p.suffix.lower() in exts)
    if n == 0 and any(folder.rglob("*.parquet")):
        print(f"  note: {folder.name} is stored as .parquet; the prep script must extract it")
    return n


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    failed = []
    for slug, why in KAGGLE:
        print(f"\n[Kaggle] {slug}  ({why})")
        if not kaggle_download(slug):
            failed.append(slug)
    for repo in HF_MODELS:
        print(f"\n[Hugging Face] {repo}")
        try:
            if not hf_download(repo):
                failed.append(repo)
        except Exception as e:
            print(f"  error: {e}")
            failed.append(repo)
    print("\n===== Summary =====")
    for d in sorted(RAW.iterdir()):
        if d.is_dir():
            print(f"  {d.name:55s} {count_images(d):7d} images")
    for d in sorted(MODELS.iterdir()):
        if d.is_dir():
            files = [p.name for p in d.rglob("*") if p.is_file()][:6]
            print(f"  [model] {d.name:47s} {files}")
    if failed:
        print("\nFAILED:")
        for f in failed:
            print("  -", f)


if __name__ == "__main__":
    main()
```

## Status on the GPU computer (checked 2026-11-28)
- GPU: RTX 4090 24 GB, driver 570 / CUDA 12.8. **The PC is shared** – another user's
  python job may hold ~4–5 GB VRAM; keep batch sizes modest and check `nvidia-smi`.
- PyTorch: `torch 2.11.0+cu128` in `.venv`. The default PyPI wheel needs a newer driver –
  always install from `--index-url https://download.pytorch.org/whl/cu128`.
  Also installed: six (kaggle needed it), pyarrow, pandas, pillow.
- Disk is ~96% full (~32 GB free). Avoid unpacking the 12 GB zip in full copies; resize on extract.
- What is on disk:
  - `datasets/archive.zip` (12 GB) = **hhrclemson/flooding-image-dataset** = laptop's `s0_archive`
    (9,296 flood photos + some annotation JSONs). Flood only.
  - `datasets/archive(1).zip` = **saurabhshahane/roadway-flooding-image-dataset**
    (441 images + 441 segmentation-mask PNGs in `Dataset/labels` – masks are not training images).
  - `datasets/raw/puneet6060__intel-image-classification` – 17,034 labelled non-flood scenes
    (seg_train + seg_test; buildings/forest/glacier/mountain/sea/street). Images are 150×150 –
    cap how many are used and resize all sources the same way to avoid a resolution shortcut.
    Ignore `seg_pred` (unlabelled).
  - `datasets/raw/hf__TheNetherWatcher__DisasterClassification/data/*.parquet` – labels are
    **0 = flooded, 1 = non-flooded** (not multi-disaster): train 609/1309, val 69/145, test 170/364.
    `DisasterClassification/` in the root is a duplicate git clone of the same data.
  - `reference_models/`: the two HF models are **byte-identical** SigLIP classifiers
    (labels 0 Flooded Scene / 1 Non Flooded), **trained on DisasterClassification**. Evaluate them
    only on test images that do not come from DisasterClassification's train split, or the
    baseline is inflated. Report them as one baseline.
- Still missing (must come from the laptop): proposal/scope doc, title defense slides,
  Flood10k zip, FloodImageDataset zip, old prep/training scripts, `splits.csv`. FloodNet zip not here either.

## Scope summary (from the Scope Document v1.2 and Title Defense slides, read 2026-11-28)
Project name: **SAGE – Secure AI-based Guardian for Edge flood monitoring** (GIKI, BS Cyber Security).
Team: Faizan Ali (Raspberry Pi, camera, LoRa, image capture, model deployment, security features),
Mujeeb U Rehman (dataset, training, optimisation, evaluation, security features),
M. Abdullah Khan Mahsud (cybersecurity, auth, secure comms, integrity, threat modelling, integration).
Context: fixed cameras at flood-prone sites (rivers, roads, urban; northern Pakistan, mountains,
weak internet). A redundant visual check alongside existing gauges, not flood prediction.

ML deliverables:
- Flood / non-flood classifier with a confidence score, using CNN transfer learning. **Benchmark several
  lightweight models** (MobileNet, EfficientNet, ResNet, …) and pick by accuracy, size, inference
  time, memory and Pi compatibility. Optimise for Raspberry Pi (e.g. ONNX/TFLite, INT8 quantisation).
- Evaluation: accuracy, precision, recall, F1, confusion matrix, **false-positive rate and false-negative rate**;
  **pick the alert threshold experimentally**; analyse false alerts, missed detections and failure cases.
- Dataset should cover flooded and non-flooded rivers, roads and urban scenes, with varied water levels,
  weather, lighting and viewpoints. Train/val/test split plus augmentation.
- **Out of scope: satellite and drone imagery → do not use FloodNet** (aerial).
  Object-level water segmentation is an optional extension (the roadway masks could support it).
- Edge metrics on the Pi: inference time, CPU, RAM, storage, power where measurable.

System deliverables (beyond ML): Pi camera capture loop → preprocess → inference → sign/secure → send;
LoRa short message (e.g. `CAM01 | FLOOD | 94% | 12:30`, no images over LoRa) to gateway → backend;
backend + API (device auth via keys/tokens/certs, TLS, message integrity with MAC/signature,
replay protection, rate limiting); web dashboard with RBAC (Admin / Operator / Viewer),
status, confidence, history, images, device status, security events, alerts above threshold;
security logging; anomaly detection (e.g. request-rate spikes); threat model plus controlled lab
attack tests (unauthorised access, MITM, replay, tampering, DoS); system metrics (alert latency,
LoRa reliability, availability).

## Combined dataset (built 2026-11-28 with scripts/prepare_dataset.py)
- Run: `.venv/bin/python -I scripts/prepare_dataset.py` (about 30 s on 24 workers; always rebuilds from scratch).
  Outputs: `data/processed/<label>/*.jpg` (longest side 512), `data/splits.csv` (kept images),
  `data/catalog.csv` (every candidate with its drop reason), `data/prep_report.json`, and `data/review/`
  (contact sheets plus label_conflicts.csv). The script ends by checking that every splits.csv path exists.
- `datasets/Flood10k.zip` downloaded from Mendeley Data 4sgcd7zdsp v1 (CC BY-NC 4.0, SHA-256 verified).
  FloodImageDataset (laptop `s1`) was not found; not used.
- Result: 39,856 candidates → 31,488 kept (flood 9,729 / non-flood 21,759).
  Dropped: 4,298 exact duplicates and 3,723 near duplicates (pHash ≤ 4, mirror-aware), 36 with conflicting
  labels, plus 167 extreme aspect ratios, 36 too small, 99 svg/gif files and 9 flat graphics.
  Split (group-aware, stratified by label × source): train 22,128 / val 4,606 / test 4,754.
- Overlaps found: FloodIMG (`archive.zip`) contains 2,284 byte-identical copies of itself plus PNG versions of its JPGs;
  the roadway set is already inside FloodIMG; Flood10k's flood class reuses FloodIMG images.
- **DisasterClassification leaks between its own splits: 455 of its 534 test images have a copy in its train
  split**, so the reference SigLIP model's 95.6% is inflated. Our split forces any picture with a copy in
  DisasterClassification train or val into our train or val (column `ref_seen`); **our test set has 0 ref_seen
  images**, so the baseline comparison on it is fair.
- Label-quality findings from the contact sheets (data/review):
  - Flood10k `normal` and DisasterClassification `non-flooded` are mostly social-media noise (memes, screenshots,
    products, faces, tweets, radar maps), not outdoor scenes. They are correct non-flood images but easy negatives.
  - The flood class contains some non-photos (job adverts, "Pray for Chennai" graphics, flood maps).
  - FloodIMG contains USGS river-webcam frames, some showing normal flow but labelled flood.
  - **Gap: almost no normal-river, lake or wet-road negatives**, which are what a river-site camera mostly sees.
  - Intel (16.9k, 150 px) is about 78% of non-flood: down-weight it in training.

## Dataset v2 – CLIP cleaning + Places365 negatives (2026-11-28) – supersedes the numbers above
Pipeline (run in this order after any source change):
1. `.venv/bin/python -I scripts/fetch_places365.py` – Places365 subset from HF `ljnlonoljpiljm/places365-256px`
   (range reads only): 1,000 each of river, creek, canal/natural, canal/urban, lake/natural, pond, dam, bridge,
   harbor, boathouse, waterfall, coast; 400 each of street, highway, alley, crosswalk, residential neighborhood,
   village, valley, bazaar/outdoor → `datasets/raw/places365_subset` (15,200, non-flood, research licence).
   marsh/swamp/lagoon/fishpond deliberately excluded (standing water looks like flood).
2. `prepare_dataset.py` (pass 1, no CLIP scores yet) → `clip_audit.py` (CLIP ViT-L/14 in `models/`, about 90 s on GPU;
   writes `data/clip_scores.csv` + `data/clip_embeddings.npy`) → `prepare_dataset.py` again (pass 2 applies CLIP).
   If new images are added, re-run clip_audit then prepare again (unscored images are kept, and the count is reported).
- CLIP rules: non-photo prob ≥0.5 (social sources Flood10k / DisasterClassification) or ≥0.8 (curated photo
  sources) → drop; flood label with CLIP flood score <0.10, or non-flood with >0.95 → `suspect_label`, held out;
  CLIP cosine ≥0.95 → same scene, kept in one split (stops webcam series leaking across splits).
- **Manual review**: open `data/review/label_review.html` in a browser (Chrome/Firefox, from disk), click
  Flood / Not flood / Junk, then "Download decisions CSV" and save it as `data/label_overrides_<name>.csv`.
  prepare_dataset reads every `data/label_overrides*.csv` (keyed by sha256), and manual decisions override all automatic rules.
- Result v2: 55,056 candidates → **42,863 kept** (flood 9,405 / non-flood 33,458); train 30,310 / val 6,237 / test 6,316.
  Dropped: 4,303 exact + 3,734 near duplicates, 3,332 non-photos, 477 held for review, 36 label conflicts, 311 other.
  Test set still has 0 `ref_seen` images.
- Known remaining issues: non-flood:flood ≈ 3.6:1 → use class weights / balanced sampling; Intel is 150 px →
  cap or down-weight it; CLIP flood scores are unreliable on car pictures (the "cars in flood water" prompt);
  the 477 held images include real floods found in Places/Intel/Flood10k-normal and normal-flow webcam frames in FloodIMG.

## Dataset v3 – four more sources (2026-11-28) – supersedes the v2 numbers
New sources (all wired into prepare_dataset.py):
- `s6_atlantis` – ATLANTIS (GitHub smhassanerfani/atlantis, `datasets/raw/atlantis/atlantis`). Label from the mask:
  ≥2% pixels of class 17 (flood) → flood, else non-flood; marsh/wetland/mangrove skipped; "flood" folder images
  without flood pixels skipped. Kept 161 flood / 4,602 non-flood (rivers, canals, rapids, puddles, dams, coasts).
- `s7_euflood` – European Flood 2013 (cvjena/eu-flood-dataset annotations + archive.org 512 px zip
  `datasets/eu_flood_2013_small.zip`). relevance/flooding.txt → flood, irrelevant.txt → non-flood, pollution skipped.
  **FloodIMG already contains these photos** (each EU flood image maps one-to-one onto a FloodIMG file), so they dedupe away;
  EU Flood is listed in `TRUSTED`, so its hydrologist labels win label conflicts (12 FloodIMG copies relabelled non-flood).
- `s8_riwa` – RIWA river water segmentation (Kaggle franzwagner, CC BY-NC 4.0): 1,541 normal rivers.
- `s9_weather` – Weather dataset (Kaggle jehanbhathena, CC0): 6,243 rain/fog/snow/hail/lightning/sandstorm/…;
  exempt from the CLIP non-photo filter (CLIP calls hail/lightning photos "weather radar maps"; checked by eye).
Rebuild order when CLIP scores must be refreshed: delete data/clip_scores.csv + clip_embeddings.npy →
prepare → clip_audit → prepare. (Pass 1 must run without scores, so that every candidate gets scored.)
Result v3: 71,841 candidates → **55,679 kept** (flood 9,562 / non-flood 46,117);
train 39,328 / val 8,135 / test 8,216; 691 held for review (label_review.html); test has 0 ref_seen.
Disk after v3: ~23 GB free. `datasets/raw/atlantis/adk` (dev-kit copy of the images) is not used and could be deleted.

## Dataset v4 – extra flood sources (2026-11-28) – supersedes the v3 numbers
New sources in prepare_dataset.py:
- `s10_floodimgds` Kaggle kabeer2004 (809 flood; about half are FloodIMG/roadway copies) → 354 kept.
- `s11_fixedcam` Kaggle shrimantasatpati/flooded: 3 fixed cameras on a concrete river channel (SESC2/SHOP/SHOP2,
  2019–20, day/night/glare/high water). Water stayed inside the channel in every inspected frame → **non-flood** hard negatives
  closest to the Pi camera view; 303 kept after time-lapse near-dups were removed.
- `s12_cdd` Kaggle varpit94 CDD Water_Disaster → flood (803 kept).
- `s13_disaster4` Kaggle alex1994 flood folder: **all copies of FloodIMG** → 0 kept (other classes deleted on download).
- `s14_medic` MEDIC (Zenodo 6625120, CC BY 4.0; crisisnlp.qcri.org no longer resolves): Mouzannar `flood` folder
  (labelled; same images as CDD) + AIDR events kerala_flood_2018 and chennai_flood (weak) → 956 kept, mostly South Asian floods.
  Streamed from the archives keeping only flood folders: `datasets/raw/medic`.
- `s15_crisismmd` HF QCRI/CrisisMMD (CC BY-NC-SA), events srilanka_floods + hurricane_harvey, images marked
  "informative" (weak) → 904 kept.
- Rejected: rahultp97 Louisiana (satellite, deleted), roham1 and dhawalsrivastava2583 (FloodIMG re-uploads),
  rupakroy (same as alex1994), drone/SAR sets.
Weak labels: `weak=True` items stay flood only if CLIP flood_score ≥ `WEAK_FLOOD_MIN` = 0.7 (checked by eye:
≥0.7 is ~90% floods, 0.5–0.7 is mostly donations/politicians/wind damage). Others → `weak_unconfirmed` (not relabelled).
CLIP prompts were improved (clip_audit.py NORMAL list now includes people indoors, group photos, portraits, donations,
storm debris without water, newspapers, soldiers on dry ground, cars on dry roads), because disaster images otherwise score as "flood".
Result v4: 80,559 candidates → **58,924 kept: flood 12,269 / non-flood 46,655 (3.8:1)**;
train 41,600 / val 8,623 / test 8,701; 770 held for review; test has 0 ref_seen. Disk ~19 GB free.

## Plan extension – water-level / rising-water early warning (agreed 2026-11-29, do AFTER the binary model)
Why: the binary classifier only detects flooding that is already visible (high-but-contained water is labelled
non-flood on purpose). Flood prediction stays out of scope (scope §6.10); this adds early warning from the
rise of water at a fixed camera, matching the scope's optional "water detection" extension.
Three-stage alert: NORMAL (level steady) → WARNING (water area/level in the ROI rising fast or near the bank) →
FLOOD (binary model confirms visible flooding over several consecutive frames).
Water-mask data already on disk (checked 2026-11-29):
- RIWA `datasets/raw/franzwagner__riwa/riwa_v2/{,validation/,test/}masks` – 1,142 / 167 / 323 river masks.
- ATLANTIS `datasets/raw/atlantis/atlantis/masks/{train,val,test}` – per-pixel water classes (rivers, canals, flood=17, …).
- Fixed cameras `datasets/raw/shrimantasatpati__flooded/Flooded/{train,test}` – 968 labelme `River` polygons
  with timestamps in the file names (SESC2/SHOP/SHOP2, 2019–20) → use as the water-level time-series test.
- Roadway set `datasets/archive(1).zip` Dataset/labels – 441 flood-water masks on roads.
Steps: (1) train a small water-segmentation model (e.g. LR-ASPP MobileNetV3 or a light U-Net, 256 px, INT8 for the Pi);
(2) per camera, a fixed region of interest (ROI) and a "bank line" are set at install time; water fraction per frame → smoothed series;
(3) WARNING on rate of rise (e.g. +X% ROI area in 30 min) or on the bank line being crossed, thresholds chosen on the fixed-cam series;
(4) LoRa message gets a level field, e.g. `CAM01 | WARN | level 62% ↑ | 12:30`; (5) report: mIoU, warning lead time
before the FLOOD state, false warnings per day. Upstream camera placement adds warning time as well (travel time to the villages downstream).

## Binary classifier: trained and benchmarked (5-6 Dec 2026)
- `scripts/train_classifier.py --arch <a>` (15 epochs, balanced sampler, thresholds chosen on val, test once, ONNX export) → `runs/<a>/`.
  Test results at the max-F1 threshold: MobileNetV3-Small F1 0.884, MobileNetV3-Large 0.895, **EfficientNet-B0 0.914 (best; FPR 4.2% at 95% recall)**,
  ResNet-18 0.897. About 5-7 min per model on the 4090. All four ONNX checks passed.
- `scripts/quantize_int8.py --run <a> --method percentile [--keep-depthwise-float]` → `runs/<a>/int8_<method>/`. Post-training INT8 is
  lossless for ResNet-18 (99.5% agreement, 10.8 MB, 2.7x faster on CPU), worse for EfficientNet-B0 (F1 0.86) and MobileNetV3-Large (0.87),
  and breaks MobileNetV3-Small (AUC 0.70). Entropy gave results identical to MinMax (not verified as applied).
- Full report: `report/SAGE_Technical_Report.pdf` (source `.md`, build with `python3 report/tools/build_report.py`).
- Still open: SigLIP baseline on our test set, Pi 3 benchmarks, review of the 770 held-back images, seed repeats, QAT/TFLite, final threshold decision.
