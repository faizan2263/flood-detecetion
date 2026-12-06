---
title: "SAGE / FloodSafe: Technical Implementation Report"
subtitle: "Dataset construction, flood / non-flood classifier training, evaluation, ONNX export and INT8 quantisation"
author: "Mujeeb U Rehman (2023558), M. Abdullah Khan Mahsud (2023346), Faizan Ali (2023192)"
date: "6 December 2026"
---

# Introduction

## About this report

This report documents, in chronological order, all technical work carried out so far on the final-year project **SAGE: Secure AI-based Guardian for Edge flood monitoring** (working name *FloodSafe*), Faculty of Computer Science and Engineering, GIKI, BS Cyber Security 2023-2027. Supervisor: Dr. Muhammad Salman; co-supervisor: Dr. Muhammad Salman Saeed.

The report was written on 6 December 2026 from the evidence on the project computer:

* the project folder `~/Desktop/SAGE` (scripts, data files, logs, result files and figures);
* the Scope Document v1.2 and the Title Defense slides;
* the saved transcripts of the three Claude Code working sessions held on 28-29 November, 5 December and 6 December 2026, which record the commands that were run, their output and the errors that occurred;
* console output captured again on 6 December 2026 specifically for this report (Appendix C).

**Evidence rules.** No result, command or screenshot in this report was invented. Every number is taken from a log or result file named in the text. Where a command is shown that was not saved verbatim, it is marked as *reconstructed*. Work that was planned but has not been done is marked **Not done**, and claims that could not be checked are marked **Not verified**. Section 9.4 and the separate file `MISSING_EVIDENCE.md` list the evidence that is missing. The most important gap: **no terminal screenshots were taken during the work.** Terminal evidence is therefore given as verbatim log excerpts and re-captured console output, not as screen images.

## Project background

Floods are among the most destructive natural hazards in Pakistan, particularly in the northern mountain valleys, where flash floods move quickly and internet connectivity is weak. Conventional monitoring relies on water-level gauges, manual observation and central infrastructure. The SAGE scope document proposes a low-cost, *secure* camera-based monitoring node. The node is meant to complement existing gauges with a visual check; it is not meant to predict floods.

## Problem statement

The scope document (Section 2) defines two linked problems:

1. **Automated visual flood detection.** Watching camera images manually all the time is impractical, so a machine-learning model must classify each image as *flood* or *non-flood*.
2. **Security of the monitoring infrastructure.** The system contains cameras, Raspberry Pi nodes, LoRa radio links, a backend, a database and a dashboard. An attacker who forges `FLOOD = YES` causes false emergency responses; one who changes it to `FLOOD = NO` suppresses a real warning. The system therefore needs authentication, integrity protection, replay protection, access control, logging and anomaly detection.

## Motivation

* Fixed cameras at rivers, roads and settlements can provide visual confirmation where gauges are sparse.
* Running the model *on the device* (edge computing) means only short status messages need to be sent. That fits LoRa, a long-range, very low-bandwidth radio link that cannot carry images.
* A forged or suppressed flood alert can cost lives, so the integrity of each alert is a safety requirement, not an optional feature.

## Objectives (from the Scope Document v1.2)

| # | Objective | Status on 6 Dec 2026 |
|---|---|---|
| O1 | Collect a flood / non-flood image dataset covering rivers, roads and urban scenes in varied water level, weather, lighting and viewpoint; train/validation/test split and augmentation | **Done** (Sections 3.4-3.8) |
| O2 | Train CNN transfer-learning classifiers and benchmark several lightweight models (MobileNet, EfficientNet, ResNet) by accuracy, size, inference time and memory | **Done** on the GPU PC (Sections 3.10-3.13); Raspberry Pi measurements **Not done** |
| O3 | Evaluate with accuracy, precision, recall, F1, confusion matrix, false-positive and false-negative rates; choose the alert threshold experimentally; analyse failures | **Done** for the four models (Chapter 6); the final operating threshold still needs a team decision |
| O4 | Optimise the model for the Raspberry Pi (ONNX / TFLite, INT8 quantisation) | ONNX **Done**; INT8 **Done** (Section 3.14); TFLite **Not done** |
| O5 | Pi capture loop, LoRa link, backend/API, dashboard with roles | Requirements and design written (SRS); implementation **Not done** |
| O6 | Security: device authentication, TLS, message integrity, replay protection, logging, anomaly detection, threat model and lab attack tests | Requirements and design written (SRS); implementation **Not done** |
| O7 | Edge and system metrics: inference time, CPU, RAM, power, alert latency, LoRa reliability | **Not done** (needs the Raspberry Pi) |

Table: Scope objectives and their status at the time of writing {#tbl:objectives}

## Scope and limitations

As set out in Scope Document Section 6.10, the project covers detection of **visible** flooding in ground-level camera images. Out of scope: flood prediction, satellite and drone imagery, nationwide deployment, control of dams or gates, and sending images over LoRa. As a direct result, the aerial **FloodNet** dataset was excluded from training (Section 3.3).

This report covers the **machine-learning work package** in full, because that is the part implemented so far. The system and security work packages have only reached the requirements and design stage. Chapter 2 describes them so that the place of the ML component in the system is clear.

## Expected outcomes

* A cleaned, documented, leak-free dataset that can be rebuilt from scratch.
* A set of trained and compared lightweight classifiers, with a recommended model and alert threshold.
* Deployment-ready ONNX and INT8 model files whose accuracy relative to the original models has been measured.
* Figures and tables for the final report and the panel.

# Environment and Requirements

## Hardware

Two machines were used. All work in this report was done on the second one.

| Item | Laptop (original work) | GPU computer (all work in this report) |
|---|---|---|
| Operating system | Windows | Pop!\_OS 22.04 LTS, kernel 6.12.10-76061203-generic |
| CPU | Not available | Intel Core i9-14900KF, 32 logical CPUs |
| RAM | Not available | 62 GiB |
| GPU | none (CPU only) | NVIDIA GeForce RTX 4090, 24,564 MiB, driver 570.153.02, CUDA 12.8 |
| Project folder | `D:\Study Material\7th Semester\FYP\FloodSafe` | `~/Desktop/SAGE` |
| Free disk | Not available | about 40 GB at the start (96% full), 18 GB on 6 Dec (98% full) |

Table: Hardware used {#tbl:hardware}

Source: Appendix C.1 (console output captured on 6 Dec 2026) and the session transcript of 28 Nov 2026.

The GPU computer is **shared with other users**. On 28 Nov another user's job held about 4.3 GB of GPU memory; on 29 Nov a root-owned 500-epoch training job used about 43% of the GPU. All SAGE jobs therefore used modest batch sizes, were checked with `nvidia-smi` before starting, and never touched other users' processes.

The target edge device is a **Raspberry Pi 3** (4-core ARM Cortex-A53, 1 GB RAM), which the team already owns. No measurements have been made on it yet.

## Software

| Component | Version | Purpose |
|---|---|---|
| Python (virtual environment `.venv`) | 3.13.9 | all scripts |
| PyTorch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 | training and pretrained models |
| ONNX / ONNX Runtime / onnxscript | 1.23.2 / 1.32.0 / 0.7.2 | export, inference, INT8 quantisation |
| transformers | 5.24.1 | CLIP ViT-L/14 for data auditing |
| huggingface\_hub | 2.5.0 | Hugging Face downloads |
| kaggle (+ six 1.17.0) | 2.2.5 | Kaggle downloads |
| numpy / pandas / pyarrow | 2.5.5 / 3.1.1 / 26.0.1 | data handling, parquet reading |
| Pillow | 13.0.0 | image decoding and resizing |
| scikit-learn / scipy | 1.9.1 / 1.18.1 | metrics (AUC, AP, PR curves) |
| matplotlib | 3.11.2 | figures |
| tmux | system package | keeping training running after logout |
| pandoc 3.8, pdfLaTeX, LibreOffice | system | producing this report |

Table: Software and library versions {#tbl:software}

Source: Appendix C.2.

## Installation and configuration

The steps below were carried out on 28 November and 5 December 2026. Each one is described in detail in Chapter 3, and the errors met along the way are covered in Chapter 7.

```bash
cd ~/Desktop/SAGE
# 1. PyTorch for CUDA 12.8 (the default PyPI wheel needs a newer driver, see Section 7.2)
.venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2. data libraries; six is required by the kaggle CLI (Section 7.1)
.venv/bin/pip install -q six pyarrow pandas pillow
# 3. CLIP for the data audit
.venv/bin/pip install -q transformers
# 4. export / evaluation tools (5 Dec 2026)
.venv/bin/python -m pip install onnx onnxruntime onnxscript scikit-learn matplotlib
# 5. GPU check
.venv/bin/python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, \
    torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.version.cuda)"
```

Expected output of step 5, re-captured on 6 Dec 2026: `2.11.0+cu128 0.26.0+cu128 True NVIDIA GeForce RTX 4090 12.8`.

**Machine-specific configuration.** `curl` (and possibly the `python` on `PATH`) on this machine comes from another user's Anaconda installation, and its certificate setting points to a file in that user's home folder. All downloads therefore pass the system certificate bundle explicitly (`--cacert /etc/ssl/certs/ca-certificates.crt`, `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`, `GIT_SSL_CAINFO=...`), and every project command uses `.venv/bin/python`. Python is started with `-I` (isolated mode), so that no file in a downloaded dataset folder can be imported as a module by accident.

**Credentials.** The Kaggle API token is stored in `~/.kaggle/access_token` (mode 600) and is never written into project files. It was pasted into an earlier chat, so **it should be revoked on kaggle.com and replaced** (still open).

## System architecture (design)

The planned architecture comes from the Software Requirements Specification (SRS) written on 29 November 2026. Figure {{fig:arch}} is a screenshot of its architecture diagram.

* **Edge node** (Raspberry Pi 3 + camera): capture, preprocess, run the flood model, decide over three frames, sign the result with an HMAC (a keyed hash proving who sent the message and that it was not changed) and a counter.
* **LoRa link** to a gateway: a 26-byte signed frame, no images.
* **Backend**: verifies the HMAC, counter and time window, stores detections, raises alerts, and runs security monitoring and rate limiting.
* **Web dashboard** with three roles: Administrator, Operator and Viewer.

**Only the "Flood model" box has been built so far.** It is this report's subject. Every other component is design only.

![Planned SAGE system architecture (screenshot of the SRS architecture diagram, 29 Nov 2026). Design only; only the flood model has been implemented.](figures/srs_architecture.png){#fig:arch width=82%}

## Project folder structure

```
~/Desktop/SAGE/
|-- AI-Based Flood Detection ... - Scope Document.docx     scope document v1.2
|-- FYP - Title Defense.pptx                               title defense slides
|-- CLAUDE.md                                              running project notes
|-- download_datasets.py                                   first download script (laptop chat)
|-- datasets/                         original downloads, untouched (21 GB)
|   |-- archive.zip, archive(1).zip, Flood10k.zip, eu_flood_2013_small.zip
|   `-- raw/<source folders>          Kaggle / Hugging Face / GitHub / Zenodo downloads
|-- models/clip-vit-large-patch14/    CLIP model used only for data auditing
|-- reference_models/                 third-party SigLIP flood classifier (baseline)
|-- scripts/
|   |-- fetch_places365.py            downloads the Places365 subset
|   |-- prepare_dataset.py            builds the combined dataset (763 lines)
|   |-- clip_audit.py                 CLIP scoring of every image
|   |-- train_classifier.py           training, evaluation, ONNX export
|   `-- quantize_int8.py              INT8 quantisation and FP32-vs-INT8 evaluation
|-- data/                             the combined dataset (1.8 GB of images)
|   |-- processed/flood/, processed/non_flood/
|   |-- splits.csv, catalog.csv, prep_report.json, clip_scores.csv, clip_embeddings.npy
|   `-- review/                       contact sheets, label_review.html
|-- runs/<model>/                     logs, weights, metrics, figures, ONNX, int8_*/
`-- report/                           this report, figures, evidence, tools
```

# Complete Implementation Methodology

This chapter follows the work in the order it was done. Table {{tbl:timeline}} gives an overview.

| Date | Step | Main result |
|---|---|---|
| before 26 Nov | Laptop work (earlier chat) | first 3-source dataset; training crashed with `FileNotFoundError` |
| 26 Nov | `download_datasets.py` on the GPU PC | Intel scenes, DisasterClassification and the SigLIP models downloaded |
| 28 Nov | 3.1 Environment audit, 3.2 PyTorch | CUDA PyTorch working on the RTX 4090 |
| 28 Nov | 3.3 Scope reading, 3.4 Flood10k | requirements listed; Flood10k downloaded with checksum verified |
| 28 Nov | 3.5 Dataset v1 | 31,488 images from 5 sources |
| 28 Nov | 3.6 Dataset v2 (CLIP + Places365) | 42,863 images |
| 28 Nov | 3.7 Dataset v3 (+4 sources) | 55,679 images |
| 28 Nov | 3.8 Dataset v4 (+6 flood sources) | 58,924 images, final |
| 29 Nov | 3.9 Planning: water-level extension, SRS | design documents |
| 5 Dec | 3.10 Training script; 3.11 MobileNetV3-Large/Small | two models trained, tested, exported |
| 6 Dec | 3.12 EfficientNet-B0, 3.13 ResNet-18 | four-model benchmark complete |
| 6 Dec | 3.14 INT8 quantisation | INT8 models for all four architectures |

Table: Timeline of the implementation work {#tbl:timeline}

## Step 0: Laptop work before this report (evidence not available) {-}

**Objective.** The first version of the project was prepared on the Windows laptop in an earlier chat.

**What is known** (only from the handoff notes in `CLAUDE.md`): CPU PyTorch was installed. Flood10k was downloaded and its checksum checked. Three sources (`s0_archive` 9,296 flood, `s1_floodimageda` 809 flood, `s2_flood10k` 5,093 flood / 5,227 non-flood) were combined into 15,483 images. Training of two MobileNetV3 models then crashed at the start with:

```
FileNotFoundError: data\processed\non_flood\s2_flood10k__image30.jpg
```

In other words, `splits.csv` listed files that did not exist in `data/processed/`.

**Status.** The laptop scripts and `splits.csv` were never copied to the GPU PC, so **the root cause of this crash could not be verified**. Instead of repairing the laptop script, the dataset pipeline was rewritten from scratch (Section 3.5). The new pipeline always rebuilds from the original archives and ends by checking that every path in `splits.csv` exists and opens.

## Step 1: Environment audit of the GPU computer (28 Nov 2026)

**Objective.** Find out what was already on the GPU PC before planning any work.

**Why.** The handoff notes listed downloads whose results had not been checked, and a GPU set-up that had not been tested.

**Procedure.** `nvidia-smi` was run, and the installed packages, the disk, the `datasets/` folder and the reference models were inspected.

**Findings (actual output, summarised from the transcript).**

* RTX 4090 present. **PyTorch was not installed.** Disk 96% full, about 40 GB free.
* The `kaggle` CLI crashed on start with `ModuleNotFoundError: No module named 'six'` (Section 7.1), so none of the three Kaggle datasets had downloaded.
* `datasets/archive.zip` (12 GB) turned out to be **hhrclemson/flooding-image-dataset** (*FloodIMG*, the laptop's `s0_archive`). `datasets/archive(1).zip` is the **roadway flooding** dataset: 441 images plus 441 segmentation masks, which are not training images.
* **TheNetherWatcher/DisasterClassification** was found to have only two labels, *flooded* (0) and *non-flooded* (1), not several disasters as the notes assumed. Counts: train 609/1,309, val 69/145, test 170/364.
* The two "reference" Hugging Face models (`prithivMLmods/...` and `adipawar1234/Flood-Image-Detection`) are **byte-identical** (same SHA-256 of `model.safetensors`). Both are SigLIP image classifiers, **trained on DisasterClassification**, and both report 95.57% accuracy. They are treated as one baseline.

**Verification.** `sha256sum */model.safetensors` gave the same hash prefix (`0a9a634cfb2b1ff0`) for both files.

## Step 2: Installing CUDA PyTorch (28 Nov 2026)

**Objective.** A PyTorch build that can use the RTX 4090.

**Procedure and problem.** The first install, `.venv/bin/pip install -q six pyarrow pandas pillow torch torchvision`, installed a wheel built for a newer CUDA than the machine's driver supports. The GPU test printed:

```
UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12080).
```

**Solution.** The driver of a shared PC should not be upgraded, so PyTorch was reinstalled from the CUDA 12.8 wheel index instead:

```bash
.venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), \
  torch.cuda.get_device_name(0)); x=torch.randn(2048,2048,device='cuda'); print('matmul ok', bool((x@x).abs().sum()>0))"
```

**Verification.** CUDA reported as available and a 2048 x 2048 matrix multiplication ran on the GPU. The same check was repeated on 6 Dec (Appendix C.2): `2.11.0+cu128 0.26.0+cu128 True NVIDIA GeForce RTX 4090 12.8`.

## Step 3: Reading the scope document and slides; dataset decisions (28 Nov 2026)

**Objective.** Turn the scope into concrete ML requirements before building the dataset.

**Result.** The deliverables in Table {{tbl:objectives}} were extracted. Three decisions followed directly from the scope:

1. **FloodNet excluded.** Satellite and drone images are out of scope, and FloodNet is aerial drone imagery (its zip was also incomplete). It was not used.
2. **Normal rivers are the key negatives.** The cameras will watch rivers and roads that are normal most of the time, so the non-flood class must contain many normal rivers, lakes, canals and wet roads. Otherwise the model would learn "water = flood".
3. **Fair baseline.** Because the SigLIP baseline was trained on DisasterClassification, its training images must never appear in our test set.

## Step 4: Flood10k download with checksum verification (28 Nov 2026)

**Objective.** Flood10k (Odebode & Milburn, 2025; Mendeley Data 4sgcd7zdsp v1, licence CC BY-NC 4.0) was missing from the GPU PC.

**Procedure.** The Mendeley public API was queried for the file list and SHA-256. The 747 MB file was then downloaded with resume support, and its checksum was verified (verbatim command):

```bash
cd ~/Desktop/SAGE/datasets && curl -sS -L -C - --retry 5 -m 3000 \
  --cacert /etc/ssl/certs/ca-certificates.crt -o Flood10k.zip \
  "https://data.mendeley.com/public-files/datasets/4sgcd7zdsp/files/d527906d-8c2a-4a1e-9e31-91e19452042a/file_downloaded" \
  && echo "304474a533c8b78a7fe9bd1caa03f15ae0465decd8ad89d8bd3ac8b920aee706  Flood10k.zip" | sha256sum -c -
```

* `-C -` resumes a broken download, `--retry 5` retries on network errors, and `--cacert` works around the machine's certificate setting (Section 7.3).
* `sha256sum -c` compares the file with the published hash.

**Actual output.** `Flood10k.zip: OK`. The zip holds 10,419 images: 5,093 flooded and 5,326 normal.

**FloodImageDataset** (the laptop's `s1`) could not be found on the GPU PC or online. It was replaced later by Kaggle `kabeer2004`, which has the same 809-image size (Section 3.8).

## Step 5: Dataset v1, the combined-dataset pipeline (28 Nov 2026)

**Objective.** One script that rebuilds a clean, de-duplicated, leak-free flood / non-flood dataset from all sources (requested by the user: *"combine all the datasets ... clean it, remove duplicates and label them"*).

**Why.** Public flood datasets copy from each other heavily. Without cross-dataset de-duplication, the same photo can end up in both training and test data, and the test score is then inflated (*data leakage*).

**Procedure.** `scripts/prepare_dataset.py` was written. Figure {{fig:pipeds}} shows its steps. The most important ones are described below, using the constants defined at the top of the script.

![Dataset preparation pipeline (drawn for this report from the code of `prepare_dataset.py` and `clip_audit.py`).](figures/pipeline_dataset.png){#fig:pipeds width=100%}

1. **Read without unpacking.** Each source is read straight from its zip, parquet or folder. This matters because the disk was nearly full and `archive.zip` alone is 12 GB.
2. **Label mapping.** Each source's own classes are mapped to `flood` / `non_flood`. For example, Flood10k `normal` becomes `non_flood`, and DisasterClassification label 0 becomes `flood`.
3. **Basic cleaning.** Images are dropped if unreadable, SVG or GIF, shorter than `MIN_SIDE = 100` px, with an aspect ratio over `MAX_ASPECT = 3.0` (banners), or with fewer than `MIN_COLOURS = 64` colours in a 64 x 64 thumbnail (flat graphics).
4. **Resize and save.** Images are resized so the longest side is at most `MAX_SIDE = 512` px and saved as JPEG, named `<source>__<original name>_<hash>.jpg` so each one can be traced back to its source.
5. **Exact duplicates.** Identical SHA-256 of the file bytes means one copy is kept, chosen by a fixed source priority.
6. **Near duplicates.** A 64-bit perceptual hash (pHash, a DCT-based image fingerprint that survives resizing and re-encoding) is computed for each image and for its mirror image. A Hamming distance of at most `NEAR_DUP = 4` counts as the same picture. If copies of one picture carry **different labels**, all of them are dropped and listed in `data/review/label_conflicts.csv`.
7. **Groups.** Images with pHash distance of at most `GROUP_DIST = 8` are put in the same *group*, and a group is never split across train/val/test.
8. **Split.** 70/15/15, group-aware and stratified by *label x source*, with `SEED = 42`. Any group containing a DisasterClassification train or val image goes to our train or val split. This keeps the SigLIP baseline's training images out of our test set (column `ref_seen`).
9. **Verify.** `catalog.csv` (every candidate image with its drop reason), `splits.csv` and `prep_report.json` are written. **Every path in `splits.csv` is then checked to exist and open.** This is the check that would have caught the laptop crash.

```bash
.venv/bin/python -I scripts/prepare_dataset.py              # full run
.venv/bin/python -I scripts/prepare_dataset.py --limit 300  # quick test: 300 images per source
```

**Verification.** First a 300-per-source test run: no missing paths and no group split across sets. Then the full run.

**Actual result (v1).** 39,856 candidates gave **31,488 kept** images (9,729 flood / 21,759 non-flood). Removed: 4,298 exact and 3,723 near duplicates, 36 with conflicting labels, 167 with extreme aspect ratios, 36 too small, 99 SVG/GIF files and 9 flat graphics. Split: train 22,128 / val 4,606 / test 4,754.

**Findings.** These are original observations from the de-duplication logs and contact sheets:

* FloodIMG contains about 2,300 byte-identical copies of its own images, plus PNG versions of many of its JPGs.
* The whole roadway dataset is already inside FloodIMG, and Flood10k's flood class reuses FloodIMG images.
* **455 of DisasterClassification's 534 test images also appear in its own train split.** The 95.6% accuracy published for the SigLIP model is therefore inflated.
* Flood10k `normal` and DisasterClassification `non-flooded` consist mostly of social-media images (memes, screenshots, faces, products) rather than outdoor scenes. There were almost **no normal-river negatives**, and Intel's 150 px images made up 78% of the non-flood class.

## Step 6: Dataset v2, CLIP cleaning and Places365 negatives (28 Nov 2026)

**Objective.** Remove non-photos and add normal water scenes (the user chose *"Clean + add rivers"*).

**Procedure.**

1. **Places365 subset** (`scripts/fetch_places365.py`). The Hugging Face dataset `ljnlonoljpiljm/places365-256px` is 24.7 GB but sorted by class. The script reads each parquet file's footer and uses the row-group label statistics to download only the row groups it needs, with HTTP range reads. It fetched 1,000 images each of river, creek, canal/natural, canal/urban, lake/natural, pond, dam, bridge, harbor, boathouse, waterfall and coast, and 400 each of street, highway, alley, crosswalk, residential neighborhood, village, valley and bazaar/outdoor: **15,200 images, about 230 MB**. Marsh, swamp, lagoon and fishpond were left out on purpose, because their standing water looks like flooding.
2. **CLIP audit** (`scripts/clip_audit.py`). CLIP ViT-L/14 (`openai/clip-vit-large-patch14`, 1.71 GB) is an image-text model that can score an image against text prompts without any training (*zero-shot*). For every kept image it computes:
   * `nonphoto`: the probability of 13 non-photo prompts (screenshot, meme, poster, map, weather radar, chart, document, logo, cartoon, ...) against 16 photo prompts;
   * `flood_score`: the probability of 5 flood prompts against 16 "normal scene" prompts;
   * a 768-dimensional embedding, used to find images of the *same scene*.
3. **Rules applied in `prepare_dataset.py`.**
   * Drop the image if `nonphoto >= 0.5` (social sources) or `>= 0.8` (curated photo sources).
   * Hold the image for manual review (`suspect_label`) if it is labelled flood but `flood_score < 0.10`, or labelled non-flood but `flood_score > 0.95`.
   * CLIP cosine similarity of at least 0.95 puts two images in the same group, so webcam series cannot leak across splits.

```bash
.venv/bin/python -I scripts/fetch_places365.py
.venv/bin/python -I scripts/prepare_dataset.py   # pass 1, without CLIP scores
.venv/bin/python -I scripts/clip_audit.py        # about 90 s on the GPU
.venv/bin/python -I scripts/prepare_dataset.py   # pass 2, applies the CLIP rules
```

**Threshold tuning.** At the first cut-off, the non-photo filter also removed real bridge and road photos from Places and Intel. The curated photo sources were therefore given the stricter 0.8 cut-off, which is why there are two cut-offs.

**Manual review tool.** `data/review/label_review.html` shows every held-back image with buttons for *Flood / Not flood / Junk*. The decisions are exported as `data/label_overrides_<name>.csv`, and the next build applies them ahead of all automatic rules. **Status: no manual decisions have been made yet** (`manual_decisions: 0` in `prep_report.json`).

**Errors met:** Places365 column index (Section 7.4); transformers 5 API change (Section 7.5); blank contact-sheet tiles (Section 7.6).

**Actual result (v2).** 55,056 candidates gave **42,863 kept** images (9,405 flood / 33,458 non-flood). Removed: 3,332 non-photos, with 477 held for review. Split: train 30,310 / val 6,237 / test 6,316. The test set still had 0 `ref_seen` images.

## Step 7: Dataset v3, four more sources (28 Nov 2026)

**Objective.** Make the dataset more robust with harder, more relevant images (user approval: *"Add the top 4"*).

| Source (id) | Origin and licence | Labelling rule | Kept |
|---|---|---|---|
| ATLANTIS (`s6`) | GitHub smhassanerfani/atlantis, Flickr water scenes with masks | flood if at least 2% of mask pixels are class 17 (flood), otherwise non-flood; marsh, wetland and mangrove skipped | 161 flood / 4,602 non-flood |
| European Flood 2013 (`s7`) | cvjena/eu-flood-dataset annotations + 512 px image package | hydrologist relevance: `flooding.txt` -> flood, `irrelevant.txt` -> non-flood | almost all flood photos were already in FloodIMG |
| RIWA (`s8`) | Kaggle franzwagner, CC BY-NC 4.0 | normal rivers -> non-flood | 1,541 |
| Weather (`s9`) | Kaggle jehanbhathena, CC0 | 11 weather types -> non-flood | 6,243 |

Table: Sources added in dataset v3 (counts from the v3 build) {#tbl:v3}

**Important detail.** Each European Flood 2013 image matches one FloodIMG file one-to-one. European Flood is listed in `TRUSTED`, so its hydrologists' labels win label conflicts. **12 FloodIMG "flood" copies were relabelled as non-flood** this way.

**Errors met:** catalog merge clash (Section 7.7); CLIP marking real hail and lightning photos as "weather radar maps" (Section 7.8); a repository cloned into the wrong folder (Section 7.9).

**Actual result (v3).** 71,841 candidates gave **55,679 kept** images (9,562 flood / 46,117 non-flood). Split: train 39,328 / val 8,135 / test 8,216, with 691 held for review.

## Step 8: Dataset v4, more flood images (28 Nov 2026), the final dataset

**Objective.** Reduce the class imbalance by adding real flood images (user request: *"is not there any more flood datasets ... if exist then download them"*).

**Procedure.** Candidates on Kaggle, Hugging Face and Zenodo were checked before downloading. Only flood folders were kept, and sources that turned out to be copies were recorded:

| Id | Source | Decision | Kept |
|---|---|---|---|
| s10 | Kaggle kabeer2004, flood images | about half are FloodIMG / roadway copies | 354 flood |
| s11 | Kaggle shrimantasatpati "flooded": 3 fixed cameras on a concrete river channel, 2019-20 | water stayed inside the channel in every inspected frame -> **non-flood** hard negatives, the closest match to the Pi camera view | 303 |
| s12 | Kaggle varpit94 CDD, `Water_Disaster` | flood | 803 |
| s13 | Kaggle alex1994, flood folder | **all were copies of FloodIMG** | 0 |
| s14 | MEDIC (Zenodo 6625120, CC BY 4.0): labelled `flood` folder + Kerala 2018 and Chennai event folders | archives streamed, flood folders only; event folders are *weak* labels | 956 flood |
| s15 | CrisisMMD (HF QCRI/CrisisMMD): Sri Lanka floods, Hurricane Harvey, "informative" images | weak labels | 904 flood |

Table: Sources added in dataset v4 {#tbl:v4}

Rejected after checking: rahultp97 Louisiana (satellite); roham1 and dhawalsrivastava2583 (FloodIMG re-uploads, one of them 12 GB); rupakroy (same as alex1994); several drone and SAR datasets (out of scope).

**Weak labels.** Event folders contain everything posted during a flood: donations, politicians, group photos, wind damage. Such an image is kept as flood only if CLIP's `flood_score >= WEAK_FLOOD_MIN = 0.7`. This value was chosen by inspecting images in each score band: at 0.7 and above about 90% are real floods, while between 0.5 and 0.7 most are not. Images below the threshold are dropped, not relabelled (`weak_unconfirmed`: 1,562). The CLIP "normal" prompts were also extended with people indoors, group photos, portraits, donations, storm debris without water, newspapers, soldiers on dry ground and cars on dry roads. Without these options CLIP labelled almost any disaster photo as "flood".

**Errors met:** path conversion `ValueError` (Section 7.10); Kaggle rate limiting (Section 7.11).

**Actual result (v4, final).** Source: `data/prep_report.json`, build time 89 s.

* **80,559 candidates -> 58,924 kept: 12,269 flood / 46,655 non-flood** (ratio 3.8 : 1).
* Train 41,600 (8,601 / 32,999), val 8,623 (1,814 / 6,809), test 8,701 (1,854 / 6,847).
* 53,528 groups; 1,463 groups contain 2 or more images; the largest group has 939 images.
* `verification_problems: []`.

Figures {{fig:versions}} to {{fig:split}} show the result.

![Growth of the dataset over the four builds. Numbers are taken from the build summaries recorded after each build.](figures/dataset_versions.png){#fig:versions width=90%}

![Final dataset (v4): images kept per source, computed from `data/splits.csv`.](figures/dataset_sources.png){#fig:sources width=92%}

![Reasons for removing images, from `data/prep_report.json` (`dropped_by_reason`).](figures/dataset_drop_reasons.png){#fig:drops width=92%}

![Split composition, computed from `data/splits.csv`. The flood share is about 21% in every split.](figures/dataset_split.png){#fig:split width=75%}

**Verification (re-run on 6 Dec 2026, Appendix C.3):**

```
58924 rows; missing files: 0 ; duplicate paths: 0
groups spanning more than one split: 0
ref_seen images in test split: 0
$ find data/processed -type f | wc -l
58924
```

## Step 9: Planning documents (29 Nov 2026)

These items are **design only, not implementation**. They are listed because they define the work that remains.

* **Water-level / rising-water early warning** (agreed extension, to follow the binary model). The binary classifier sees flooding only once it is visible; high water still inside the banks is deliberately labelled non-flood. The plan is a three-stage alert: NORMAL, WARNING (water area in a fixed region of interest rising fast, or crossing a bank line) and FLOOD (binary model confirms over several frames). It would use a small water-segmentation model trained on RIWA (1,142 / 167 / 323 masks), ATLANTIS, the fixed-camera polygons (968 frames with timestamps) and the roadway masks. **Not done.**
* **Software Requirements Specification** (Claude Doc, 29 Nov). 49 functional, 20 non-functional and 12 security requirements; the 26-byte HMAC-signed LoRa frame; API, data model and threat model; 12 tests traced to the scope objectives; 7 diagrams. Figure {{fig:arch}} and Figures {{fig:usecase}} to {{fig:seq}} in Chapter 8 are screenshots of these diagrams. The pass marks in it (for example at least 95% flood recall, at most 1 s inference on the Pi 3) are *proposals* that the supervisors still have to confirm.

## Step 10: The training script (5 Dec 2026)

**Objective.** One reproducible script that trains a classifier, chooses thresholds, evaluates on test once, writes figures and exports ONNX.

**Pre-check.** All 58,924 paths in `splits.csv` exist and none are duplicated (transcript of 5 Dec, re-captured in Appendix C.3).

**Dependencies.** `.venv/bin/python -m pip install onnx onnxruntime onnxscript scikit-learn matplotlib`. The first attempt timed out in the background and was simply run again (Section 7.12).

**Design of `scripts/train_classifier.py`** (Figure {{fig:piptrain}}):

![Training, evaluation, export and quantisation pipeline (drawn for this report from the code).](figures/pipeline_training.png){#fig:piptrain width=100%}

* **Transfer learning.** `torchvision.models.<arch>(weights=DEFAULT)` loads ImageNet-pretrained weights. The 1,000-class output layer is replaced by a 2-class linear layer (`non_flood`, `flood`), and the whole network is then fine-tuned.
* **Class imbalance.** A `WeightedRandomSampler` gives each class half of all draws, so the 3.8 : 1 imbalance does not dominate the loss. Within the non-flood class, Intel images (150 px, about 36% of non-flood) get weight 0.35, so that "small, blurry image" does not become a shortcut for "non-flood".
* **Augmentation** (training only). `RandomLowRes(p=0.25)` (shrink to 64-160 px and back), `RandomResizedCrop(224, scale 0.45-1.0, ratio 0.6-1.67)`, horizontal flip, `ColorJitter(0.35, 0.35, 0.25, 0.03)`, `RandomGrayscale(0.05)`, then ImageNet normalisation.
* **Evaluation and deployment preprocessing.** A plain resize to 224 x 224 plus ImageNet normalisation, chosen so that the Raspberry Pi can reproduce it exactly. It is recorded in `thresholds.json` (`PREPROCESS`).
* **Optimisation.** AdamW (lr `5e-4`, weight decay `0.05`), one warm-up epoch, then cosine decay; cross-entropy with label smoothing 0.05; bfloat16 mixed precision; batch 128; 15 epochs; 16 data-loading workers; seed 42.
* **Model selection.** After each epoch the validation **average precision (AP)**, the area under the precision-recall curve for the flood class, is computed. The epoch with the highest AP is saved as `best.pt`. AP does not depend on any threshold.
* **Thresholds chosen on validation only.** `default_0.5`; `max_f1` (the threshold that maximises F1 on validation); `recall_95` (the highest threshold that still keeps flood recall at or above 95% on validation, giving the fewest false alarms at that recall).
* **Test set used once,** at the end: accuracy, precision, recall, F1, false-positive rate (FPR), false-negative rate (FNR), confusion matrix, AUC, AP and per-source accuracy. Every test prediction is written to `test_predictions.csv`.
* **ONNX export.** A softmax is added to the model, which is exported with opset 17 and a dynamic batch size, then checked with `onnx.checker`. ONNX Runtime and PyTorch outputs are compared on 256 test images; the export passes if the maximum probability difference is below 1e-3 and the predicted class agrees on 100% of images. Batch-1 CPU latency is also measured.

Outputs per model in `runs/<arch>/`: `train.log`, `history.csv`, `best.pt`, `thresholds.json`, `test_metrics.json`, `test_predictions.csv`, `confusion_matrix.png`, `curves.png`, `model.onnx` and `onnx_check.json`.

## Step 11: Training MobileNetV3-Large and MobileNetV3-Small (5 Dec 2026)

**Procedure.** Both models were run one after the other inside a `tmux` session, so the jobs would survive a logout (verbatim):

```bash
tmux new-session -d -s sage-train -c /home/faizan/Desktop/SAGE "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt; \
  .venv/bin/python -I scripts/train_classifier.py --arch mobilenet_v3_large && \
  .venv/bin/python -I scripts/train_classifier.py --arch mobilenet_v3_small; echo ALL FINISHED; exec bash"
```

**Problem.** The first launch crashed immediately with `ValueError: assignment destination is read-only` in the sampler. The fix and relaunch are described in Section 7.13.

**Actual output** (excerpt from `runs/mobilenet_v3_large/train.log`, local time PKT):

```
[15:28:15] model mobilenet_v3_large: 4.20 M parameters
[15:29:17] epoch  1/15  loss 0.3599  train_acc 0.8595 | val AP 0.9326 AUC 0.9781 acc 0.9352 P 0.8039 R 0.9151 F1 0.8559  (61s)  * best
[15:29:33] epoch  2/15  loss 0.2427  train_acc 0.9367 | val AP 0.9253 AUC 0.9771 acc 0.9184 P 0.7426 R 0.9366 F1 0.8284  (16s)
...
[15:31:29] epoch  9/15  loss 0.1568  train_acc 0.9813 | val AP 0.9595 AUC 0.9829 acc 0.9598 P 0.9114 R 0.8958 F1 0.9035  (17s)  * best
...
[15:33:09] best epoch: 9 (val AP 0.9595)
[15:33:10] thresholds chosen on val: {'default_0.5': 0.5, 'max_f1': 0.3640989661216736, 'recall_95': 0.1325145661830902}
[15:33:22] TEST @ max_f1 (0.364): acc 0.9546  P 0.8798  R 0.9115  F1 0.8954  FPR 0.0337  FNR 0.0885  {'tn': 6616, 'fp': 231, 'fn': 164, 'tp': 1690}
[15:33:22] TEST AUC 0.9813  AP 0.9531
[15:33:25] ONNX: {... 'size_mb': 16.03, 'max_abs_prob_diff': 3.04e-06, 'argmax_agreement': 1.0, 'passed': True, ...}
[15:33:25] done
```

**Timing.** The first epoch takes about 60 s (data-loader workers starting, file cache cold); later epochs take about 16 s. The bottleneck is JPEG decoding on the CPU, not the GPU. A complete run, including test and export, takes about 5 minutes.

**Verification.** `onnx_check.json`: `passed: true` for both models.

## Step 12: Training EfficientNet-B0 (6 Dec 2026)

```bash
.venv/bin/python -I scripts/train_classifier.py --arch efficientnet_b0
```

The ImageNet weights (20.5 MB) were downloaded on first use. The model has 4.01 M parameters. Epoch 1 took 74 s and later epochs about 21 s; the run lasted from 14:38:20 to 14:45:01. The best epoch was 13 (val AP 0.9603). The ONNX check passed (max difference 7.7e-6, 100% agreement, 15.3 MB).

## Step 13: Training ResNet-18 (6 Dec 2026)

**Problem.** The first run crashed with `AttributeError: 'ResNet' object has no attribute 'classifier'`, because the script only handled models whose output layer is `model.classifier[-1]` (Section 7.14).

**Fix in `build_model()`:**

```python
if hasattr(m, "classifier"):                 # MobileNet / EfficientNet
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
elif hasattr(m, "fc"):                       # ResNet
    m.fc = nn.Linear(m.fc.in_features, 2)
else:
    raise ValueError(f"don't know where the output layer of {arch} is")
```

**Result after the rerun.** 11.18 M parameters; epochs took about 28 s; the run lasted from 14:46:57 to 14:51:19; best epoch 14 (val AP 0.9533); the ONNX check passed (42.6 MB). The crashed attempt left its first four lines in `runs/resnet18/train.log` (14:46:36), because the log is opened in append mode.

## Step 14: INT8 post-training quantisation (6 Dec 2026)

**Objective.** Shrink the models for the Raspberry Pi. *INT8 quantisation* stores weights and activations as 8-bit integers plus a scale factor, instead of 32-bit floats. That cuts the file size about four-fold and can speed up inference on ARM CPUs.

**Method** (`scripts/quantize_int8.py`, written for this step). ONNX Runtime *static* quantisation in QDQ format:

* weights int8 per output channel, activations uint8 per tensor;
* only `Conv`, `Gemm` and `MatMul` operations are quantised; the final softmax stays float32, so the confidence score keeps full precision;
* **calibration** on 600 *training* images (300 flood + 300 non-flood, `random_state=0`), never test images;
* thresholds re-chosen on validation with each quantised model, then **one** evaluation on test, comparing FP32 ONNX with INT8 on the same images;
* size, batch-1 latency on this PC (1 and 4 threads) and agreement are also measured.

```bash
.venv/bin/python -I scripts/quantize_int8.py --run efficientnet_b0                      # MinMax (first run)
.venv/bin/python -I scripts/quantize_int8.py --run efficientnet_b0 --method percentile
.venv/bin/python -I scripts/quantize_int8.py --run efficientnet_b0 --method entropy
.venv/bin/python -I scripts/quantize_int8.py --run efficientnet_b0 --method percentile --keep-depthwise-float
.venv/bin/python -I scripts/quantize_int8.py --run mobilenet_v3_small --method percentile
.venv/bin/python -I scripts/quantize_int8.py --run mobilenet_v3_small --method percentile --keep-depthwise-float
.venv/bin/python -I scripts/quantize_int8.py --run mobilenet_v3_large --method percentile --keep-depthwise-float
.venv/bin/python -I scripts/quantize_int8.py --run resnet18 --method percentile
```

**Iterations.** This step was experimental. Each result led to the next experiment:

1. **MinMax calibration on EfficientNet-B0.** Accuracy fell sharply: F1 0.915 -> 0.758, and FPR at 95% recall 4.2% -> 29.7%. MinMax sets each layer's range from the single largest value seen, and EfficientNet's SiLU and squeeze-and-excitation layers produce rare extreme values, so most of the 256 integer levels are wasted.
2. **Percentile (99.99th) and Entropy calibration** were added as `--method`. Both first crashed with `ValueError: ... inhomogeneous shape` (Section 7.15), which was fixed with equal-sized calibration batches. Percentile improved the result (F1 0.850, FPR 11.6%). **Entropy produced metrics identical to MinMax** to every reported digit. Whether ONNX Runtime 1.32 applied entropy calibration at all is **Not verified**, so this result is not interpreted further.
3. **`--keep-depthwise-float`** keeps depthwise convolutions (`group > 1`) in float32. These layers have one input channel per filter and are known to be sensitive to rounding. The effect was only small (EfficientNet-B0: F1 0.858, FPR 11.0%).
4. **Other architectures.** MobileNetV3-Small **collapsed** under INT8 (AUC 0.98 -> 0.70) with or without float depthwise layers. MobileNetV3-Large with float depthwise layers lost moderately (F1 0.897 -> 0.875). **ResNet-18 was almost lossless**: AUC 0.9804 -> 0.9804, F1 0.8970 -> 0.8971, decisions identical for 99.5% of test images, file size 42.6 -> 10.8 MB, and 2.7x faster on this CPU (4 threads).

All results are in Table {{tbl:int8}} (Chapter 6) and in `runs/<arch>/int8_<method>/int8_report.json`.

# Configuration and Technical Details

## Important configuration values

| Script | Parameter | Value | Reason |
|---|---|---|---|
| prepare\_dataset | `MAX_SIDE` / `MIN_SIDE` | 512 / 100 px | keep the disk footprint small; drop thumbnails |
| | `MAX_ASPECT` / `MIN_COLOURS` | 3.0 / 64 | drop banners and flat graphics |
| | `NEAR_DUP` / `GROUP_DIST` | pHash Hamming 4 / 8 | same picture / same-scene grouping |
| | `SCENE_COS` | 0.95 | CLIP same-scene grouping (webcam series) |
| | `SPLIT`, `SEED` | 70/15/15, 42 | reproducible split |
| | `NONPHOTO_DROP` | 0.5 social / 0.8 curated | chosen by inspecting contact sheets |
| | `SUSPECT_FLOOD` / `SUSPECT_NONFLOOD` | 0.10 / 0.95 | hold doubtful labels for review |
| | `WEAK_FLOOD_MIN` | 0.7 | about 90% of weak images at or above it are real floods (visual check) |
| | `ATLANTIS_FLOOD_FRAC` | 0.02 | at least 2% flood pixels -> flood image |
| | `TRUSTED` | `s7_euflood` | hydrologist labels win label conflicts |
| train\_classifier | `--epochs` / `--batch` | 15 / 128 | pretrained models peak early; fits the shared GPU |
| | `--lr` / `--wd` | 5e-4 / 0.05 | AdamW, 1 warm-up epoch + cosine decay |
| | `--size` | 224 | ImageNet input size |
| | label smoothing | 0.05 | less over-confident probabilities |
| | `SOURCE_WEIGHT` | Intel 0.35 | down-weight 150 px images |
| quantize\_int8 | `--calib` | 600 train images | balanced, `random_state=0` |
| | format | QDQ, per-channel, U8 activations / S8 weights | standard ONNX Runtime CPU set-up |
| | `CalibPercentile` | 99.99 | ignore extreme activations |

Table: Key configuration values {#tbl:config}

## Data files

* `data/splits.csv`: one row per kept image. Columns: `path, label, split, source, subclass, group, ref_seen, dc_splits, orig_w, orig_h`.
* `data/catalog.csv`: one row per candidate (80,559), including the drop reason. This makes every removal traceable.
* `data/prep_report.json`: source descriptions, counts, settings and the verification result.
* `data/clip_scores.csv` and `clip_embeddings.npy`: CLIP results keyed by SHA-256.
* `runs/<arch>/thresholds.json`: the deployment contract, i.e. the thresholds plus the exact preprocessing string.

## Why accuracy alone is misleading here

The test set has 1,854 flood and 6,847 non-flood images. A model that always answers *non-flood* would score 6,847 / 8,701 = **78.7% accuracy** while missing every flood. The report therefore focuses on flood **recall** (the share of real floods detected), **precision** (the share of alerts that are real floods), **F1** (the harmonic mean of the two), **FPR** (the share of normal scenes that raise an alarm) and **FNR** (the share of floods missed), as the scope requires.

## Rebuild order (reproducibility)

```bash
cd ~/Desktop/SAGE
.venv/bin/python -I scripts/fetch_places365.py            # once
rm -f data/clip_scores.csv data/clip_embeddings.npy        # only when sources changed
.venv/bin/python -I scripts/prepare_dataset.py             # pass 1
.venv/bin/python -I scripts/clip_audit.py
.venv/bin/python -I scripts/prepare_dataset.py             # pass 2 -> final dataset
for a in mobilenet_v3_small mobilenet_v3_large efficientnet_b0 resnet18; do
  .venv/bin/python -I scripts/train_classifier.py --arch $a
done
.venv/bin/python -I scripts/quantize_int8.py --run resnet18 --method percentile
```

The raw downloads in `datasets/` are required. Their sources are listed in Chapter 10.

# Testing and Experiments

Each test below gives its objective, input, procedure, expected and actual result, and verdict. Environment for all tests: the GPU PC described in Chapter 2.

| # | Test | Input | Expected | Actual | Result |
|---|---|---|---|---|---|
| T1 | CUDA PyTorch works | 2048 x 2048 matmul on GPU | `True`, no warning | `True ... RTX 4090 12.8` (after the cu128 reinstall) | **Pass** |
| T2 | Flood10k integrity | `sha256sum -c` | `OK` | `Flood10k.zip: OK` | **Pass** |
| T3 | Every dataset path exists | `splits.csv` | 0 missing | 0 missing of 58,924; 0 duplicate paths | **Pass** |
| T4 | No leakage across splits | `group` column | 0 groups in 2+ splits | 0 | **Pass** |
| T5 | Fair baseline possible | `ref_seen` in test | 0 | 0 (1,503 in train, 55 in val) | **Pass** |
| T6 | Image count matches the CSV | `data/processed` | 58,924 files | 58,924 | **Pass** |
| T7 | ONNX equals PyTorch (4 models) | 256 test images | max diff < 1e-3, agreement 100% | max diff <= 8.3e-6, agreement 100% for all four | **Pass** |
| T8 | Model benchmark on test | 8,701 test images | metrics for 4 models | Tables {{tbl:bench}}-{{tbl:rec95}} | **Pass** |
| T9 | INT8 keeps accuracy (decision agreement with FP32 >= 99%, F1 drop <= 0.01) | 8,701 test images | target met | met only by ResNet-18 (99.5%, +0.0001); others 77-96% | **Partial** |
| T10 | Baseline (SigLIP) on our test set | test images | metrics | -- | **Not done** |
| T11 | Inference time / CPU / RAM on Raspberry Pi 3 | INT8 / FP32 ONNX | measurements | -- | **Not done** |

Table: Tests and experiments {#tbl:tests}

The INT8 pass criteria in T9 were set for this report as a reasonable rule of thumb. They are not values from the scope document.

**Experiment design of the benchmark (T8).** Same data, preprocessing, augmentation, sampler, optimiser, learning-rate schedule, 15 epochs and seed for all four models. Only the architecture changes. Thresholds come from validation and the test set is used once. **Limitation:** one training run per model (seed 42), so the run-to-run variance is unknown (Section 9.3).

# Results and Analysis

## Training behaviour

![Training loss, validation AP and accuracy per epoch for the four models (from `runs/*/history.csv`).](figures/training_curves.png){#fig:curves width=100%}

* All four models converge within 15 epochs. Training loss falls steadily (Figure {{fig:curves}}).
* Validation AP is noisy from epoch to epoch (for example MobileNetV3-Large: 0.9595 at epoch 9, then 0.9447 at epoch 10). Keeping the best-AP checkpoint protects against this.
* The gap between training and validation accuracy (for example 0.991 vs 0.961 for MobileNetV3-Large at epoch 15) shows mild overfitting late in training. This is why longer training, such as the 500 epochs that were asked about, would not help.
* Best epochs: MobileNetV3-Small 13, MobileNetV3-Large 9, EfficientNet-B0 13, ResNet-18 14.

## Benchmark on the test set

| Model | Parameters | ONNX size (MB) | Desktop CPU ms / image* | Best epoch | Test AUC | Test AP |
|------------------|----------|----------|----------|--------|--------|--------|
| MobileNetV3-Small | 1.52 M | 5.8 | 0.8 | 13 | 0.9797 | 0.9430 |
| MobileNetV3-Large | 4.20 M | 16.0 | 1.1 | 9 | 0.9813 | 0.9531 |
| **EfficientNet-B0** | 4.01 M | 15.3 | 2.3 | 13 | **0.9814** | **0.9546** |
| ResNet-18 | 11.18 M | 42.6 | 2.8 | 14 | 0.9804 | 0.9448 |

Table: Model properties and threshold-free test metrics (n = 8,701; 1,854 flood). *Batch-1 ONNX Runtime latency on this desktop CPU from `onnx_check.json`, not Raspberry Pi time. {#tbl:bench}

| Model | Threshold | Accuracy | Precision | Recall | F1 | FPR | FNR | FP / FN |
|------------------|-------|-------|-------|-------|-------|-------|-------|---------|
| MobileNetV3-Small | 0.637 | 0.9505 | 0.8852 | 0.8819 | 0.8835 | 3.10% | 11.81% | 212 / 219 |
| MobileNetV3-Large | 0.364 | 0.9546 | 0.8798 | 0.9115 | 0.8954 | 3.37% | 8.85% | 231 / 164 |
| **EfficientNet-B0** | 0.696 | **0.9633** | **0.9187** | 0.9083 | **0.9135** | **2.18%** | 9.17% | 149 / 170 |
| ResNet-18 | 0.635 | 0.9561 | 0.8966 | 0.8975 | 0.8970 | 2.80% | 10.25% | 192 / 190 |

Table: Test-set results at the max-F1 threshold chosen on validation {#tbl:benchf1}

| Model | Threshold | Recall | Precision | FPR | False alarms (FP) | Missed floods (FN) |
|------------------|------|------|------|------|-------|-------|
| MobileNetV3-Small | 0.155 | 0.9504 | 0.7595 | 8.15% | 558 | 92 |
| MobileNetV3-Large | 0.133 | 0.9515 | 0.8163 | 5.80% | 397 | 90 |
| **EfficientNet-B0** | 0.254 | 0.9466 | **0.8607** | **4.15%** | **284** | 99 |
| ResNet-18 | 0.210 | 0.9520 | 0.7887 | 6.91% | 473 | 89 |

Table: Test-set results at the "95% recall" threshold chosen on validation, i.e. the alert-oriented setting {#tbl:rec95}

![Model comparison: F1, false-positive rate at 95% recall, ONNX size and desktop CPU latency (from `test_metrics.json` and `onnx_check.json`).](figures/model_comparison.png){#fig:cmp width=100%}

**Interpretation.**

1. **EfficientNet-B0 is the most accurate model:** the best accuracy, precision, F1, FPR and AP. At the alert setting it raises **284 false alarms**, against 397 for MobileNetV3-Large, 473 for ResNet-18 and 558 for MobileNetV3-Small. That is 28-49% fewer, for about the same recall.
2. **A larger model did not help.** ResNet-18 has 2.8x the parameters and a 2.8x larger file than EfficientNet-B0, yet it is worse on every quality metric. This supports the scope's choice of lightweight architectures.
3. **AUC is almost the same for all four (0.980-0.981).** Overall the models rank images equally well; the differences appear at the operating thresholds that matter for alerts.
4. **The recall on the test set at the "95%" threshold was 94.7-95.2%.** Thresholds chosen on validation carried over to test well.
5. **Accuracy is flattering.** It includes many easy negatives (Section 4.3); recall, precision and FPR are the honest figures.

## Choosing the alert threshold

The scope asks for the threshold to be chosen experimentally. Three candidates per model were computed on the **validation** set (Table {{tbl:rec95}} and `thresholds.json`). For a flood warning, a missed flood costs more than a false alarm, so the **95%-recall threshold** is recommended as the starting point (0.254 for EfficientNet-B0). Its false alarms are expected to be reduced further by the planned "3 consecutive frames over threshold" rule on the Pi. That reduction has **not been measured**, because no time-series test exists yet. The final value is a team and supervisor decision.

## Failure analysis

![EfficientNet-B0 test accuracy per source at the max-F1 threshold (from `per_source_at_max_f1` in `test_metrics.json`).](figures/per_source_effb0.png){#fig:persrc width=95%}

* **Where it fails** (Figure {{fig:persrc}}): scenes with ordinary water. European Flood "irrelevant" scored 87.0% (scenes from flood areas that hydrologists judged non-flood), DisasterClassification 88.2% (social media), roadway flooding 85.2% (27 test images only), FloodIMG 90.2% and Flood10k 90.4%. Easy negatives are almost always correct: Intel 100.0%, Places365 98.9% and the fixed river cameras 97.8% (only 45 test images).
* **False alarms at the 0.254 threshold** (284; by source, from `test_predictions.csv`): ATLANTIS 69, Places365 66, Weather 45, Flood10k 42, RIWA 28, DisasterClassification 17, European Flood 10, FloodIMG 3, Intel 3, fixed cameras 1.
* **Missed floods** (100 when counted from the probabilities stored in `test_predictions.csv`, against 99 in the log; one borderline image is affected by rounding in the CSV): FloodIMG 45, Flood10k 33, CrisisMMD 7, CDD 4, roadway 3, MEDIC 3, DisasterClassification 2, Kabeer 2, ATLANTIS 1.
* **Label noise is a large part of the measured error.** Figures {{fig:fa}} and {{fig:mf}} (Chapter 8) show the 40 most confident errors of each kind. By visual inspection, roughly a third of the top-40 "false alarms" show real flood water inside sources labelled non-flood (for example Weather "rain" photos of flooded streets, flooded gardens in ATLANTIS, indoor flooding in Flood10k). More than half of the top-40 "missed floods" show no flooding: a social-media text post, dams, coastlines, a well, normal landscapes and snow. This is a one-person visual judgement and **Not verified** by a second reviewer. It means the true error rate is probably lower than measured, and the 770 images held for manual review should be reviewed.

## INT8 quantisation results

| Model / variant | Size MB | ms (4 thr.) | AUC | F1 | FPR\@95 | Agree |
|--------------------------|---------------|-------------|-----------------|---------------|---------------|-------|
| EffB0, MinMax | 15.29 -> 4.58 | 3.80 -> 4.43 | 0.9814 -> 0.9373 | 0.915 -> 0.758 | 4.1% -> 29.7% | 88.2% |
| EffB0, Entropy | 15.29 -> 4.58 | 2.96 -> 4.33 | 0.9814 -> 0.9373 | 0.915 -> 0.758 | 4.1% -> 29.7% | 88.2% |
| EffB0, Percentile | 15.29 -> 4.58 | 3.79 -> 4.39 | 0.9814 -> 0.9690 | 0.915 -> 0.850 | 4.1% -> 11.6% | 93.6% |
| EffB0, Perc. + dw float | 15.29 -> 4.95 | 4.10 -> 4.38 | 0.9814 -> 0.9709 | 0.915 -> 0.858 | 4.1% -> 11.0% | 93.6% |
| MNv3-S, Percentile | 5.81 -> 1.77 | 1.52 -> 1.12 | 0.9796 -> 0.7010 | 0.885 -> 0.446 | 8.4% -> 89.1% | 79.3% |
| MNv3-S, Perc. + dw float | 5.81 -> 1.88 | 1.26 -> 1.44 | 0.9796 -> 0.7094 | 0.885 -> 0.443 | 8.4% -> 79.4% | 77.1% |
| MNv3-L, Perc. + dw float | 16.03 -> 4.65 | 3.34 -> 2.60 | 0.9813 -> 0.9784 | 0.897 -> 0.875 | 5.5% -> 9.5% | 96.0% |
| **ResNet-18, Percentile** | **42.63 -> 10.78** | **6.05 -> 2.21** | **0.9804 -> 0.9804** | **0.897 -> 0.897** | **6.9% -> 7.2%** | **99.5%** |

Table: INT8 vs FP32 ONNX on the test set (from `runs/*/int8_*/int8_report.json`). Each cell shows FP32 -> INT8. F1 at the max-F1 threshold; FPR at the 95%-recall threshold; thresholds re-chosen on validation per model; "Agree" = same decision at 0.5. Latency is batch 1 on this desktop CPU, limited to 4 threads. {#tbl:int8}

![FP32 vs INT8 on the test set: F1 and false-positive rate at 95% recall (Entropy omitted because it is identical to MinMax).](figures/int8_comparison.png){#fig:int8 width=100%}

**Interpretation.**

* **Post-training INT8 suits classic convolutional networks, but not the "mobile" architectures in this set-up.** ResNet-18 (plain 3x3 convolutions and ReLU) lost nothing measurable. EfficientNet-B0 (SiLU and squeeze-and-excitation) and MobileNetV3 (hard-swish and squeeze-and-excitation) lost a lot. MobileNetV3-Small became unusable.
* **On this desktop CPU, INT8 was not faster for EfficientNet-B0** (4.4 vs 3.8 ms). Only ResNet-18 sped up clearly (2.7x). Speed on the Raspberry Pi's ARM CPU may be different and **must be measured on the Pi** (T11).
* **The FP32 ONNX numbers in Table {{tbl:int8}} differ slightly from Tables {{tbl:bench}}-{{tbl:rec95}}.** Those were measured in PyTorch with bfloat16 on the GPU; Table {{tbl:int8}} uses float32 ONNX Runtime on the CPU, with thresholds re-chosen on validation.
* **Deployment options** (decision pending): (a) EfficientNet-B0 in FP32 ONNX (15.3 MB, best accuracy) if its Pi latency is acceptable; (b) ResNet-18 INT8 (10.8 MB, accuracy equal to its FP32 version, fastest on CPU), which, however, raises 473 vs 284 false alarms at 95% recall compared with FP32 EfficientNet-B0; (c) quantisation-aware training of EfficientNet-B0 to recover its INT8 accuracy (**Not done**).

## Comparison with expected outcomes

| Expected | Outcome |
|---|---|
| Clean, leak-free, reproducible dataset | Achieved and verified (T3-T6) |
| Several lightweight models benchmarked | Achieved: 4 architectures |
| Thresholds chosen experimentally | Candidates computed on validation; final choice pending |
| Edge-optimised model | ONNX for all four; INT8 lossless only for ResNet-18 |
| Pi resource measurements | Not done |
| Comparison with the existing SigLIP model | Not done (the test set is prepared for it: 0 `ref_seen`) |

Table: Expected vs actual outcomes {#tbl:expected}

# Errors, Challenges and Troubleshooting

Every significant error recorded in the session transcripts is listed below, with its cause, how it was diagnosed, the fix and how the fix was verified.

## Kaggle CLI crashed on start (28 Nov)

* **Error:** `ModuleNotFoundError: No module named 'six'`, raised from `kaggle/models/upload_file.py`.
* **Cause:** the installed `kaggle` package imports `six`, which was missing from the virtual environment. As a result, none of the Kaggle downloads had worked.
* **Fix:** `.venv/bin/pip install six`.
* **Verification:** the Intel dataset then downloaded (17,034 labelled images).

## The PyTorch wheel was too new for the driver (28 Nov)

* **Error:** `The NVIDIA driver on your system is too old (found version 12080)`.
* **Cause:** the default PyPI wheel targets a newer CUDA than driver 570 / CUDA 12.8 supports.
* **Fix:** reinstall from `https://download.pytorch.org/whl/cu128`. Upgrading the driver on a shared PC was deliberately avoided.
* **Verification:** a GPU matmul test ran; Appendix C.2.

## curl certificate error (28 Nov)

* **Error:** `curl: (77) error setting certificate file: /home/innovationlab/anaconda3/ssl/cacert.pem`.
* **Cause:** the environment points curl at another user's Anaconda certificate file.
* **Fix:** pass `--cacert /etc/ssl/certs/ca-certificates.crt` (and `SSL_CERT_FILE`, `GIT_SSL_CAINFO`). The shared machine's settings were left unchanged.
* **Verification:** the Mendeley API and download worked (`Flood10k.zip: OK`).

## Places365 fetcher read the wrong parquet column (28 Nov)

* **Error:** `TypeError: can only concatenate str (not "int") to str` in `for lab in range(st.min, st.max + 1)`.
* **Cause:** the image struct occupies two physical parquet columns, so the fixed column index pointed at `image.path` (strings) instead of `label`.
* **Fix:** look up the column by name.
* **Verification:** all 15,200 images were fetched (230 MB).

## transformers 5 API change (28 Nov)

* **Problem:** `get_text_features` / `get_image_features` return an output object instead of a tensor in transformers 5.
* **Fix:** use `.pooler_output`, the projected 768-d embedding (`emb()` in `clip_audit.py`).
* **Verification:** CLIP scoring completed for all kept images.

## Blank tiles in review contact sheets (28 Nov)

* **Problem:** a review sheet of Weather images showed empty tiles.
* **Cause:** pass 2 of the prep had already deleted the dropped files from `data/processed`.
* **Fix:** the sheet was rebuilt from the original Weather files.

## Catalog merge clash (28 Nov)

* **Error:** `AttributeError: 'DataFrame' object has no attribute 'nonphoto'. Did you mean: 'nonphoto_x'?`
* **Cause:** the catalog already had a `nonphoto` column, so the pandas merge produced `nonphoto_x` / `nonphoto_y`.
* **Fix:** drop the old column before merging.

## CLIP called real weather photos "radar maps" (28 Nov)

* **Problem:** at the 0.8 cut-off, 127 Weather images were flagged as non-photos (mostly as "weather radar maps"). Visual inspection showed real hail and lightning photos.
* **Fix:** `NONPHOTO_EXEMPT = {"s9_weather"}`, with the reason documented in the code.

## ATLANTIS cloned into the wrong folder (28 Nov)

* **Problem:** a shell mistake cloned the ATLANTIS repository into the home folder.
* **Fix:** it was moved into `datasets/raw/atlantis`; nothing else was affected. `datasets/raw/atlantis/adk` (705 MB) is an unused copy that could be deleted.

## Path conversion error for the fixed-camera set (28 Nov)

* **Error:** `ValueError: 'datasets/raw/shrimantasatpati__flooded/Flooded/train/20190125_215542-SHOP2.jpg' is not in the subpath of '/home/faizan/Desktop/SAGE'`.
* **Cause:** the paths were already relative, so `Path.relative_to(ROOT)` failed.
* **Fix:** pass relative paths through unchanged.

## Kaggle rate limiting (28 Nov)

* **Problem:** HTTP 429 when listing dataset files.
* **Fix:** downloads were retried. The exact retry command is **Not available** in the extracted logs; the transcript summary records "Download five Kaggle flood datasets with retries" as completing successfully.

## Package installation timed out (5 Dec)

* **Problem:** `pip install onnx onnxruntime onnxscript scikit-learn matplotlib` exceeded the tool's 120 s limit and continued in the background. A first check showed `No module named 'sklearn'`.
* **Fix:** the command was run again in the foreground and finished with `Successfully installed ... onnxruntime-1.32.0 ... scikit-learn-1.9.1 ...`.

## Read-only array in the balanced sampler (5 Dec)

* **Error:** `ValueError: assignment destination is read-only`, at `w[m] = w[m] / w[m].sum()` in `balanced_sampler`.
* **Cause:** with pandas 3, `Series.to_numpy()` can return a read-only view.
* **Fix:** `w = np.array(df.source.map(...), dtype=float)  # writable copy`. The run folder was deleted and training was relaunched in tmux.
* **Verification:** both MobileNetV3 runs completed (`done` in the logs).

## ResNet has no `classifier` attribute (6 Dec)

* **Error:** `AttributeError: 'ResNet' object has no attribute 'classifier'`.
* **Cause:** `build_model()` assumed the MobileNet / EfficientNet layout.
* **Fix:** handle `model.fc` as well (Section 3.13). A `grep` confirmed there were no other places that assumed a `classifier` attribute.
* **Verification:** ResNet-18 trained, was tested and exported (`done`).

## Histogram calibration needs equal batches (6 Dec)

* **Error:** `ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions`, in `onnxruntime/quantization/calibrate.py` (Percentile and Entropy methods).
* **Cause:** 600 calibration images in batches of 64 leave a final batch of 24, and the histogram collectors stack all batches into one array.
* **Fix:** a calibration loader with `batch_size=50, drop_last=True` (600 = 12 x 50).
* **Verification:** both methods ran to completion. The MinMax result had been produced before this change, with batches of 64, and was not re-run.

## Large INT8 accuracy loss (6 Dec)

This was a challenge rather than a crash: MinMax INT8 badly damaged EfficientNet-B0. It was diagnosed by measuring FP32-vs-INT8 agreement and metrics on the full test set, and addressed experimentally (Section 3.14). For the mobile architectures it is **not fully solved**; quantisation-aware training is the recommended next step.

# Final Proof and Evidence Gallery

This chapter collects the strongest visual evidence. All images are original files produced by the project. They were copied without changes into `report/figures/`, except where a caption says the figure was drawn for this report from project data. **No terminal screenshots were taken during the project.** Terminal evidence is given as verbatim log excerpts in Chapter 3 and Appendix B, and as re-captured console output in Appendix C.

![Confusion matrix of EfficientNet-B0 on the test set at its max-F1 threshold (original file `runs/efficientnet_b0/confusion_matrix.png`, generated by `train_classifier.py` on 6 Dec 2026).](figures/cm_efficientnet_b0.png){#fig:cmeff width=48%}

![ROC and precision-recall curves of EfficientNet-B0 on the test set (original file `runs/efficientnet_b0/curves.png`).](figures/curves_efficientnet_b0.png){#fig:roceff width=95%}

![Confusion matrix of MobileNetV3-Large (original `runs/mobilenet_v3_large/confusion_matrix.png`, 5 Dec 2026).](figures/cm_mobilenet_v3_large.png){#fig:cmmnl width=48%}

![Confusion matrix of MobileNetV3-Small (original `runs/mobilenet_v3_small/confusion_matrix.png`, 5 Dec 2026).](figures/cm_mobilenet_v3_small.png){#fig:cmmns width=48%}

![Confusion matrix of ResNet-18 (original `runs/resnet18/confusion_matrix.png`, 6 Dec 2026).](figures/cm_resnet18.png){#fig:cmrn width=48%}

![Sample contact sheet of the fixed river-camera source (file `sample_s11_fixedcam_non_flood.jpg` in `data/review/`, written by `prepare_dataset.py`). These high-water frames, with the water still inside the channel, were labelled non-flood and are the closest images to the planned Pi camera view.](figures/sample_s11_fixedcam_non_flood.jpg){#fig:fixedcam width=95%}

![Sample of the Places365 normal-scene negatives (`data/review/sample_s5_places_non_flood.jpg`).](figures/sample_s5_places_non_flood.jpg){#fig:places width=90%}

![Sample of FloodIMG flood images (`data/review/sample_s0_floodimg_flood.jpg`).](figures/sample_s0_floodimg_flood.jpg){#fig:floodimg width=90%}

![Sample of MEDIC flood images, mostly South Asian floods (`data/review/sample_s14_medic_flood.jpg`).](figures/sample_s14_medic_flood.jpg){#fig:medic width=90%}

![Near-duplicate pairs at pHash distance 3-4 (`data/review/near_dup_pairs_d3-4.jpg`), used to check by eye that the `NEAR_DUP = 4` threshold only merges true copies.](figures/near_dup_pairs_d3-4.jpg){#fig:neardup width=80%}

![Pictures whose copies carried conflicting labels across datasets; all copies were removed (`data/review/label_conflicts.jpg`).](figures/label_conflicts.jpg){#fig:conflicts width=80%}

![The 40 most confident false alarms of EfficientNet-B0 at the 0.254 threshold (generated for this report from `runs/efficientnet_b0/test_predictions.csv`; label = flood probability and source). Several show real flood water in sources labelled non-flood.](figures/errors_false_alarms.jpg){#fig:fa width=98%}

![The 40 most confident missed floods of EfficientNet-B0 at the 0.254 threshold (generated for this report from `test_predictions.csv`). Many do not show flooding: a text post, dams, coasts, landscapes.](figures/errors_missed_floods.jpg){#fig:mf width=98%}

![Use case diagram (screenshot of the SRS, 29 Nov 2026). Design only.](figures/srs_use_case.png){#fig:usecase width=72%}

![Level-1 data flow diagram (screenshot of the SRS, 29 Nov 2026). Design only.](figures/srs_dfd_level1.png){#fig:dfd width=78%}

![Sequence from flood photo to acknowledged alert (screenshot of the SRS, 29 Nov 2026). Design only.](figures/srs_sequence.png){#fig:seq width=72%}

# Conclusion and Future Work

## What was accomplished

1. **A combined flood / non-flood dataset of 58,924 images from 15 contributing sources** (16 examined). It was de-duplicated across datasets (exact and perceptual hashes), cleaned with CLIP, split by group with verified absence of leakage, and is fully traceable through `catalog.csv`. It can be rebuilt with three commands.
2. **Original findings about public data:** DisasterClassification leaks 455 of its 534 test images from its train split, so the published 95.6% SigLIP result is inflated. Several Kaggle "flood" datasets are re-uploads of FloodIMG. One "flooded" dataset is actually normal high water in a channel.
3. **Four ImageNet-pretrained architectures benchmarked** under identical conditions. **EfficientNet-B0 was best:** test accuracy 96.3%, F1 0.914, FPR 2.2% at the max-F1 threshold; at 95% recall, 4.2% FPR (284 false alarms out of 6,847 normal images).
4. **ONNX export verified for all four models** (maximum difference from PyTorch at most 8.3e-6).
5. **An INT8 study:** post-training INT8 is lossless for ResNet-18 (99.5% agreement, 4x smaller, 2.7x faster on CPU), but harmful for EfficientNet-B0 and MobileNetV3.

## Were the objectives achieved?

The ML objectives O1-O3 are met on the GPU PC, apart from the final threshold decision. O4 is met for ONNX and partly for INT8; TFLite was not attempted. O5-O7 (Pi deployment, LoRa, backend, dashboard, security implementation, edge and system metrics) have **not started beyond design** (Table {{tbl:objectives}}).

## Limitations

* One run per model (seed 42), so there are no confidence intervals.
* Label noise in both classes (Section 6.4), and the 770 held-back images have not been reviewed.
* Most training images are internet photos, not frames from a fixed camera. Only 303 fixed-camera images are included.
* All latency numbers are from a desktop i9 CPU and are **not** Raspberry Pi results.
* The SigLIP baseline has not been evaluated yet.
* The binary model cannot warn *before* overflow (the water-level extension is not implemented).

## Missing evidence

No terminal or application screenshots were captured during the work. The laptop-era scripts, `splits.csv` and logs are not on the GPU PC. The exact Kaggle retry command was not preserved. See `report/MISSING_EVIDENCE.md`.

## Future work (in priority order)

1. Measure FP32 ONNX EfficientNet-B0, MobileNetV3-Large and ResNet-18 INT8 on the Raspberry Pi 3: latency, CPU, RAM, temperature, power.
2. Evaluate the SigLIP baseline on our test set (0 `ref_seen` images).
3. Review the 770 held-back images in `label_review.html`, rebuild and retrain; fix obvious label noise found in the error galleries.
4. Repeat the benchmark with 3 seeds and report mean and spread.
5. Quantisation-aware training (or TFLite with full-integer conversion) for EfficientNet-B0.
6. Implement the Pi capture loop with the 3-frame rule, the HMAC-signed LoRa frame, the backend verification, the dashboard and the lab attack tests from the SRS.
7. The water-segmentation early-warning extension.
8. Revoke the exposed Kaggle token.

# References and Appendices

## Datasets and models

* FloodIMG: Clemson HHR, *flooding-image-dataset*, Kaggle `hhrclemson/flooding-image-dataset`.
* Sazara, C., Cetin, M., Iftekharuddin, K. M. (2019). Detecting floodwater on roadways from image data with handcrafted features and deep transfer learning. *IEEE ITSC*, 804-809. Kaggle `saurabhshahane/roadway-flooding-image-dataset`.
* Odebode, A., Milburn, J. (2025). *Flood10k*. Mendeley Data, doi 10.17632/4sgcd7zdsp.1, CC BY-NC 4.0.
* TheNetherWatcher/DisasterClassification, Hugging Face dataset.
* Bansal, P. *Intel Image Classification*, Kaggle `puneet6060/intel-image-classification`.
* Zhou, B. et al. (2017). Places: A 10 million image database for scene recognition. *IEEE TPAMI*. Subset from HF `ljnlonoljpiljm/places365-256px`.
* Erfani, S. M. H. et al. (2022). ATLANTIS: A benchmark for semantic segmentation of waterbody images. *Environmental Modelling & Software*. GitHub `smhassanerfani/atlantis`.
* Barz, B. et al. (2018). Enhancing flood impact analysis using interactive retrieval of social media images. *Archives of Data Science*. GitHub `cvjena/eu-flood-dataset`.
* RIWA river water segmentation, Kaggle `franzwagner/river-water-segmentation-dataset`, CC BY-NC 4.0.
* Weather image recognition, Kaggle `jehanbhathena/weather-dataset`, CC0.
* Kaggle `kabeer2004`, `shrimantasatpati/flooded`, `varpit94/disaster-images-dataset`, `alex1994/natural-disaster-image-dataset`.
* Alam, F. et al. (2022/23). MEDIC: a multi-task learning dataset for disaster image classification. Zenodo 6625120, CC BY 4.0.
* Alam, F., Ofli, F., Imran, M. (2018). CrisisMMD: Multimodal Twitter datasets from natural disasters. *ICWSM*. HF `QCRI/CrisisMMD`.
* Radford, A. et al. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML*. `openai/clip-vit-large-patch14`.
* prithivMLmods/Flood-Image-Detection (SigLIP), Hugging Face model.

## Architectures and methods

* Howard, A. et al. (2019). Searching for MobileNetV3. *ICCV*.
* Tan, M., Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.
* He, K. et al. (2016). Deep residual learning for image recognition. *CVPR*.
* Loshchilov, I., Hutter, F. (2019). Decoupled weight decay regularization (AdamW). *ICLR*.
* Jacob, B. et al. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. *CVPR*.
* PyTorch / torchvision documentation, https://pytorch.org/docs ; ONNX Runtime quantisation guide, https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
* Lo, S.-W. et al. (2015). Visual sensing for urban flood monitoring. *Sensors* 15(8). (Scope document literature review.)

## Appendix A: Project documents

* Scope Document v1.2 (`AI-Based Flood Detection and Monitoring System - Scope Document.docx`), Title Defense slides (`FYP - Title Defense.pptx`).
* SAGE Software Requirements Specification (Claude Doc, 29 Nov 2026). Online document; not exported into the project folder.

## Appendix B: Log excerpts

Final test results as printed in each `runs/<arch>/train.log`:

```
efficientnet_b0
[14:44:42] best epoch: 13 (val AP 0.9603)
[14:44:44] thresholds chosen on val: {'default_0.5': 0.5, 'max_f1': 0.6959583163261414, 'recall_95': 0.25349125266075134}
[14:44:58] TEST @ default_0.5 (0.500): acc 0.9614  P 0.8953  R 0.9272  F1 0.9110  FPR 0.0294  FNR 0.0728  {'tn': 6646, 'fp': 201, 'fn': 135, 'tp': 1719}
[14:44:58] TEST @ max_f1 (0.696): acc 0.9633  P 0.9187  R 0.9083  F1 0.9135  FPR 0.0218  FNR 0.0917  {'tn': 6698, 'fp': 149, 'fn': 170, 'tp': 1684}
[14:44:58] TEST @ recall_95 (0.254): acc 0.9560  P 0.8607  R 0.9466  F1 0.9016  FPR 0.0415  FNR 0.0534  {'tn': 6563, 'fp': 284, 'fn': 99, 'tp': 1755}
[14:44:58] TEST AUC 0.9814  AP 0.9546
[14:45:01] ONNX: {'onnx_file': 'runs/efficientnet_b0/model.onnx', 'size_mb': 15.289689064025879, 'images_compared': 256,
           'max_abs_prob_diff': 7.659196853637695e-06, 'argmax_agreement': 1.0, 'passed': True, 'cpu_latency_ms_batch1_this_pc': 2.3193797199928667}

resnet18
[14:51:10] best epoch: 14 (val AP 0.9533)
[14:51:16] TEST @ max_f1 (0.635): acc 0.9561  P 0.8966  R 0.8975  F1 0.8970  FPR 0.0280  FNR 0.1025  {'tn': 6655, 'fp': 192, 'fn': 190, 'tp': 1664}
[14:51:16] TEST @ recall_95 (0.210): acc 0.9354  P 0.7887  R 0.9520  F1 0.8627  FPR 0.0691  FNR 0.0480  {'tn': 6374, 'fp': 473, 'fn': 89, 'tp': 1765}
[14:51:16] TEST AUC 0.9804  AP 0.9448
[14:51:19] ONNX: {... 'size_mb': 42.630242347717285, 'max_abs_prob_diff': 1.0728836059570312e-06, 'argmax_agreement': 1.0, 'passed': True, ...}

mobilenet_v3_small
[15:38:03] TEST @ max_f1 (0.637): acc 0.9505  P 0.8852  R 0.8819  F1 0.8835  FPR 0.0310  FNR 0.1181  {'tn': 6635, 'fp': 212, 'fn': 219, 'tp': 1635}
[15:38:03] TEST @ recall_95 (0.155): acc 0.9253  P 0.7595  R 0.9504  F1 0.8443  FPR 0.0815  FNR 0.0496  {'tn': 6289, 'fp': 558, 'fn': 92, 'tp': 1762}
[15:38:03] TEST AUC 0.9797  AP 0.9430
[15:38:05] ONNX: {... 'size_mb': 5.80814266204834, 'max_abs_prob_diff': 8.285045623779297e-06, 'argmax_agreement': 1.0, 'passed': True, ...}
```

INT8 console summary for ResNet-18 (from `quantize_int8.py`; reformatted from `int8_report.json`):

```
                          fp32      int8
size MB                  42.63     10.78
ms / image, 4 thr         6.05      2.21
ms / image, 1 thr        21.31      6.72
test AUC                0.9804    0.9804
test AP                 0.9449    0.9434
F1 @ max_f1             0.8970    0.8971
FPR @ rec95             0.0686    0.0716
same decision at 0.5             99.47%
```

## Appendix C: Console output captured for this report (6 Dec 2026)

These files were produced by running the commands shown on 6 Dec 2026 at about 15:11 PKT. They are stored in `report/evidence/`.

### C.1 System

```
EVIDENCE:01_system.txt
```

### C.2 Python environment

```
EVIDENCE:02_python_env.txt
```

### C.3 Dataset verification

```
EVIDENCE:03_dataset_verification.txt
```

## Appendix D: Source files

All scripts are in `~/Desktop/SAGE/scripts/` (1,508 lines in total) and are the authoritative reference for every parameter in this report: `prepare_dataset.py` (763), `train_classifier.py` (363), `quantize_int8.py` (170), `clip_audit.py` (134) and `fetch_places365.py` (78). The report's own figure script is `report/tools/make_figures.py`, and the build script is `report/tools/build_report.py`.
