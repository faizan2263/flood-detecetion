"""Build the report figures from the project's own result files (no numbers are typed in by hand,
except the dataset-version history, which comes from CLAUDE.md / the session logs)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "report" / "figures"
RUNS = ROOT / "runs"
MODELS = ["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0", "resnet18"]
NICE = {"mobilenet_v3_small": "MobileNetV3-Small", "mobilenet_v3_large": "MobileNetV3-Large",
        "efficientnet_b0": "EfficientNet-B0", "resnet18": "ResNet-18"}
C_FLOOD, C_NON = "#2F6DB5", "#B8C4D6"
COL = {"mobilenet_v3_small": "#7A9CC6", "mobilenet_v3_large": "#2F6DB5", "efficientnet_b0": "#D9822B",
       "resnet18": "#6B6B6B"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "figure.dpi": 100})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ dataset
splits = pd.read_csv(ROOT / "data" / "splits.csv")
rep = json.load(open(ROOT / "data" / "prep_report.json"))
names = {"s0_floodimg": "FloodIMG", "s1_roadway": "Roadway flooding", "s2_flood10k": "Flood10k",
         "s3_disastercls": "DisasterClassification", "s4_intel": "Intel scenes", "s5_places": "Places365 subset",
         "s6_atlantis": "ATLANTIS", "s7_euflood": "European Flood 2013", "s8_riwa": "RIWA rivers",
         "s9_weather": "Weather", "s10_floodimgds": "Kabeer flood images", "s11_fixedcam": "Fixed river cameras",
         "s12_cdd": "CDD water disaster", "s14_medic": "MEDIC", "s15_crisismmd": "CrisisMMD"}
ct = pd.crosstab(splits.source, splits.label).reindex(columns=["flood", "non_flood"], fill_value=0)
ct["total"] = ct.sum(axis=1)
ct = ct.sort_values("total")
fig, ax = plt.subplots(figsize=(7.2, 4.6))
y = range(len(ct))
ax.barh(y, ct.flood, color=C_FLOOD, label="flood")
ax.barh(y, ct.non_flood, left=ct.flood, color=C_NON, label="non-flood")
for i, (f, n) in enumerate(zip(ct.flood, ct.non_flood)):
    ax.text(f + n + 150, i, f"{f + n:,}", va="center", fontsize=7.5)
ax.set_yticks(list(y), [f"{names.get(s, s)} ({s.split('_')[0]})" for s in ct.index])
ax.set_xlabel("images kept in the final dataset (v4)")
ax.set_xlim(0, ct.total.max() * 1.13)
ax.legend(frameon=False, loc="lower right")
ax.set_title(f"Images kept per source: {len(splits):,} in total "
             f"({int((splits.label == 'flood').sum()):,} flood / {int((splits.label == 'non_flood').sum()):,} non-flood)")
save(fig, "dataset_sources.png")

dr = pd.Series(rep["dropped_by_reason"]).sort_values()
labels = {"near_dup": "near duplicate (pHash)", "exact_dup": "exact duplicate (SHA-256)", "non_photo": "non-photo (CLIP)",
          "weak_unconfirmed": "weak label not confirmed by CLIP", "suspect_label": "suspect label (held for review)",
          "bad_aspect": "aspect ratio > 3", "unsupported_format.svg": "SVG file", "too_small": "side < 100 px",
          "label_conflict": "copies with conflicting labels", "graphic_or_flat": "flat graphic (< 64 colours)",
          "unsupported_format.gif": "GIF file"}
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.barh([labels.get(k, k) for k in dr.index], dr.values, color="#8A6FB0")
for i, v in enumerate(dr.values):
    ax.text(v + 60, i, f"{v:,}", va="center", fontsize=7.5)
ax.set_xlim(0, dr.max() * 1.15)
ax.set_xlabel("candidate images removed")
ax.set_title(f"Why images were removed: {rep['candidates']:,} candidates -> {rep['kept']:,} kept "
             f"({rep['candidates'] - rep['kept']:,} removed)")
save(fig, "dataset_drop_reasons.png")

# dataset versions (numbers recorded in CLAUDE.md after each build)
ver = pd.DataFrame({"version": ["v1 (5 sources)", "v2 (+Places365, CLIP)", "v3 (+ATLANTIS, EU, RIWA, Weather)",
                                "v4 (+6 flood sources)"],
                    "flood": [9729, 9405, 9562, 12269], "non_flood": [21759, 33458, 46117, 46655]})
fig, ax = plt.subplots(figsize=(7.2, 2.9))
x = range(len(ver))
ax.bar([i - 0.2 for i in x], ver.flood, 0.4, color=C_FLOOD, label="flood")
ax.bar([i + 0.2 for i in x], ver.non_flood, 0.4, color=C_NON, label="non-flood")
for i, r in ver.iterrows():
    ax.text(i - 0.2, r.flood + 600, f"{r.flood:,}", ha="center", fontsize=7.5)
    ax.text(i + 0.2, r.non_flood + 600, f"{r.non_flood:,}", ha="center", fontsize=7.5)
ax.set_xticks(list(x), ver.version, fontsize=8)
ax.set_ylabel("images kept")
ax.set_ylim(0, 52000)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Growth of the combined dataset over the four builds (28 Nov 2026)")
save(fig, "dataset_versions.png")

# split composition
sp = pd.crosstab(splits.split, splits.label).reindex(["train", "val", "test"])
fig, ax = plt.subplots(figsize=(5.2, 2.5))
ax.barh(sp.index, sp.flood, color=C_FLOOD, label="flood")
ax.barh(sp.index, sp.non_flood, left=sp.flood, color=C_NON, label="non-flood")
for i, (s, r) in enumerate(sp.iterrows()):
    ax.text(r.flood + r.non_flood + 300, i, f"{r.flood + r.non_flood:,}  ({r.flood / (r.flood + r.non_flood):.1%} flood)",
            va="center", fontsize=7.5)
ax.invert_yaxis()
ax.set_xlim(0, 56000)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Train / validation / test split (group-aware, stratified)")
save(fig, "dataset_split.png")

# ------------------------------------------------------------------ training curves
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
for m in MODELS:
    h = pd.read_csv(RUNS / m / "history.csv")
    axs[0].plot(h.epoch, h.train_loss, color=COL[m], label=NICE[m])
    axs[1].plot(h.epoch, h.val_ap, color=COL[m])
    best = h.val_ap.idxmax()
    axs[1].plot(h.epoch[best], h.val_ap[best], "o", color=COL[m], ms=4)
    axs[2].plot(h.epoch, h.train_acc, color=COL[m], ls="--")
    axs[2].plot(h.epoch, h.val_acc, color=COL[m])
axs[0].set_title("training loss\n"); axs[1].set_title("validation AP\n(dot = best epoch)")
axs[2].set_title("accuracy\n(dashed train, solid val)")
for a in axs:
    a.set_xlabel("epoch"); a.grid(alpha=0.3)
axs[0].legend(frameon=False, fontsize=7)
save(fig, "training_curves.png")

# ------------------------------------------------------------------ model comparison
rows = []
for m in MODELS:
    t = json.load(open(RUNS / m / "test_metrics.json"))
    o = json.load(open(RUNS / m / "onnx_check.json"))
    a = t["at_threshold"]
    rows.append(dict(model=NICE[m], key=m, f1=a["max_f1"]["f1"], acc=a["max_f1"]["accuracy"],
                     fpr95=a["recall_95"]["false_positive_rate"], fp95=a["recall_95"]["confusion_matrix"]["fp"],
                     size=o["size_mb"], ms=o["cpu_latency_ms_batch1_this_pc"], ap=t["test_ap"], auc=t["test_auc"]))
cmp_ = pd.DataFrame(rows)
cmp_.to_csv(FIG.parent / "model_comparison.csv", index=False)
fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.6))
for ax, col, title, fmt in ((axs[0], "f1", "F1 at max-F1 threshold\n(higher is better)", "{:.3f}"),
                            (axs[1], "fpr95", "false-positive rate at\n95% flood recall (lower is better)", "{:.1%}"),
                            (axs[2], "size", "ONNX file size, MB", "{:.1f}"),
                            (axs[3], "ms", "CPU ms / image (desktop,\nbatch 1, onnxruntime)", "{:.1f}")):
    ax.bar(range(4), cmp_[col], color=[COL[k] for k in cmp_.key])
    for i, v in enumerate(cmp_[col]):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(4), ["MNv3\nSmall", "MNv3\nLarge", "Eff\nB0", "Res\nNet18"], fontsize=7)
    ax.set_title(title, fontsize=8.5)
axs[0].set_ylim(0.85, 0.93)
save(fig, "model_comparison.png")

# per-source accuracy of the selected model
t = json.load(open(RUNS / "efficientnet_b0" / "test_metrics.json"))["per_source_at_max_f1"]
ps = pd.DataFrame(t).T.sort_values("accuracy")
fig, ax = plt.subplots(figsize=(7.2, 3.6))
colors = ["#C0504D" if a < 0.9 else "#7A9CC6" for a in ps.accuracy]
ax.barh([f"{names.get(s, s)}  (n={int(r.n)}, flood={int(r.n_flood)})" for s, r in ps.iterrows()], ps.accuracy, color=colors)
for i, (a, e) in enumerate(zip(ps.accuracy, ps.errors)):
    ax.text(a + 0.003, i, f"{a:.1%}  ({int(e)} err.)", va="center", fontsize=7)
ax.set_xlim(0.7, 1.1)
ax.set_xlabel("test accuracy at the max-F1 threshold (0.696)")
ax.set_title("EfficientNet-B0: test accuracy per source (red: below 90%)")
save(fig, "per_source_effb0.png")

# ------------------------------------------------------------------ INT8
qrows = []
for m in MODELS:
    for d in sorted((RUNS / m).glob("int8_*")):
        f = d / "int8_report.json"
        if not f.exists():
            continue
        r = json.load(open(f))
        tag = d.name.replace("int8_", "")
        qrows.append(dict(model=NICE[m], variant=tag, fp32_f1=r["fp32"]["test"]["max_f1"]["f1"],
                          int8_f1=r["int8"]["test"]["max_f1"]["f1"],
                          fp32_fpr95=r["fp32"]["test"]["recall_95"]["false_positive_rate"],
                          int8_fpr95=r["int8"]["test"]["recall_95"]["false_positive_rate"],
                          fp32_auc=r["fp32"]["test_auc"], int8_auc=r["int8"]["test_auc"],
                          fp32_mb=r["fp32"]["size_mb"], int8_mb=r["int8"]["size_mb"],
                          agree=r["test_agreement"]["same_decision_at_0.5"],
                          fp32_ms4=r["fp32"]["latency_ms_this_pc_4_threads"], int8_ms4=r["int8"]["latency_ms_this_pc_4_threads"]))
q = pd.DataFrame(qrows)
q = q[q.variant != "entropy"].reset_index(drop=True)  # entropy gave byte-identical metrics to minmax (see report)
q.to_csv(FIG.parent / "int8_comparison.csv", index=False)
print(q.to_string())
if len(q):
    lab = [f"{r.model}\n{r.variant.replace('_dwfloat', ' + dw float')}" for r in q.itertuples()]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.9))
    x = range(len(q))
    axs[0].bar([i - 0.2 for i in x], q.fp32_f1, 0.4, color="#7A9CC6", label="FP32")
    axs[0].bar([i + 0.2 for i in x], q.int8_f1, 0.4, color="#C0504D", label="INT8")
    axs[0].set_title("F1 at max-F1 threshold\n(test, higher is better)")
    axs[1].bar([i - 0.2 for i in x], q.fp32_fpr95, 0.4, color="#7A9CC6", label="FP32")
    axs[1].bar([i + 0.2 for i in x], q.int8_fpr95, 0.4, color="#C0504D", label="INT8")
    axs[1].set_title("false-positive rate at 95% recall\n(test, lower is better)")
    for a in axs:
        a.set_xticks(list(x), lab, fontsize=6, rotation=35, ha="right")
    axs[0].set_ylim(0, 1.05)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "int8_comparison.png", dpi=200); plt.close(fig); print("wrote int8_comparison.png")


# ------------------------------------------------------------------ flowcharts
def flow(steps, name, title, cols, w=2.25, h=0.95, note=None):
    rows_ = (len(steps) + cols - 1) // cols
    fig, ax = plt.subplots(figsize=(cols * (w + 0.45) + 0.2, rows_ * (h + 0.55) + 0.6))
    ax.set_xlim(0, cols * (w + 0.45)); ax.set_ylim(-rows_ * (h + 0.55), 0.5); ax.axis("off")
    pos = []
    for i, (head, body, kind) in enumerate(steps):
        r, c = divmod(i, cols)
        if r % 2:
            c = cols - 1 - c          # snake layout
        x0 = 0.2 + c * (w + 0.45); y0 = -r * (h + 0.55) - h
        fc = {"io": "#E6EEF8", "proc": "#F2F2F2", "check": "#FBE9D7", "out": "#E3F1E3"}[kind]
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec="#555555", lw=0.8))
        ax.text(x0 + w / 2, y0 + h - 0.2, f"{i + 1}. {head}", ha="center", va="top", fontsize=8.2, weight="bold")
        ax.text(x0 + w / 2, y0 + h - 0.45, body, ha="center", va="top", fontsize=6.8, linespacing=1.25)
        pos.append((x0, y0))
    for i in range(len(pos) - 1):
        (xa, ya), (xb, yb) = pos[i], pos[i + 1]
        if abs(ya - yb) < 1e-6:
            if xb > xa:
                s, e = (xa + w, ya + h / 2), (xb, yb + h / 2)
            else:
                s, e = (xa, ya + h / 2), (xb + w, yb + h / 2)
        else:
            s, e = (xa + w / 2, ya), (xb + w / 2, yb + h)
        ax.annotate("", e, s, arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.9))
    ax.text(0.2, 0.3, title, fontsize=9.5, weight="bold", va="center")
    save(fig, name)


flow([
    ("Read sources", "16 sources read straight from\nzip / parquet / folders\n(no full unpacking)", "io"),
    ("Map labels", "each source's classes ->\nflood / non_flood\n(ATLANTIS from masks)", "proc"),
    ("Basic cleaning", "drop unreadable, SVG/GIF,\n<100 px, aspect >3,\n<64 colours", "check"),
    ("Resize + save", "longest side <= 512 px,\nJPEG in data/processed/\n<label>/", "proc"),
    ("Exact duplicates", "SHA-256 of file bytes\n-> keep one copy", "check"),
    ("Near duplicates", "64-bit pHash (+ mirror),\nHamming <= 4 -> same picture;\nlabel conflicts dropped", "check"),
    ("CLIP audit", "ViT-L/14 zero-shot: non-photo\nprob., flood score, 768-d\nembedding (pass 2 only)", "check"),
    ("Grouping", "pHash <= 8 or CLIP cos >= 0.95\n-> same group (never split\nacross train/val/test)", "proc"),
    ("Split 70/15/15", "group-aware, stratified by\nlabel x source; DisasterCls\ntrain/val copies -> train/val", "proc"),
    ("Write + verify", "splits.csv, catalog.csv,\nprep_report.json; every path\nmust exist and open", "out"),
], "pipeline_dataset.png", "Dataset preparation pipeline (scripts/prepare_dataset.py + clip_audit.py)", cols=5)

flow([
    ("Load splits.csv", "stop if any path is missing;\n41,600 / 8,623 / 8,701 images", "io"),
    ("Balanced sampler", "50% flood / 50% non-flood\ndraws; Intel weight x0.35", "proc"),
    ("Augment", "low-res, random crop, flip,\ncolour jitter, grayscale\n-> 224x224, ImageNet norm.", "proc"),
    ("Fine-tune", "ImageNet weights, new 2-class\nhead; AdamW, cosine LR,\nbf16, 15 epochs", "proc"),
    ("Validate each epoch", "val AP; keep best.pt\n(highest val AP)", "check"),
    ("Choose thresholds", "on VALIDATION only:\n0.5, max-F1, 95% recall", "check"),
    ("Test once", "accuracy, P, R, F1, FPR, FNR,\nconfusion matrix, AUC, AP,\nper-source accuracy", "out"),
    ("Export ONNX", "softmax head, opset 17,\ncompare with PyTorch on\n256 test images", "out"),
    ("INT8 (PTQ)", "static QDQ, per-channel,\n600 train images to\ncalibrate", "proc"),
    ("Compare", "FP32 vs INT8 on val + test;\nsize, latency, agreement", "out"),
], "pipeline_training.png", "Training, evaluation and export pipeline (train_classifier.py + quantize_int8.py)", cols=5)
