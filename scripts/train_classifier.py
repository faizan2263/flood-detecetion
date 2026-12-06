"""
SAGE / FloodSafe - train a flood / non-flood classifier, evaluate it on the test set, export to ONNX.

    .venv/bin/python -I scripts/train_classifier.py --arch mobilenet_v3_large
    .venv/bin/python -I scripts/train_classifier.py --arch mobilenet_v3_small

Reads data/splits.csv (built by prepare_dataset.py). Writes everything to runs/<arch>/:
  train.log, history.csv            per-epoch loss / val metrics
  best.pt                           weights of the epoch with the best validation average precision
  thresholds.json                   alert thresholds chosen on VALIDATION (never on test)
  test_metrics.json                 accuracy, precision, recall, F1, FPR, FNR, confusion matrix, per source
  test_predictions.csv              flood probability for every test image (for failure analysis)
  confusion_matrix.png, curves.png  figures for the report
  model.onnx, onnx_check.json       exported model + check that ONNX output matches PyTorch

Design notes (why things are done this way):
- Class imbalance (non-flood is ~3.8x flood): a WeightedRandomSampler draws flood and non-flood
  equally often, so the loss is not dominated by the majority class.
- Intel images are 150 px and make up ~1/3 of non-flood. They get a lower sampling weight, and every
  training image may be randomly down-scaled ("low-res" augmentation) so blur is not a shortcut for "non-flood".
- Preprocessing at test / deployment time is a plain resize to 224x224 + ImageNet normalisation, so the
  Raspberry Pi can reproduce it exactly (see PREPROCESS in thresholds.json).
- Mixed precision: bfloat16 autocast on the GPU (no GradScaler needed with bf16).
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

ROOT = Path(__file__).resolve().parent.parent
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLASSES = ["non_flood", "flood"]          # index 1 = flood, the "positive" class
SOURCE_WEIGHT = {"s4_intel": 0.35}         # sampling down-weight for low-res Intel scenes


# ----------------------------------------------------------------------------- data
class RandomLowRes:
    """With probability p, shrink the image to 64-160 px and blow it back up (simulates low-res / blur)."""
    def __init__(self, p=0.25):
        self.p = p

    def __call__(self, im):
        if random.random() > self.p:
            return im
        s = random.randint(64, 160)
        w, h = im.size
        k = s / max(w, h)
        if k >= 1:
            return im
        small = im.resize((max(1, int(w * k)), max(1, int(h * k))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


def make_transforms(size):
    train = T.Compose([
        RandomLowRes(0.25),
        T.RandomResizedCrop(size, scale=(0.45, 1.0), ratio=(0.6, 1.67), antialias=True),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.35, 0.35, 0.25, 0.03),
        T.RandomGrayscale(0.05),
        T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD),
    ])
    evalt = T.Compose([
        T.Resize((size, size), antialias=True),
        T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD),
    ])
    return train, evalt


class ImageTable(Dataset):
    def __init__(self, df, tf):
        self.paths = [str(ROOT / p) for p in df.path]
        self.y = (df.label == "flood").astype(int).tolist()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        return self.tf(im), self.y[i]


def balanced_sampler(df):
    """Each class gets half of the draws; inside a class, images are weighted by source factor."""
    w = np.array(df.source.map(lambda s: SOURCE_WEIGHT.get(s, 1.0)), dtype=float)  # writable copy
    for lab in CLASSES:
        m = (df.label == lab).to_numpy()
        w[m] = w[m] / w[m].sum()
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(df), replacement=True)


# ----------------------------------------------------------------------------- model
def build_model(arch):
    ctor = getattr(torchvision.models, arch)
    weights = torchvision.models.get_model_weights(arch).DEFAULT       # ImageNet pretrained
    m = ctor(weights=weights)
    # Replace the 1000-class ImageNet output layer with 2 outputs: non_flood, flood.
    # MobileNet / EfficientNet keep it in m.classifier[-1]; ResNet keeps it in m.fc.
    if hasattr(m, "classifier"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    elif hasattr(m, "fc"):
        m.fc = nn.Linear(m.fc.in_features, 2)
    else:
        raise ValueError(f"don't know where the output layer of {arch} is")
    return m


@torch.no_grad()
def predict(model, loader, device):
    """Return flood probabilities (float32 numpy) for every image in loader order."""
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        out.append(torch.softmax(logits.float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------- metrics
def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {
        "threshold": round(float(thr), 4),
        "accuracy": (tp + tn) / len(y),
        "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-12),
        "false_positive_rate": fp / max(fp + tn, 1),
        "false_negative_rate": fn / max(fn + tp, 1),
        "specificity": tn / max(fp + tn, 1),
        "balanced_accuracy": (rec + tn / max(fp + tn, 1)) / 2,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def choose_thresholds(y, p):
    """Pick alert thresholds on the validation set."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    best_f1 = float(thr[int(np.argmax(f1))])
    # highest threshold that still keeps flood recall >= 95% (fewest false alarms at that recall)
    ok = np.where(rec[:-1] >= 0.95)[0]
    rec95 = float(thr[ok.max()]) if len(ok) else float(thr.min())
    return {"default_0.5": 0.5, "max_f1": best_f1, "recall_95": rec95}


# ----------------------------------------------------------------------------- figures
def save_figures(run, y, p, thr, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = metrics_at(y, p, thr)["confusion_matrix"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{cm[i, j] / cm[i].sum():.1%}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["non-flood", "flood"]); ax.set_yticks([0, 1], ["non-flood", "flood"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{title}\ntest set, threshold {thr:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(run / "confusion_matrix.png", dpi=160); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8))
    fpr, tpr, _ = roc_curve(y, p)
    axs[0].plot(fpr, tpr); axs[0].plot([0, 1], [0, 1], ":", color="grey")
    axs[0].set_xlabel("false-positive rate"); axs[0].set_ylabel("recall (true-positive rate)")
    axs[0].set_title(f"ROC, AUC = {roc_auc_score(y, p):.4f}", fontsize=9)
    pr, rc, _ = precision_recall_curve(y, p)
    axs[1].plot(rc, pr); axs[1].set_xlabel("recall"); axs[1].set_ylabel("precision")
    axs[1].set_title(f"Precision-recall, AP = {average_precision_score(y, p):.4f}", fontsize=9)
    for a in axs:
        a.grid(alpha=.3)
    fig.suptitle(f"{title} - test set", fontsize=10)
    fig.tight_layout(); fig.savefig(run / "curves.png", dpi=160); plt.close(fig)


# ----------------------------------------------------------------------------- ONNX
class WithSoftmax(nn.Module):
    """Exported graph: input = normalised 1x3xHxW float image, output = [p_non_flood, p_flood]."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.softmax(self.m(x), dim=1)


def export_onnx(model, run, size, test_ds, log):
    import onnx
    import onnxruntime as ort

    cpu_model = WithSoftmax(model).float().cpu().eval()
    dummy = torch.randn(1, 3, size, size)
    path = run / "model.onnx"
    torch.onnx.export(cpu_model, dummy, str(path), input_names=["image"], output_names=["probs"],
                      dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}},
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))

    # compare ONNX Runtime with PyTorch (both float32 on CPU) on 256 test images
    idx = random.Random(0).sample(range(len(test_ds)), min(256, len(test_ds)))
    x = torch.stack([test_ds[i][0] for i in idx])
    with torch.no_grad():
        ref = cpu_model(x).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = np.concatenate([sess.run(None, {"image": x[i:i + 32].numpy()})[0] for i in range(0, len(x), 32)])
    diff = float(np.abs(ref - got).max())
    agree = float((ref.argmax(1) == got.argmax(1)).mean())

    # single-image CPU latency on this PC (desktop CPU - the Pi will be slower; measure there too)
    one = x[:1].numpy()
    for _ in range(10):
        sess.run(None, {"image": one})
    t = time.perf_counter(); n = 100
    for _ in range(n):
        sess.run(None, {"image": one})
    ms = (time.perf_counter() - t) / n * 1000

    res = {"onnx_file": str(path.relative_to(ROOT)), "size_mb": path.stat().st_size / 2**20,
           "images_compared": len(idx), "max_abs_prob_diff": diff, "argmax_agreement": agree,
           "passed": diff < 1e-3 and agree == 1.0, "cpu_latency_ms_batch1_this_pc": ms}
    json.dump(res, open(run / "onnx_check.json", "w"), indent=2)
    log(f"ONNX: {res}")
    return res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v3_large")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="run folder name (default: arch)")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    run = ROOT / "runs" / (args.out or args.arch)
    run.mkdir(parents=True, exist_ok=True)
    logf = open(run / "train.log", "a")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log(f"args: {vars(args)}")
    df = pd.read_csv(ROOT / "data" / "splits.csv")
    missing = [p for p in df.path if not (ROOT / p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} paths in splits.csv do not exist, e.g. {missing[:3]} - re-run prepare_dataset.py")
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    for name, d in (("train", tr), ("val", va), ("test", te)):
        log(f"{name}: {len(d)} images  flood={int((d.label == 'flood').sum())}  non_flood={int((d.label == 'non_flood').sum())}")

    ttf, etf = make_transforms(args.size)
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    train_dl = DataLoader(ImageTable(tr, ttf), batch_size=args.batch, sampler=balanced_sampler(tr), drop_last=True, **kw)
    val_dl = DataLoader(ImageTable(va, etf), batch_size=256, shuffle=False, **kw)
    yv = np.array(ImageTable(va, etf).y)

    model = build_model(args.arch).to(device).to(memory_format=torch.channels_last)
    log(f"model {args.arch}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * len(train_dl); warm = len(train_dl)          # 1 warm-up epoch, then cosine decay
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_ap, hist = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot, n, correct = 0.0, 0, 0
        for x, y in train_dl:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item() * len(y); n += len(y); correct += (logits.argmax(1) == y).sum().item()
        pv = predict(model, val_dl, device)
        vm = metrics_at(yv, pv, 0.5); ap_ = average_precision_score(yv, pv)
        row = {"epoch": ep, "train_loss": tot / n, "train_acc": correct / n, "val_ap": ap_,
               "val_auc": roc_auc_score(yv, pv), "val_acc": vm["accuracy"], "val_precision": vm["precision"],
               "val_recall": vm["recall"], "val_f1": vm["f1"], "lr": opt.param_groups[0]["lr"],
               "seconds": time.time() - t0}
        hist.append(row)
        pd.DataFrame(hist).to_csv(run / "history.csv", index=False)
        tag = ""
        if ap_ > best_ap:
            best_ap = ap_; tag = "  * best"
            torch.save({"arch": args.arch, "state_dict": model.state_dict(), "epoch": ep, "classes": CLASSES,
                        "size": args.size, "mean": MEAN, "std": STD}, run / "best.pt")
        log(f"epoch {ep:2d}/{args.epochs}  loss {row['train_loss']:.4f}  train_acc {row['train_acc']:.4f} | "
            f"val AP {ap_:.4f} AUC {row['val_auc']:.4f} acc {vm['accuracy']:.4f} P {vm['precision']:.4f} "
            f"R {vm['recall']:.4f} F1 {vm['f1']:.4f}  ({row['seconds']:.0f}s){tag}")

    # ---- reload the best epoch, choose thresholds on VAL, then evaluate once on TEST
    ck = torch.load(run / "best.pt", map_location=device)
    model.load_state_dict(ck["state_dict"])
    log(f"best epoch: {ck['epoch']} (val AP {best_ap:.4f})")
    pv = predict(model, val_dl, device)
    thr = choose_thresholds(yv, pv)
    json.dump({"thresholds_from_val": thr, "classes": CLASSES,
               "PREPROCESS": f"RGB, resize to {args.size}x{args.size} (bilinear), /255, normalise mean={MEAN} std={STD}, NCHW"},
              open(run / "thresholds.json", "w"), indent=2)
    log(f"thresholds chosen on val: {thr}")

    test_ds = ImageTable(te, etf)
    test_dl = DataLoader(test_ds, batch_size=256, shuffle=False, **kw)
    yt = np.array(test_ds.y)
    pt = predict(model, test_dl, device)
    out = {"arch": args.arch, "best_epoch": ck["epoch"], "n_test": len(yt),
           "test_auc": roc_auc_score(yt, pt), "test_ap": average_precision_score(yt, pt),
           "at_threshold": {k: metrics_at(yt, pt, v) for k, v in thr.items()}}
    # per-source accuracy at the max-F1 threshold: shows which kinds of scenes fail
    te = te.assign(p_flood=pt, y=yt, pred=(pt >= thr["max_f1"]).astype(int))
    out["per_source_at_max_f1"] = {
        s: {"n": len(g), "accuracy": float((g.pred == g.y).mean()), "n_flood": int(g.y.sum()),
            "errors": int((g.pred != g.y).sum())} for s, g in te.groupby("source")}
    json.dump(out, open(run / "test_metrics.json", "w"), indent=2)
    te[["path", "source", "label", "p_flood", "pred"]].to_csv(run / "test_predictions.csv", index=False)
    for k, m in out["at_threshold"].items():
        log(f"TEST @ {k} ({m['threshold']:.3f}): acc {m['accuracy']:.4f}  P {m['precision']:.4f}  R {m['recall']:.4f}  "
            f"F1 {m['f1']:.4f}  FPR {m['false_positive_rate']:.4f}  FNR {m['false_negative_rate']:.4f}  {m['confusion_matrix']}")
    log(f"TEST AUC {out['test_auc']:.4f}  AP {out['test_ap']:.4f}")
    save_figures(run, yt, pt, thr["max_f1"], args.arch)

    export_onnx(model, run, args.size, test_ds, log)
    log("done")


if __name__ == "__main__":
    main()
