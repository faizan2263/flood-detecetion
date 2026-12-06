"""
SAGE / FloodSafe - convert a trained ONNX model to INT8 and measure what it costs in accuracy.

    .venv/bin/python -I scripts/quantize_int8.py --run efficientnet_b0
    .venv/bin/python -I scripts/quantize_int8.py --run mobilenet_v3_small

Reads runs/<run>/model.onnx (float32, made by train_classifier.py). Writes runs/<run>/int8_<method>/:
  model_int8.onnx      INT8 model for the Raspberry Pi (same input/output as model.onnx)
  int8_report.json     float32 vs INT8: size, CPU latency, test metrics, agreement

How it works (post-training static quantisation, ONNX Runtime):
- Weights and activations of Conv / Gemm layers are stored as 8-bit integers instead of 32-bit floats.
  Weights: int8, one scale per output channel. Activations: uint8, one scale per tensor.
- The activation scales are learned from CALIBRATION images: a few hundred TRAIN images (half flood,
  half non-flood) are run through the model and the value range of every layer is recorded.
  Test images are never used for calibration.
- The final softmax stays float32, so the confidence score keeps full precision.
- Alert thresholds are chosen again on the VALIDATION set with the INT8 model (its probabilities shift
  slightly), then each model is evaluated once on TEST, exactly like train_classifier.py does.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_classifier import ROOT, ImageTable, choose_thresholds, make_transforms, metrics_at  # noqa: E402


class Calib(CalibrationDataReader):
    """Feeds calibration batches to the quantiser."""
    def __init__(self, loader):
        self.it = iter(loader)

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"image": x[0].numpy()}


def run_onnx(sess, loader):
    """Flood probability for every image, in loader order."""
    return np.concatenate([sess.run(None, {"image": x.numpy()})[0][:, 1] for x, _ in loader])


def latency_ms(path, threads, n=100):
    """Batch-1 latency on this PC's CPU, limited to `threads` cores (a Raspberry Pi 4/5 has 4)."""
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    one = np.random.default_rng(0).standard_normal((1, 3, 224, 224), dtype=np.float32)
    for _ in range(10):
        sess.run(None, {"image": one})
    t = time.perf_counter()
    for _ in range(n):
        sess.run(None, {"image": one})
    return (time.perf_counter() - t) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder name in runs/, e.g. efficientnet_b0")
    ap.add_argument("--calib", type=int, default=600, help="number of TRAIN images used for calibration")
    ap.add_argument("--method", default="minmax", choices=["minmax", "percentile", "entropy"],
                    help="how activation ranges are set from the calibration images")
    ap.add_argument("--keep-depthwise-float", action="store_true",
                    help="leave depthwise convolutions (group > 1) in float32; they are the most sensitive to 8-bit rounding")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    run = ROOT / "runs" / args.run
    fp32 = run / "model.onnx"
    out = run / (f"int8_{args.method}" + ("_dwfloat" if args.keep_depthwise_float else "")); out.mkdir(exist_ok=True)
    int8 = out / "model_int8.onnx"
    _, etf = make_transforms(224)
    df = pd.read_csv(ROOT / "data" / "splits.csv")
    kw = dict(batch_size=64, num_workers=args.workers, shuffle=False)

    # 1. calibration set: TRAIN images, half flood / half non-flood, fixed seed
    tr = df[df.split == "train"]
    cal = pd.concat([tr[tr.label == lab].sample(args.calib // 2, random_state=0) for lab in ("flood", "non_flood")])
    print(f"calibrating on {len(cal)} train images ...")

    # 2. quantise (pre-processing first: shape inference + graph clean-up, as ONNX Runtime recommends)
    prep = out / "model_prep.onnx"
    quant_pre_process(str(fp32), str(prep))
    exclude = []
    if args.keep_depthwise_float:
        import onnx
        exclude = [n.name for n in onnx.load(str(prep)).graph.node if n.op_type == "Conv"
                   and any(a.name == "group" and a.i > 1 for a in n.attribute)]
        print(f"keeping {len(exclude)} depthwise convolutions in float32")
    quantize_static(
        str(prep), str(int8), Calib(DataLoader(ImageTable(cal, etf), batch_size=50, drop_last=True,   # histogram methods need
                                         num_workers=args.workers)),                # equal-sized batches,
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],     # the heavy layers; softmax stays float
        nodes_to_exclude=exclude,
        calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                          "entropy": CalibrationMethod.Entropy}[args.method],
        extra_options={"CalibPercentile": 99.99},
    )
    prep.unlink()
    print(f"wrote {int8.relative_to(ROOT)}")

    # 3. probabilities from both models on VAL (to choose thresholds) and TEST (to report)
    sessions = {name: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                for name, p in (("fp32", fp32), ("int8", int8))}
    report = {"run": args.run, "calibration_images": len(cal), "method": args.method,
              "depthwise_kept_float": len(exclude)}
    for name, path in (("fp32", fp32), ("int8", int8)):
        report[name] = {"size_mb": round(path.stat().st_size / 2**20, 2),
                        "latency_ms_this_pc_4_threads": round(latency_ms(path, 4), 2),
                        "latency_ms_this_pc_1_thread": round(latency_ms(path, 1), 2)}

    probs = {}
    for split in ("val", "test"):
        part = df[df.split == split]
        y = (part.label == "flood").astype(int).to_numpy()
        loader = DataLoader(ImageTable(part, etf), **kw)
        for name, sess in sessions.items():
            t = time.time()
            probs[name, split] = (y, run_onnx(sess, loader))
            print(f"{name} {split}: {len(y)} images in {time.time() - t:.0f}s")

    for name in sessions:
        yv, pv = probs[name, "val"]
        yt, pt = probs[name, "test"]
        thr = choose_thresholds(yv, pv)
        report[name]["thresholds_from_val"] = thr
        report[name]["test_auc"] = roc_auc_score(yt, pt)
        report[name]["test_ap"] = average_precision_score(yt, pt)
        report[name]["test"] = {k: metrics_at(yt, pt, t) for k, t in thr.items()}

    _, p32 = probs["fp32", "test"]; _, p8 = probs["int8", "test"]
    report["test_agreement"] = {
        "max_abs_prob_diff": float(np.abs(p32 - p8).max()),
        "mean_abs_prob_diff": float(np.abs(p32 - p8).mean()),
        "same_decision_at_0.5": float(((p32 >= 0.5) == (p8 >= 0.5)).mean()),
    }
    json.dump(report, open(out / "int8_report.json", "w"), indent=2)

    # 4. short summary
    print(f"\n{'':22s}{'fp32':>10s}{'int8':>10s}")
    for label, get in (
        ("size MB", lambda r: r["size_mb"]),
        ("ms / image, 4 thr", lambda r: r["latency_ms_this_pc_4_threads"]),
        ("ms / image, 1 thr", lambda r: r["latency_ms_this_pc_1_thread"]),
        ("test AUC", lambda r: r["test_auc"]),
        ("test AP", lambda r: r["test_ap"]),
        ("acc @ max_f1", lambda r: r["test"]["max_f1"]["accuracy"]),
        ("F1 @ max_f1", lambda r: r["test"]["max_f1"]["f1"]),
        ("recall @ rec95", lambda r: r["test"]["recall_95"]["recall"]),
        ("FPR @ rec95", lambda r: r["test"]["recall_95"]["false_positive_rate"]),
    ):
        print(f"{label:22s}{get(report['fp32']):10.4f}{get(report['int8']):10.4f}")
    print(f"agreement: {report['test_agreement']}")


if __name__ == "__main__":
    main()
