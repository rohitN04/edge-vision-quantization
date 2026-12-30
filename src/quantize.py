"""Export -> INT8 static quantization (ONNX Runtime, QDQ, per-channel) -> accuracy, size, latency, robustness."""
import json
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from data import CLASSES, HERE, load, normalize

RES = os.path.join(HERE, "results")


class Reader(CalibrationDataReader):
    def __init__(self, x):
        self.it = iter([{"image": x[i:i + 50][:, None]} for i in range(0, len(x), 50)])

    def get_next(self):
        return next(self.it, None)


def session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1  # edge-style: one core
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def predict(sess, x, bs=500):
    return np.concatenate([sess.run(None, {"image": x[i:i + bs][:, None]})[0] for i in range(0, len(x), bs)])


def latency(sess, x, n=2000):
    ts = []
    for i in range(n):
        t = time.perf_counter()
        sess.run(None, {"image": x[i:i + 1][:, None]})
        ts.append((time.perf_counter() - t) * 1000)
    return {"p50_ms": round(float(np.percentile(ts, 50)), 3), "p95_ms": round(float(np.percentile(ts, 95)), 3)}


def ece(logits, y, bins=15):
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def main():
    x, y = load("train")
    xt, yt = load("test")
    va = np.load(os.path.join(RES, "val_index.npy"))
    train_idx = np.setdiff1d(np.arange(len(x)), va)
    rng = np.random.default_rng(0)
    calib = normalize(x[rng.choice(train_idx, 1000, replace=False)])
    xte = normalize(xt)
    fp32 = os.path.join(RES, "cnn_fp32.onnx")
    pre = os.path.join(RES, "cnn_fp32_pre.onnx")
    int8 = os.path.join(RES, "cnn_int8.onnx")
    quant_pre_process(fp32, pre)
    quantize_static(pre, int8, Reader(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    s32, s8 = session(fp32), session(int8)
    l32, l8 = predict(s32, xte), predict(s8, xte)
    p32, p8 = l32.argmax(1), l8.argmax(1)
    out = {
        "test_images": int(len(yt)),
        "fp32_acc": float((p32 == yt).mean()), "int8_acc": float((p8 == yt).mean()),
        "fp32_int8_agreement": float((p32 == p8).mean()),
        "fp32_kb": round(os.path.getsize(fp32) / 1024, 1), "int8_kb": round(os.path.getsize(int8) / 1024, 1),
        "fp32_latency_1core": latency(s32, xte), "int8_latency_1core": latency(s8, xte),
        "fp32_ece": ece(l32, yt),
    }
    for name, s in (("fp32", s32), ("int8", s8)):
        t = time.perf_counter()
        predict(s, xte, bs=256)
        out[f"{name}_throughput_img_per_s_1core"] = round(len(xte) / (time.perf_counter() - t))
    per_class = {CLASSES[c]: round(float((p8[yt == c] == c).mean()), 4) for c in range(10)}
    out["int8_per_class_acc"] = dict(sorted(per_class.items(), key=lambda kv: kv[1]))
    pairs = {}
    for t_, p_ in zip(yt[p8 != yt], p8[p8 != yt]):
        k = f"{CLASSES[t_]} -> {CLASSES[p_]}"
        pairs[k] = pairs.get(k, 0) + 1
    out["int8_errors"] = int((p8 != yt).sum())
    out["int8_top_confusions"] = dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:5])
    shirt_family = {0, 2, 4, 6}  # T-shirt, Pullover, Coat, Shirt
    out["errors_within_upper_body_garments_share"] = float(np.mean(
        [(t_ in shirt_family and p_ in shirt_family) for t_, p_ in zip(yt[p8 != yt], p8[p8 != yt])]))
    # robustness under corruptions the camera might produce (applied to raw [0,1] pixels)
    corr = {
        "gaussian_noise_0.1": np.clip(xt + rng.normal(0, 0.1, xt.shape), 0, 1),
        "gaussian_noise_0.2": np.clip(xt + rng.normal(0, 0.2, xt.shape), 0, 1),
        "blur_3x3": np.stack([cv2.GaussianBlur(im, (3, 3), 0) for im in xt]),
        "darker_30pct": xt * 0.7,
    }
    out["int8_acc_under_corruption"] = {k: round(float((predict(s8, normalize(v.astype(np.float32))).argmax(1) == yt).mean()), 4)
                                        for k, v in corr.items()}
    json.dump(out, open(os.path.join(RES, "quant_report.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
