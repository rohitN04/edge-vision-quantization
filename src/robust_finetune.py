"""Fix the robustness failure found in quantize.py: fine-tune with sensor-noise / blur / exposure augmentation,
then re-export, re-quantize to INT8, and re-measure clean and corrupted accuracy.

Training corruptions are drawn with a different random generator than the evaluation corruptions."""
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from data import HERE, load, normalize
from quantize import Reader, latency, predict, session
from train import CompactCNN, augment, evaluate
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

RES = os.path.join(HERE, "results")
torch.manual_seed(1)
torch.set_num_threads(2)
MEAN, STD = 0.2860, 0.3530


def corrupt_batch(xb_raw, gen):
    """xb_raw: [B,1,28,28] in raw [0,1] pixel space. Half the batch gets one random corruption."""
    out = xb_raw.clone()
    B = out.shape[0]
    pick = torch.randint(0, 4, (B,), generator=gen)
    use = torch.rand(B, generator=gen) < 0.5
    sig = torch.rand(B, 1, 1, 1, generator=gen) * 0.25
    noise = torch.randn(out.shape, generator=gen) * sig
    m = (use & (pick == 0))[:, None, None, None]
    out = torch.where(m, (out + noise).clamp(0, 1), out)
    m = (use & (pick == 1))[:, None, None, None]
    blurred = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    out = torch.where(m, blurred, out)
    m = (use & (pick == 2))[:, None, None, None]
    out = torch.where(m, out * (0.5 + 0.5 * torch.rand(B, 1, 1, 1, generator=gen)), out)
    return out


def main(epochs=5):
    x, y = load("train")
    xt, yt = load("test")
    va = np.load(os.path.join(RES, "val_index.npy"))
    tr = np.setdiff1d(np.arange(len(x)), va)
    model = CompactCNN()
    model.load_state_dict(torch.load(os.path.join(RES, "cnn_best.pt")))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    steps = epochs * (len(tr) // 128)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    xr, yr = torch.from_numpy(x[tr][:, None]), torch.from_numpy(y[tr])
    gen = torch.Generator().manual_seed(123)
    xva = normalize(x[va])
    hist = []
    for ep in range(epochs):
        model.train()
        idx = torch.randperm(len(xr))
        for k in range(0, len(idx) - 127, 128):
            b = idx[k:k + 128]
            xb = (corrupt_batch(xr[b], gen) - MEAN) / STD
            xb = augment(xb)
            loss = F.cross_entropy(model(xb), yr[b], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc, _ = evaluate(model, xva, y[va])
        hist.append({"epoch": ep + 1, "val_acc_clean": round(acc, 4)})
        print(hist[-1], flush=True)
    model.eval()
    fp32 = os.path.join(RES, "cnn_robust_fp32.onnx")
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), fp32, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    pre, int8 = os.path.join(RES, "cnn_robust_pre.onnx"), os.path.join(RES, "cnn_robust_int8.onnx")
    rng = np.random.default_rng(0)
    quant_pre_process(fp32, pre)
    quantize_static(pre, int8, Reader(normalize(x[rng.choice(tr, 1000, replace=False)])), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    s8 = session(int8)
    ev = np.random.default_rng(0)  # same evaluation corruptions as quantize.py
    corr = {
        "clean": xt,
        "gaussian_noise_0.1": np.clip(xt + ev.normal(0, 0.1, xt.shape), 0, 1),
        "gaussian_noise_0.2": np.clip(xt + ev.normal(0, 0.2, xt.shape), 0, 1),
        "blur_3x3": np.stack([cv2.GaussianBlur(im, (3, 3), 0) for im in xt]),
        "darker_30pct": xt * 0.7,
    }
    s_base = session(os.path.join(RES, "cnn_int8.onnx"))
    out = {"finetune_epochs": epochs, "history": hist,
           "baseline_int8_acc_same_corruptions": {
               k: round(float((predict(s_base, normalize(v.astype(np.float32))).argmax(1) == yt).mean()), 4)
               for k, v in corr.items()},
           "robust_int8_acc": {k: round(float((predict(s8, normalize(v.astype(np.float32))).argmax(1) == yt).mean()), 4)
                               for k, v in corr.items()},
           "robust_int8_kb": round(os.path.getsize(int8) / 1024, 1),
           "robust_int8_latency_1core": latency(s8, normalize(xt))}
    json.dump(out, open(os.path.join(RES, "robust_report.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
