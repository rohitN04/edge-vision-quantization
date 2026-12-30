"""Train baselines and a compact CNN on Fashion-MNIST (CPU only), then export the CNN to ONNX.

Split: 55,000 train / 5,000 validation (from the official train set) / 10,000 official test.
The test set is touched once, after the model is chosen on validation.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from data import HERE, load, normalize

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(2)
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


class CompactCNN(nn.Module):
    """3 conv blocks + global average pooling: small enough for a microcontroller-class budget."""

    def __init__(self, c=(32, 64, 96)):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(1, c[0], 3, padding=1), nn.BatchNorm2d(c[0]), nn.ReLU(),
                                nn.Conv2d(c[0], c[0], 3, padding=1), nn.BatchNorm2d(c[0]), nn.ReLU(), nn.MaxPool2d(2))
        self.b2 = nn.Sequential(nn.Conv2d(c[0], c[1], 3, padding=1), nn.BatchNorm2d(c[1]), nn.ReLU(),
                                nn.Conv2d(c[1], c[1], 3, padding=1), nn.BatchNorm2d(c[1]), nn.ReLU(), nn.MaxPool2d(2))
        self.b3 = nn.Sequential(nn.Conv2d(c[1], c[2], 3, padding=1), nn.BatchNorm2d(c[2]), nn.ReLU())
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(c[2], 10)

    def forward(self, x):
        x = self.b3(self.b2(self.b1(x)))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(self.drop(x))


def augment(xb):
    # random horizontal flip + random shift of up to 2 px (label-preserving for clothing)
    flip = torch.rand(xb.shape[0]) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
    pad = F.pad(xb, (2, 2, 2, 2), value=float(xb.min()))
    i, j = np.random.randint(0, 5, 2)
    return pad[:, :, i:i + 28, j:j + 28]


def evaluate(model, x, y, bs=1000):
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(x), bs):
            out.append(model(torch.from_numpy(x[k:k + bs][:, None])).numpy())
    logits = np.concatenate(out)
    return float((logits.argmax(1) == y).mean()), logits


def main(epochs=12):
    x, y = load("train")
    xt, yt = load("test")
    perm = np.random.permutation(len(x))
    va, tr = perm[:5000], perm[5000:]
    xtr, ytr, xva, yva = normalize(x[tr]), y[tr], normalize(x[va]), y[va]
    xte = normalize(xt)
    report = {}

    # Baseline 1: multinomial logistic regression on raw pixels
    t0 = time.time()
    lr = LogisticRegression(max_iter=200, C=0.1)
    lr.fit(xtr.reshape(len(xtr), -1)[:20000], ytr[:20000])
    report["logreg_val_acc"] = float(lr.score(xva.reshape(len(xva), -1), yva))
    report["logreg_test_acc"] = float(lr.score(xte.reshape(len(xte), -1), yt))
    report["logreg_train_seconds"] = round(time.time() - t0, 1)

    model = CompactCNN()
    report["cnn_params"] = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
    steps = epochs * (len(xtr) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    xtr_t, ytr_t = torch.from_numpy(xtr[:, None]), torch.from_numpy(ytr)
    best, hist = 0.0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        idx = torch.randperm(len(xtr_t))
        for k in range(0, len(idx) - 127, 128):
            b = idx[k:k + 128]
            xb = augment(xtr_t[b])
            loss = F.cross_entropy(model(xb), ytr_t[b], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc, _ = evaluate(model, xva, yva)
        hist.append({"epoch": ep + 1, "val_acc": round(acc, 4), "minutes": round((time.time() - t0) / 60, 2)})
        print(hist[-1], flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(RES, "cnn_best.pt"))
    report["cnn_train_minutes_cpu"] = round((time.time() - t0) / 60, 1)
    report["cnn_history"] = hist
    model.load_state_dict(torch.load(os.path.join(RES, "cnn_best.pt")))
    report["cnn_val_acc"], _ = evaluate(model, xva, yva)
    report["cnn_test_acc"], logits = evaluate(model, xte, yt)
    np.save(os.path.join(RES, "cnn_test_logits.npy"), logits)
    np.save(os.path.join(RES, "val_index.npy"), va)

    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), os.path.join(RES, "cnn_fp32.onnx"),
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    json.dump(report, open(os.path.join(RES, "train_report.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "cnn_history"}, indent=2))


if __name__ == "__main__":
    main()
