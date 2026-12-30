"""Load Fashion-MNIST from the original IDX files (zalandoresearch/fashion-mnist)."""
import gzip
import os

import numpy as np

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _images(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    n = int.from_bytes(raw[4:8], "big")
    return np.frombuffer(raw, np.uint8, offset=16).reshape(n, 28, 28)


def _labels(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    return np.frombuffer(raw, np.uint8, offset=8).astype(np.int64)


def load(split):
    pre = "train" if split == "train" else "t10k"
    d = os.path.join(HERE, "data")
    x = _images(os.path.join(d, f"{pre}-images-idx3-ubyte.gz")).astype(np.float32) / 255.0
    y = _labels(os.path.join(d, f"{pre}-labels-idx1-ubyte.gz"))
    return x, y


def normalize(x):
    # dataset mean/std computed on the training split
    return ((x - 0.2860) / 0.3530).astype(np.float32)
