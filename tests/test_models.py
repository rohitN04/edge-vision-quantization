import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load, normalize  # noqa: E402
from quantize import ece  # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")


def test_data_shapes_and_labels():
    x, y = load("test")
    assert x.shape == (10000, 28, 28) and set(np.unique(y)) == set(range(10))
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_int8_model_agrees_with_fp32_on_sample():
    x, _ = load("test")
    xs = normalize(x[:500])[:, None]
    a = ort.InferenceSession(os.path.join(RES, "cnn_fp32.onnx")).run(None, {"image": xs})[0].argmax(1)
    b = ort.InferenceSession(os.path.join(RES, "cnn_int8.onnx")).run(None, {"image": xs})[0].argmax(1)
    assert (a == b).mean() > 0.97


def test_int8_is_smaller():
    assert os.path.getsize(os.path.join(RES, "cnn_int8.onnx")) < 0.5 * os.path.getsize(os.path.join(RES, "cnn_fp32.onnx"))


def test_ece_perfectly_confident_correct_is_zero():
    logits = np.eye(10)[np.arange(10)] * 50
    assert ece(logits, np.arange(10)) < 1e-6
