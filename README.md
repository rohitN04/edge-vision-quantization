# edge-vision-quantization

**In plain English:** a clothing image classifier small and fast enough for a cheap device. The final INT8 model is 134 KB (smaller than most photos), classifies an image in 0.16 ms on one CPU core, and keeps working when the camera is noisy or blurry. The first version did not hold up under noise, and this repo documents that failure and the fix.

**Stack:** PyTorch (CPU training), ONNX export, ONNX Runtime static INT8 quantization (QDQ, per-channel), OpenCV, scikit-learn baseline, pytest, GitHub Actions.

**Data:** Fashion-MNIST, the original IDX files from `zalandoresearch/fashion-mnist`: 60,000 training and 10,000 test images across 10 classes. The model is chosen on 5,000 validation images carved from the training set; the 10,000 test images are scored at the end.

## Results (10,000 held-out test images)

| Model | Test accuracy | Size | Latency, 1 core (p50 / p95) | Throughput, 1 core |
|---|---|---|---|---|
| Logistic regression on raw pixels (baseline) | 83.4% | - | - | - |
| Compact CNN, FP32 ONNX (121,930 params, 47 CPU-minutes) | 92.48% | 476 KB | 0.35 / 0.50 ms | 2,654 img/s |
| **Same CNN, INT8 ONNX** | **92.43%** | **134 KB (3.5x smaller)** | **0.16 / 0.24 ms (2.2x faster)** | **6,247 img/s** |

- **Agreement:** the INT8 and FP32 models agree on 99.64% of test images.
- **Calibration:** the FP32 model's expected calibration error is 0.040.
- **Calibration set:** quantization statistics come from 1,000 training images, never from test data.

## Failure analysis 1: where it's wrong (757 INT8 errors)
- **61% of all errors** are confusions among upper-body garments: T-shirt, Pullover, Coat and Shirt.
- **Shirt is the weakest class** at 76.3% recall. The top confusions are Shirt to T-shirt (103), T-shirt to Shirt (79) and Shirt to Coat (63).
- **Footwear, trousers and bags** are at 96% to 99%. The remaining errors are mostly genuinely ambiguous 28x28 silhouettes.

## Failure analysis 2: robustness, then the fix
Stress tests found the first model collapsed under mild sensor noise. Corruption-aware fine-tuning fixed it: 5 epochs with random noise, blur and exposure on half of each batch, then re-quantized. Training and evaluation corruptions use different random seeds.

| INT8 test accuracy | Original | After robust fine-tune |
|---|---|---|
| Clean | 92.43% | 92.29% |
| Gaussian noise, sigma 0.1 | **57.3%** | **88.1%** |
| Gaussian noise, sigma 0.2 | 20.0% | 83.1% |
| Gaussian blur 3x3 | 79.2% | 89.9% |
| 30% darker | 90.0% | 92.0% |

The trade-off is 0.14 pts of clean accuracy for +30.8 pts under noise. Size and latency are unchanged (134 KB, 0.16 ms p50).

## Reproduce
```
pip install -r requirements.txt        # CPU torch: pip install torch --index-url https://download.pytorch.org/whl/cpu
python src/download.py                 # official IDX files -> data/
python src/train.py                    # baselines + CNN -> results/cnn_fp32.onnx, train_report.json
python src/quantize.py                 # INT8 + accuracy, size, latency, errors, corruptions -> quant_report.json
python src/robust_finetune.py          # corruption-aware fine-tune, re-quantize, re-test -> robust_report.json
pytest -q
```
