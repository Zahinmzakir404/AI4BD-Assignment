# Noise-Robust Handwritten Digit Recognition with a Review Option

A small digit-recognition component that predicts a digit, reports its confidence and marks it **ACCEPT** or **REVIEW**.

## Research question

Can noise augmentation make a lightweight classifier more reliable on noisy digits?

## Source

C. M. Bishop (1995). *Training with Noise is Equivalent to Tikhonov Regularization.* Neural Computation 7(1), 108–116. https://doi.org/10.1162/neco.1995.7.1.108

**Idea:** adding noise to training inputs acts like regularization, which can improve generalization. The analysis is for small noise and mainly a sum-of-squares error. Applying it to logistic regression with σ = 0.20 is therefore a motivation to test, not a guarantee.

## Hypothesis

Training Logistic Regression on clean and noisy copies of the training data will raise noisy accuracy with little loss in clean accuracy.

## Method

- **Data:** scikit-learn Digits (1,797 images, 8×8). Pixels divided by 16. Case ID is the original row index.
- **Split:** stratified 60/20/20 (1077 train, 360 validation, 360 test), `random_state=42`.
- **Noise:** Gaussian, σ = 0.20, clipped to [0, 1], fresh generator with seed 42 for validation and for test.
- **Baseline:** `LogisticRegression(max_iter=1000, random_state=42)` on clean training data.
- **Proposed:** the same model on clean data plus one noisy copy of the training data (noise seed 123). Each row has weight 0.5, so the total weight and the regularization balance stay unchanged.
- **Confidence:** highest class probability.
- **Threshold:** smallest value (step 0.01) with at most 5% errors among accepted noisy validation cases.

The test set is evaluated after the method and threshold rule are set. It is not used for any choice.

## Results

| Method | Validation accuracy (clean / noisy) | Test accuracy (clean / noisy) | Mean latency (ms/image) |
|---|---|---|---|
| Baseline | 97.22% / 91.39% | 95.56% / 92.22% | 0.112 |
| Proposed | 96.67% / 91.67% | 95.28% / 92.50% | 0.132 |

Latency is for the first 20 clean validation images, one at a time, after a warm-up. It was measured in a CPU sandbox and will differ on other machines and between runs.

### Interpretation

The hypothesis is only very weakly supported. Noisy accuracy rose by about 0.3 points (a net gain of one image in each set), while clean accuracy fell. This is too small to claim an improvement and is close to a negative result.

### Threshold metrics (proposed method)

| Metric | Value |
|---|---|
| Selected threshold | 0.49 |
| Noisy validation cases sent to REVIEW | 36 of 360 |
| Incorrect predictions among ACCEPTed | 13 of 324 (4.01%) |

On the test set:

| Test set | REVIEW | ACCEPT | Wrong among accepted |
|---|---|---|---|
| Clean | 13 | 347 | 8 (2.31%) |
| Noisy | 23 | 337 | 16 (4.75%) |

### Three validation cases (noisy input)

| Case ID | True | Baseline prediction (confidence) | Proposed prediction (confidence) | Note |
|---|---|---|---|---|
| 1140 | 2 | 2 (0.999) | 2 (0.999) | Confident and correct |
| 683 | 9 | 1 (0.818) | 1 (0.887) | Confident error, passes the threshold |
| 442 | 1 | 5 (0.290) | 5 (0.298) | Low-confidence error, sent to REVIEW |

Case 683 shows that augmentation did not fix this error and that ACCEPT is not a guarantee.

### Extra comparison (exploratory, validation only)

| Model | Clean training (clean / noisy) | Augmented training (clean / noisy) |
|---|---|---|
| Logistic Regression | 97.22% / 91.39% | 96.67% / 91.67% |
| SVM (RBF) | 99.72% / 97.78% | 99.44% / 97.22% |
| k-NN (k=5) | 98.06% / 96.94% | 98.06% / 97.22% |
| Random Forest | 97.50% / 93.89% | 97.50% / 95.28% |
| MLP (64 units) | 97.50% / 90.83% | 97.22% / 93.06% |

SVM and k-NN did better than Logistic Regression on noisy validation data. They were not evaluated on the test set. The sample weights apply only to Logistic Regression; the other augmented models use the duplicated data with default weights.

## Product test outputs

```text
1) NORMAL (clean, ID 283, true 7)
   {'status': 'ok', 'digit': 7, 'confidence': 0.9998, 'decision': 'ACCEPT'}

2) UNCERTAIN (noisy, ID 18, true 8)
   {'status': 'ok', 'digit': 8, 'confidence': 0.2834, 'decision': 'REVIEW'}

3) INVALID INPUT (7x7 image)
   {'status': 'error', 'error': 'Expected shape (8, 8), got (7, 7).'}
```

These demo cases were picked as the highest and lowest confidence examples. The notebook also tests NaN, out-of-range, text, ragged and `None` inputs.

## How to run

Tested with Python 3.12.3, NumPy 2.5.4 and scikit-learn 1.9.1. No downloads of data are needed.

```bash
git clone <your-repository-url>
cd <repository-folder>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook noise_robust_digits.ipynb
```

Then choose **Run All**. To run without opening the browser:

```bash
jupyter nbconvert --to notebook --execute noise_robust_digits.ipynb --output executed.ipynb
```

On Colab or Kaggle, upload the notebook and choose **Run All**.

### Using the inference function

After running the notebook:

```python
predict_digit(X_val[0].reshape(8, 8))   # one normalized 8x8 image
```

The model is trained once and is not retrained for each prediction.

## Dependencies

- `numpy` and `scikit-learn` for data and modelling (CPU only)
- `matplotlib` for plots only
- `notebook` and `nbconvert` to run the notebook locally

## Trade-offs and limitations

- A higher threshold lets through fewer errors but sends more images to human review.
- The 5% target was set on validation data and does not guarantee the same rate elsewhere.
- Training and evaluation use the same noise type and level. Blur, shifts, rotation and other noise levels are untested.
- Input checks cover format only. A blank or non-digit 8×8 image still gets a digit.
- The results come from one small dataset, one split and one noise seed.

## AI-use disclosure

An AI assistant (Claude) helped to plan the work and drafted the notebook, the code and this README.

*TODO: describe what you checked, ran and changed yourself.*
