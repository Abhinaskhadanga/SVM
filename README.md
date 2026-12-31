# Loan approval classification with support vector machines

[Original notebook](DS3_SVM.ipynb) · [Reproducible training script](train_svm.py) · [Python dependencies](requirements.txt)

How much does an SVM improve on always predicting the most common outcome? This project compares linear and radial basis function (RBF) kernels on 614 historical loan applications. The target records an approval decision. It does not measure repayment ability.

## Reproduce the experiment

Use Python 3.12. From the repository root, run the following commands in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_svm.py
```

On macOS or Linux, run the following commands.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train_svm.py
```

The script reads `loan_approved (1).csv` directly. It trains in memory and never loads or overwrites a pickle file.

## Results

| Experiment | Mean five-fold validation accuracy | Test accuracy |
| --- | ---: | ---: |
| Majority class from the training set | — | 65.04% |
| Original notebook · RBF SVM | 81.86% | 76.42% |
| Fresh pipeline · linear SVM | 81.48% | **78.86%** |

The notebook row comes from the saved outputs. The script fits its own preprocessing and uses shuffled, stratified validation folds. Differences between runs cannot be attributed to the kernel alone.

The fresh pipeline selects `C=0.1`. It correctly classifies **97 of 123** held-out examples and scores **0.7197 macro F1**. It misses 25 of the 43 historical denials, which illustrates the limits of accuracy alone.

| Observed label | Predicted N | Predicted Y |
| --- | ---: | ---: |
| N | 18 | 25 |
| Y | 1 | 79 |

## Experiment design

1. Exclude the loan identifier and target. Hold out 20% of rows with seed 42, matching the notebook's outer split. This leaves 491 training examples.
2. Within each validation fold, impute numeric medians and scale the numeric features. Impute categorical modes and one-hot encode categories, ignoring unseen values.
3. Search 12 distinct parameter settings with `GridSearchCV`. Tune `C` for both kernels and `gamma` only for RBF. Select by mean validation accuracy.
4. Refit the chosen pipeline on all training examples. Report the baseline, test accuracy, macro F1 and confusion matrix.

## Scope and limitations

Historical approval decisions may reflect bias. This educational exercise includes sensitive attributes and is unsuitable for real lending decisions. The reused test split should be replaced with independent data before making broader claims.

The original notebook uses a previously fitted preprocessor and writes a model file in its final cell. Run it only in a separate working copy with trusted artifacts. The separate tree preprocessing notebook references an HR dataset and is outside the loan workflow.
