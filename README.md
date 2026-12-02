# Sure Tomorrow Insurance: Similarity Search, Predictive Modeling & Data Obfuscation

Applied linear algebra and machine learning evaluation on demographic, income, and insurance benefit records (`insurance_us.csv`, 5,000 records).

## Problem Overview

- **Similar Client Retrieval:** Nearest-neighbor search (`kNN`) across unscaled and `MaxAbsScaler`-scaled feature spaces using Euclidean and Manhattan distances to support targeted marketing workflows.
- **Claim Likelihood Classification:** Binary classification (`insurance_benefits > 0`) benchmarking `KNeighborsClassifier` (`k = 1..10`) against a stochastic baseline across probability thresholds on a 70/30 train/test split evaluated with `F1`.
- **Benefit Count Regression:** Custom matrix-based ordinary least squares linear regression ($w = (X^T X)^{-1} X^T y$) evaluated with `RMSE` and `R²` on original and scaled features.
- **Data Obfuscation via Invertible Matrices:** Linear transformation ($X' = XP$) to mask personal attributes while preserving linear regression predictions and `RMSE` analytically and computationally.

## Key Takeaways

- Feature scaling (`MaxAbsScaler`) prevents high-magnitude features (`income`) from dominating distance computations in `kNN` similarity search and classification.
- Scaling adjusts linear regression weights inversely to feature scale without altering predictions or `RMSE` (`0.34`, `R² = 0.43`).
- Multiplying features by an invertible matrix $P$ masks individual values, allows recovery via $X'P^{-1}$ up to floating-point precision, shifts weights to $w_P = P^{-1}w$, and leaves linear regression predictions and `RMSE` unchanged.

## Repository Structure

```text
.
├── datasets/
│   └── insurance_us.csv
├── notebook.ipynb
├── .gitignore
└── requirements.txt