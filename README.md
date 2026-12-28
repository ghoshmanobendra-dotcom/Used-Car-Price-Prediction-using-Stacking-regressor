# Used Car Price Prediction using Stacking Regressor

Predicts the listed selling price of used cars in India. Three base learners (Random Forest, Gradient Boosting, XGBoost) are combined by a Ridge (RidgeCV) meta-model.

## Files
| File | Purpose |
|---|---|
| `Used_Car_Stacking_Regressor.ipynb` | Full workflow with code, outputs and diagrams |
| `cardekho_imputated.csv` | Dataset: 15,411 rows, 14 columns |

Running the notebook also saves the model and preprocessing files (`*.pkl`).

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib jupyter
jupyter notebook Used_Car_Stacking_Regressor.ipynb
```
Choose **Run All**. In Google Colab, upload both the notebook and the CSV.

## Workflow
EDA → cleaning and 80/20 split → target and one-hot encoding, scaling → baseline models → Stacking Regressor (5-fold out-of-fold predictions) → explainability → inference.

## Test set results (saved outputs)
XGBoost was not available when these outputs were produced, so scikit-learn's `HistGradientBoostingRegressor` stood in for it. **Re-run with `xgboost` installed and update this table before submitting.**

| Model | MAE (₹) | RMSE (₹) | R² |
|---|---|---|---|
| Random Forest (tuned) | 91,606 | 193,209 | 0.950 |
| Stacking B (log price) | 91,678 | 201,111 | 0.946 |
| Gradient Boosting (tuned) | 97,965 | 208,455 | 0.942 |
| Stacking A (raw price) | 102,990 | 213,731 | 0.939 |
| HistGB stand-in (tuned) | 129,274 | 267,242 | 0.905 |

**Finding:** stacking on log price improves on stacking raw price, but tuned Random Forest alone is still slightly better on this split.

The inference function uses Stacking B.

## Limitations
- Base settings come from the reference notebook's search results and were not searched again.
- The reference notebook reports a stacked test R² of 0.83. This run did not reproduce that low score.
- Target encoding is computed before the stacking folds, and the two stacking versions were compared on the test set, so scores may be slightly optimistic.
- Listing prices may differ from actual sale prices.
