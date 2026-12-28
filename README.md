# Credit Risk Scorecard: Home Credit Default Risk

A bank-style probability-of-default (PD) pipeline: an interpretable logistic-regression
scorecard (WoE binning) benchmarked against LightGBM, with calibration, drift monitoring
and a model-validation-style report.

> Status: work in progress. See the roadmap below and the [issues](../../issues).

## Why this project

Banks rarely ship a black box. They need models that are **interpretable, well calibrated,
stable over time and documented**. This project builds both a scorecard and a gradient-boosting
model on the same data and compares them the way a model validator would.

## Results (fill in as you go)

| Model | ROC-AUC | Gini | KS | Brier | Notes |
|---|---|---|---|---|---|
| Logistic scorecard (WoE) | TBD | TBD | TBD | TBD | |
| LightGBM (tuned with Optuna) | TBD | TBD | TBD | TBD | |

## Project structure

```
src/credit_risk/   reusable code (features, woe, models, metrics, monitoring)
notebooks/         exploration only; final logic lives in src/
tests/             unit tests (pytest)
reports/           validation report, figures
docs/              interview_questions.md, banking_glossary.md
data/              raw/ and processed/ (git-ignored, see data/README.md)
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test
```

Data: download from the [Kaggle competition page](https://www.kaggle.com/c/home-credit-default-risk)
and place the CSVs in `data/raw/`.

## Roadmap

- [ ] Reproducible train/validation/test split (time-aware where possible)
- [ ] WoE binning and IV feature selection
- [ ] Logistic regression scorecard (L1 / L2 / elastic net comparison)
- [ ] LightGBM + Optuna baseline, tracked with MLflow
- [ ] Probability calibration (Platt vs isotonic)
- [ ] Metrics: ROC-AUC, Gini, KS, Brier, calibration curve
- [ ] SHAP explanations
- [ ] Drift monitoring (PSI)
- [ ] Validation report (assumptions, limitations, monitoring plan)
- [ ] FastAPI scoring endpoint

## Interview questions this project answers

See [docs/interview_questions.md](docs/interview_questions.md).

## License

MIT
