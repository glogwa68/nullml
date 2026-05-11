# nullml examples

Five standalone scripts covering the main nullml workflows.

| Script | What it shows |
|---|---|
| `01_sklearn_basic.py` | RandomForestClassifier on breast_cancer, STRONG verdict, HTML report |
| `02_leakage_bust.py` | Synthetic leaky feature caught by `audit` + `leakage_scan` |
| `03_feature_importance.py` | `audit_features` ranks real vs noise features by z-score |
| `04_xgboost_audit.py` | XGBClassifier audited with auto-refit (requires `nullml[xgboost]`) |
| `05_torch_custom_refit.py` | PyTorch MLP with custom `refit_fn` (requires `nullml[torch]`) |

## Running

```bash
python examples/01_sklearn_basic.py
python examples/02_leakage_bust.py
python examples/03_feature_importance.py
python examples/04_xgboost_audit.py   # pip install nullml[xgboost]
python examples/05_torch_custom_refit.py  # pip install nullml[torch]
```

Run from the repository root.
