from __future__ import annotations

import json
from typing import Any

try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    xgb = None  # type: ignore[assignment]
    _XGB_AVAILABLE = False


class XGBoostStrategy:
    name = "xgboost"

    def detect(self, model: Any) -> bool:
        if not _XGB_AVAILABLE:
            return False
        module = type(model).__module__ or ""
        return module.startswith("xgboost")

    def refit(self, model: Any, X: Any, y: Any, seed: int = 0) -> Any:
        if not _XGB_AVAILABLE:
            raise ImportError(
                "xgboost is not installed. Install it with: pip install xgboost"
            )

        module = type(model).__module__ or ""
        if "sklearn" in module or hasattr(model, "get_params"):
            from nullml.refit.sklearn import SklearnStrategy
            return SklearnStrategy().refit(model, X, y, seed)

        if isinstance(model, xgb.Booster):
            config = json.loads(model.save_config())
            learner = config.get("learner", {})
            train_params = {}

            objective = learner.get("objective", {})
            obj_name = objective.get("name", None)
            if obj_name:
                train_params["objective"] = obj_name

            train_param_block = learner.get("learner_train_param", {})
            for k in ("eta", "max_depth", "subsample", "colsample_bytree",
                      "min_child_weight", "gamma", "reg_alpha", "reg_lambda",
                      "n_estimators", "num_boost_round"):
                if k in train_param_block:
                    train_params[k] = train_param_block[k]

            num_boost_round = int(train_params.pop("num_boost_round", 100))
            train_params["seed"] = seed

            dtrain = xgb.DMatrix(X, label=y)
            return xgb.train(train_params, dtrain, num_boost_round=num_boost_round)

        raise TypeError(
            f"XGBoostStrategy cannot refit model of type {type(model).__name__}"
        )
