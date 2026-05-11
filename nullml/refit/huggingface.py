from __future__ import annotations

from typing import Any

try:
    from transformers import PreTrainedModel
    _HF_AVAILABLE = True
except ImportError:
    PreTrainedModel = None  # type: ignore[assignment,misc]
    _HF_AVAILABLE = False


class HuggingFaceStrategy:
    """
    Refit strategy for HuggingFace ``transformers.PreTrainedModel`` instances.

    HuggingFace training is highly contextual: it requires a ``Trainer``,
    ``TrainingArguments``, a tokenizer, and a dataset — none of which can be
    inferred automatically from (model, X, y).

    Two paths are supported:

    1. Attach a ``_nullml_trainer_factory(model, X, y, seed)`` callable to the
       model. It must return a trained model.

    2. Pass ``refit_fn=`` to ``audit()``. The audit layer injects it before
       dispatching (out of scope for this module).

    Example factory using Trainer::

        def my_trainer_factory(model, X, y, seed):
            from transformers import TrainingArguments, Trainer
            args = TrainingArguments(output_dir="./out", seed=seed, ...)
            trainer = Trainer(model=model, args=args, ...)
            trainer.train()
            return model

        model._nullml_trainer_factory = my_trainer_factory
    """

    name = "huggingface"

    def detect(self, model: Any) -> bool:
        if _HF_AVAILABLE:
            return isinstance(model, PreTrainedModel)
        for cls in type(model).__mro__:
            if cls.__module__.startswith("transformers"):
                return True
        return False

    def refit(self, model: Any, X: Any, y: Any, seed: int = 0) -> Any:
        if not _HF_AVAILABLE:
            raise ImportError(
                "transformers is not installed. "
                "Install it with: pip install transformers"
            )

        trainer_factory = getattr(model, "_nullml_trainer_factory", None)
        if callable(trainer_factory):
            return trainer_factory(model, X, y, seed)

        raise NotImplementedError(
            "HuggingFace models require a custom refit_fn that wraps "
            "Trainer.train(). Example: see docs."
        )
