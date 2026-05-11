from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nullml.refit import RefitStrategy

_STRATEGIES: list[RefitStrategy] = []


def get_strategies() -> list[RefitStrategy]:
    return list(_STRATEGIES)


def register(strategy: RefitStrategy) -> None:
    for existing in _STRATEGIES:
        if existing.name == strategy.name:
            return
    _STRATEGIES.append(strategy)
