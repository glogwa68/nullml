from __future__ import annotations

import logging
from typing import Callable

from joblib import Parallel, delayed

logger = logging.getLogger(__name__)


def run_shuffled(
    refit_one_fn: Callable[[int], float],
    n_shuffles: int,
    n_jobs: int = -1,
    seed: int = 0,
) -> list[float]:
    seeds = [seed + i for i in range(n_shuffles)]
    if n_jobs == 1:
        return [refit_one_fn(s) for s in seeds]
    return Parallel(n_jobs=n_jobs)(delayed(refit_one_fn)(s) for s in seeds)
