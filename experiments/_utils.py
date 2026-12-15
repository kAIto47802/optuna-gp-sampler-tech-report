from __future__ import annotations

from pathlib import Path

import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend


def load_journal_study(path: Path) -> optuna.study.Study:
    return optuna.load_study(
        study_name=None,
        storage=JournalStorage(JournalFileBackend(str(path))),
    )


def extract_elapsed_time(study: optuna.study.Study) -> np.ndarray:
    assert all(trial.datetime_start is not None for trial in study.trials)
    assert all(trial.datetime_complete is not None for trial in study.trials)
    times = [
        (trial.datetime_complete - trial.datetime_start).total_seconds()  # type: ignore
        for trial in study.trials
    ]
    return np.cumsum(times)


def extract_objective_value(study: optuna.study.Study) -> np.ndarray:
    return np.array([t.value for t in study.trials])


def extract_constraint_values(study: optuna.study.Study) -> np.ndarray:
    constraint_values = [list(trial.constraints.values()) for trial in study.trials]

    values_array = np.asarray(constraint_values, dtype=float)
    assert values_array.ndim == 2
    return values_array
