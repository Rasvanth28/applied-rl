from __future__ import annotations

import csv
import importlib.util
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> np.random.Generator:
    """Seed python, numpy and torch. Returns a fresh numpy Generator."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)


def load_exercise(test_file: str):
    """Load the code under test for a module.

    By default this is ``modules/<mXX_name>/exercises.py`` — YOUR code.
    With ``RL_SOLUTIONS=1`` it loads ``solutions/<mXX_name>.py`` instead
    (used to verify the autograder; don't peek before you've struggled).
    """
    module_dir = Path(test_file).resolve().parent
    name = module_dir.name
    if os.environ.get("RL_SOLUTIONS") == "1":
        path = ROOT / "solutions" / f"{name}.py"
    else:
        path = module_dir / "exercises.py"
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def moving_average(x, window: int = 20) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")


def plot_curves(curves: dict, title: str = "", xlabel: str = "step", ylabel: str = "return",
                path: str | None = None, smooth: int = 1):
    """Plot {label: array (n_seeds, T) or (T,)} with mean and a 95% CI band across seeds."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, ys in curves.items():
        ys = np.atleast_2d(np.asarray(ys, dtype=float))
        if smooth > 1:
            ys = np.stack([moving_average(y, smooth) for y in ys])
        mean = ys.mean(0)
        x = np.arange(len(mean))
        ax.plot(x, mean, label=label)
        if ys.shape[0] > 1:
            se = ys.std(0, ddof=1) / np.sqrt(ys.shape[0])
            ax.fill_between(x, mean - 1.96 * se, mean + 1.96 * se, alpha=0.2)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        print(f"saved {path}")
    else:
        plt.show()
    plt.close(fig)


class CSVLogger:
    """Append-only metrics logger. One row per call, columns fixed by the first call."""

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", newline="")
        self.w = None

    def log(self, **metrics):
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(metrics))
            self.w.writeheader()
        self.w.writerow(metrics)
        self.f.flush()

    def close(self):
        self.f.close()
