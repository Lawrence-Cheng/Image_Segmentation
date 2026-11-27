"""Shared path helpers for the fundamentals scripts."""
import os

import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "results", "fundamentals")


def data_image(name):
    """Return the path of an image inside data/."""
    return os.path.join(DATA_DIR, name)


def save_figure(name):
    """Save the current figure to results/fundamentals/ and show it when a display is available."""
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
