"""Shared path helpers for the segmentation scripts.

Every script reads its input image from the first command-line argument,
or from data/astronaut.png when no argument is given. Intermediate label
maps go to outputs/ and figures go to results/.
"""
import os
import sys

import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(ROOT, "results")


def input_image(default="astronaut.png"):
    """Return the image path given on the command line, or the default image."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    return os.path.join(DATA_DIR, default)


def npz_path(name):
    """Return the path of an intermediate .npz file inside outputs/."""
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


def save_figure(name):
    """Save the current figure to results/ and show it when a display is available."""
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
