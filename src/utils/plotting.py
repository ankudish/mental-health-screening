"""Shared matplotlib style for report figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {"Normal": "#4C78A8", "Depression": "#F58518", "Suicidal": "#E45756", "Anxiety": "#72B7B2"}
ORDER = ["Normal", "Anxiety", "Depression", "Suicidal"]


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "font.size": 10, "axes.titleweight": "bold",
    })


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
