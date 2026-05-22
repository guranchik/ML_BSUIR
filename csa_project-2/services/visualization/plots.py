from __future__ import annotations

import os
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd
import seaborn as sns

from ..config import config


class VisualizationService:
    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = output_dir or config.IMAGE_STORAGE_PATH
        os.makedirs(self.output_dir, exist_ok=True)

    def plot_correlation_heatmap(
        self, corr_matrix: pd.DataFrame, filename: str = "corr_heatmap.png"
    ):
        """Рисует и сохраняет тепловую карту корреляций."""
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            corr_matrix,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            vmin=-1,
            vmax=1,
        )
        plt.title("Матрица корреляций")
        plt.tight_layout()

        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()
        return filepath

    def plot_factor_loadings(
        self, loadings: pd.DataFrame, filename: str = "factor_loadings.png"
    ):
        """Визуализация факторных нагрузок (тепловая карта)."""
        plt.figure(figsize=(8, 6))
        sns.heatmap(loadings, annot=True, cmap="viridis", fmt=".2f")
        plt.title("Факторные нагрузки")
        plt.tight_layout()

        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close()
        return filepath
