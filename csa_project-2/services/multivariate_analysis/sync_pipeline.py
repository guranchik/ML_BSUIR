"""
Синхронные анализы для веб-GUI (без Celery/Redis):

- корреляционный анализ (корреляции + heatmap + PDF)
- факторный анализ (factor loadings + heatmap + PDF)
- нейросетевой анализ (MLP по числовой цели + метрики + PDF)
- комбинированный пайплайн (корреляция → факторы → MLP → PDF) оставлен для совместимости
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import config
from ..preprocessor.service import PreprocessorService
from ..report_generator.service import ReportGeneratorService
from ..visualization.plots import VisualizationService
from .correlation import CorrelationService
from .factor_analysis import FactorAnalysisService
from .neural_network import NeuralNetworkService


def _reports_base() -> Path:
    return Path(config.REPORTS_STORAGE_PATH).resolve()


def artifact_relpath(absolute_path: str | Path) -> str:
    """Путь файла относительно REPORTS_STORAGE_PATH (для url_for в Flask)."""
    abs_p = Path(absolute_path).resolve()
    base = _reports_base()
    try:
        return str(abs_p.relative_to(base))
    except ValueError:
        return abs_p.name


def _preprocess_and_load(dataset_id: str) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    preprocessor = PreprocessorService()
    prep = preprocessor.process(
        dataset_id,
        operations=[
            {"type": "handle_missing", "parameters": {"strategy": "fill_median"}},
            {"type": "normalize", "parameters": {"method": "standard"}},
        ],
    )
    processed_id = prep["processed_dataset_id"]
    df = preprocessor.get_processed_data(processed_id)
    if df is None or df.empty:
        raise ValueError(f"Не удалось загрузить обработанные данные: {processed_id}")
    numeric_df = df.select_dtypes(include=[np.number])
    return processed_id, df, numeric_df


def run_correlation_analysis_sync(dataset_id: str) -> Dict[str, Any]:
    """Корреляционный анализ: матрица корреляций + heatmap + PDF."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    processed_id, _df, numeric_df = _preprocess_and_load(dataset_id)

    if numeric_df.shape[1] < 2:
        raise ValueError(
            "Для корреляционного анализа нужно минимум 2 числовых столбца после предобработки."
        )

    results: Dict[str, Any] = {}
    notices: List[str] = []

    corr_matrix = CorrelationService.calculate_correlation(numeric_df)
    results["correlation_matrix"] = corr_matrix.to_dict()
    high_pairs = CorrelationService.get_highly_correlated_pairs(corr_matrix, threshold=0.7)
    results["high_corr_pairs"] = high_pairs

    figures_dir = Path(config.IMAGE_STORAGE_PATH)
    figures_dir.mkdir(parents=True, exist_ok=True)
    visualizer = VisualizationService(output_dir=str(figures_dir))
    corr_name = f"corr_{dataset_id}_{ts}.png"
    results["corr_plot_path"] = visualizer.plot_correlation_heatmap(corr_matrix, filename=corr_name)

    report_gen = ReportGeneratorService()
    if notices:
        results["notices"] = notices
    pdf_path = report_gen.generate_comprehensive_report(
        analysis_results=results,
        filename_prefix=f"{dataset_id}_corr",
        report_title="Отчет: корреляционный анализ (CSA)",
    )

    return {
        "processed_dataset_id": processed_id,
        "corr_relpath": artifact_relpath(results["corr_plot_path"]),
        "pdf_relpath": artifact_relpath(pdf_path),
        "high_corr_pairs": high_pairs[:30],
        "notices": notices,
    }


def run_factor_analysis_sync(dataset_id: str) -> Dict[str, Any]:
    """Факторный анализ: факторные нагрузки + heatmap + PDF."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    processed_id, _df, numeric_df = _preprocess_and_load(dataset_id)

    if numeric_df.shape[1] < 2:
        raise ValueError(
            "Для факторного анализа нужно минимум 2 числовых столбца после предобработки."
        )

    results: Dict[str, Any] = {}
    notices: List[str] = []

    n_features = numeric_df.shape[1]
    n_samples = len(numeric_df)
    fa_max = min(3, n_features - 1, max(1, n_samples // 10))
    if fa_max < 1:
        raise ValueError("Недостаточно данных для факторного анализа.")

    try:
        fa = FactorAnalysisService(n_components=fa_max)
        fa_out = fa.fit_transform(numeric_df)
        loadings = fa_out["loadings"]
        results["factor_loadings"] = loadings.to_dict()
        results["factor_noise_variance"] = (
            fa_out.get("noise_variance").tolist()
            if hasattr(fa_out.get("noise_variance"), "tolist")
            else fa_out.get("noise_variance")
        )

        figures_dir = Path(config.IMAGE_STORAGE_PATH)
        figures_dir.mkdir(parents=True, exist_ok=True)
        visualizer = VisualizationService(output_dir=str(figures_dir))
        fac_name = f"factor_loadings_{dataset_id}_{ts}.png"
        results["factor_plot_path"] = visualizer.plot_factor_loadings(loadings, filename=fac_name)
    except Exception as exc:
        raise ValueError(f"Факторный анализ не выполнен: {exc}")

    report_gen = ReportGeneratorService()
    if notices:
        results["notices"] = notices
    pdf_path = report_gen.generate_comprehensive_report(
        analysis_results=results,
        filename_prefix=f"{dataset_id}_factor",
        report_title="Отчет: факторный анализ (CSA)",
    )

    return {
        "processed_dataset_id": processed_id,
        "factor_relpath": artifact_relpath(results["factor_plot_path"]),
        "pdf_relpath": artifact_relpath(pdf_path),
        "notices": notices,
    }


def run_neural_network_analysis_sync(
    dataset_id: str,
    target_column: str,
    feature_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Нейросетевой анализ: MLPRegressor по числовой цели + метрики + PDF."""
    processed_id, df, numeric_df = _preprocess_and_load(dataset_id)

    tgt = (target_column or "").strip()
    if not tgt:
        raise ValueError("Для нейросетевого анализа нужно указать целевую переменную.")
    if tgt not in df.columns:
        raise ValueError(f"Столбец «{tgt}» не найден.")
    if not pd.api.types.is_numeric_dtype(df[tgt]):
        raise ValueError(f"Целевая переменная «{tgt}» не числовая — MLP невозможен.")

    if feature_columns:
        feats = [
            c
            for c in feature_columns
            if c in df.columns
            and c != tgt
            and pd.api.types.is_numeric_dtype(df[c])
        ]
    else:
        feats = [c for c in numeric_df.columns if c != tgt and c in df.columns]

    if not feats:
        raise ValueError("Нет числовых признаков для MLP (после фильтрации осталась только цель или текстовые колонки).")

    block = df[feats + [tgt]].dropna()
    if len(block) < 10:
        raise ValueError("Мало наблюдений для MLP (нужно ≥ 10 строк без пропусков).")

    results: Dict[str, Any] = {}
    notices: List[str] = []

    nn = NeuralNetworkService()
    raw = nn.train_and_evaluate(block[feats], block[tgt])
    nn_metrics_dict = {
        k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in raw.items()
    }
    results["nn_metrics"] = nn_metrics_dict
    results["notices"] = notices

    report_gen = ReportGeneratorService()
    pdf_path = report_gen.generate_comprehensive_report(
        analysis_results=results,
        filename_prefix=f"{dataset_id}_nn",
        report_title="Отчет: нейросетевой анализ (MLP) (CSA)",
    )

    return {
        "processed_dataset_id": processed_id,
        "pdf_relpath": artifact_relpath(pdf_path),
        "nn_metrics": nn_metrics_dict,
        "notices": notices,
    }


def run_comprehensive_analysis_sync(
    dataset_id: str,
    target_column: Optional[str] = None,
    feature_columns: Optional[List[str]] = None,
) -> Dict[str, Any]:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    processed_id, df, numeric_df = _preprocess_and_load(dataset_id)
    if numeric_df.shape[1] < 2:
        raise ValueError(
            "Для комплексного анализа нужно минимум 2 числовых столбца после предобработки."
        )

    results: Dict[str, Any] = {}
    notices: List[str] = []

    corr_matrix = CorrelationService.calculate_correlation(numeric_df)
    results["correlation_matrix"] = corr_matrix.to_dict()
    high_pairs = CorrelationService.get_highly_correlated_pairs(
        corr_matrix, threshold=0.7
    )
    results["high_corr_pairs"] = high_pairs

    figures_dir = Path(config.IMAGE_STORAGE_PATH)
    figures_dir.mkdir(parents=True, exist_ok=True)
    visualizer = VisualizationService(output_dir=str(figures_dir))

    corr_name = f"corr_{dataset_id}_{ts}.png"
    results["corr_plot_path"] = visualizer.plot_correlation_heatmap(
        corr_matrix, filename=corr_name
    )

    n_features = numeric_df.shape[1]
    n_samples = len(numeric_df)
    fa_max = min(3, n_features - 1, max(1, n_samples // 10))
    if fa_max >= 1 and n_features >= 2:
        try:
            fa = FactorAnalysisService(n_components=fa_max)
            fa_out = fa.fit_transform(numeric_df)
            loadings = fa_out["loadings"]
            results["factor_loadings"] = loadings.to_dict()
            results["factor_noise_variance"] = (
                fa_out.get("noise_variance").tolist()
                if hasattr(fa_out.get("noise_variance"), "tolist")
                else fa_out.get("noise_variance")
            )
            fac_name = f"factor_loadings_{dataset_id}_{ts}.png"
            results["factor_plot_path"] = visualizer.plot_factor_loadings(
                loadings, filename=fac_name
            )
        except Exception as exc:
            notices.append(f"Факторный анализ пропущен: {exc}")

    tgt = (target_column or "").strip()
    nn_metrics_dict: Optional[Dict[str, Any]] = None
    if tgt and tgt in df.columns:
        if not pd.api.types.is_numeric_dtype(df[tgt]):
            notices.append(f"Целевая переменная «{tgt}» не числовая — MLP не запускался.")
        else:
            if feature_columns:
                feats = [
                    c
                    for c in feature_columns
                    if c in df.columns
                    and c != tgt
                    and pd.api.types.is_numeric_dtype(df[c])
                ]
            else:
                feats = [c for c in numeric_df.columns if c != tgt and c in df.columns]

            block = df[feats + [tgt]].dropna() if feats else pd.DataFrame()
            if feats and len(block) >= 10:
                try:
                    nn = NeuralNetworkService()
                    raw = nn.train_and_evaluate(block[feats], block[tgt])
                    nn_metrics_dict = {
                        k: float(v) if isinstance(v, (float, np.floating)) else v
                        for k, v in raw.items()
                    }
                    results["nn_metrics"] = nn_metrics_dict
                except Exception as exc:
                    notices.append(f"Нейросеть: ошибка обучения: {exc}")
            elif not feats:
                notices.append(
                    "Нет числовых признаков для MLP после фильтрации (или только цель)."
                )
            else:
                notices.append("Мало наблюдений для MLP (нужно ≥ 10 строк без пропусков).")
    elif tgt:
        notices.append(f"Столбец «{tgt}» не найден — блок MLP не выполнен.")

    report_gen = ReportGeneratorService()
    if notices:
        results["notices"] = notices
    pdf_path = report_gen.generate_comprehensive_report(
        analysis_results=results,
        filename_prefix=dataset_id,
        report_title="Отчет: корреляционный + факторный + нейросетевой анализ (CSA)",
    )

    return {
        "processed_dataset_id": processed_id,
        "corr_relpath": artifact_relpath(results["corr_plot_path"]),
        "factor_relpath": artifact_relpath(results["factor_plot_path"])
        if results.get("factor_plot_path")
        else None,
        "pdf_relpath": artifact_relpath(pdf_path),
        "high_corr_pairs": high_pairs[:30],
        "nn_metrics": nn_metrics_dict or results.get("nn_metrics"),
        "notices": notices,
    }
