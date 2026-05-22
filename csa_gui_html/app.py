import os
import sys
from pathlib import Path

from flask import Flask, abort, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

GUI_PATH = Path(__file__).resolve().parent
CSA_PROJECT_PATH = (GUI_PATH / "../csa_project-2").resolve()

# Пути CSA
CSA_DATA_PATH = CSA_PROJECT_PATH / "data"
CSA_RESULTS_PATH = CSA_PROJECT_PATH / "results"
CSA_REPORTS_PATH = CSA_PROJECT_PATH / "reports"
CSA_IMAGES_PATH = CSA_REPORTS_PATH / "images"
CSA_MPLCONFIG_PATH = CSA_PROJECT_PATH / ".mplconfig"

CSA_DATA_PATH.mkdir(parents=True, exist_ok=True)
CSA_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
CSA_REPORTS_PATH.mkdir(parents=True, exist_ok=True)
CSA_IMAGES_PATH.mkdir(parents=True, exist_ok=True)
CSA_MPLCONFIG_PATH.mkdir(parents=True, exist_ok=True)

# Важно: задаём переменные окружения ДО импорта services
os.environ["CSA_DATA_PATH"] = str(CSA_DATA_PATH)
os.environ["CSA_RESULTS_PATH"] = str(CSA_RESULTS_PATH)
os.environ["CSA_REPORTS_PATH"] = str(CSA_REPORTS_PATH)
os.environ["CSA_IMAGES_PATH"] = str(CSA_IMAGES_PATH)
os.environ.setdefault("MPLCONFIGDIR", str(CSA_MPLCONFIG_PATH))

sys.path.insert(0, str(CSA_PROJECT_PATH))

from services.multivariate_analysis.sync_pipeline import (
    run_correlation_analysis_sync,
    run_factor_analysis_sync,
    run_neural_network_analysis_sync,
)
from services.regression_analysis.service import RegressionAnalysisService

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".docx"}

app = Flask(
    __name__,
    template_folder=str(GUI_PATH / "templates"),
    static_folder=str(GUI_PATH / "static"),
)

REPORTS_ROOT = CSA_REPORTS_PATH.resolve()


@app.route("/reports/<path:subpath>")
def serve_report_asset(subpath):
    """Отдаёт PDF/PNG из каталога reports (графики и отчёты комплексного анализа)."""
    if (
        not subpath
        or ".." in subpath
        or subpath.startswith(("/", "\\"))
    ):
        abort(404)
    candidate = (REPORTS_ROOT / subpath).resolve()
    try:
        candidate.relative_to(REPORTS_ROOT)
    except ValueError:
        abort(404)
    if not candidate.is_file():
        abort(404)
    return send_from_directory(str(REPORTS_ROOT), subpath, as_attachment=False)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    corr_result = None
    factor_result = None
    nn_result = None
    error = None
    uploaded_dataset_id = None
    uploaded_filename = None
    saved_path = None
    target_column_value = "salary"
    feature_columns_value = "age,experience"
    method_value = "linear"
    analysis_mode_value = "regression"

    if request.method == "POST":
        try:
            file = request.files.get("dataset_file")

            if file is None or file.filename == "":
                raise ValueError("Файл датасета не выбран")

            filename = secure_filename(file.filename)
            extension = Path(filename).suffix.lower()

            if extension not in ALLOWED_EXTENSIONS:
                raise ValueError("Поддерживаются только файлы CSV, XLSX и DOCX")

            dataset_id = Path(filename).stem
            save_path = CSA_DATA_PATH / filename
            file.save(save_path)

            uploaded_dataset_id = dataset_id
            uploaded_filename = filename
            saved_path = str(save_path)

            analysis_mode_value = (
                request.form.get("analysis_mode") or "regression"
            ).strip()
            target_column = (request.form.get("target_column") or "").strip()
            feature_columns_raw = (request.form.get("feature_columns") or "").strip()
            method = request.form.get("method") or "linear"
            target_column_value = target_column
            feature_columns_value = feature_columns_raw
            method_value = method

            if analysis_mode_value == "regression":
                if not target_column:
                    raise ValueError("Не указана целевая переменная")
                if not feature_columns_raw:
                    raise ValueError("Не указаны признаки")

                feature_columns = [
                    col.strip()
                    for col in feature_columns_raw.split(",")
                    if col.strip()
                ]

                service = RegressionAnalysisService()
                result = service.analyze(
                    dataset_id=dataset_id,
                    params={
                        "target_column": target_column,
                        "feature_columns": feature_columns,
                        "method": method,
                        "test_size": 0.2,
                        "cv_folds": 3,
                    },
                )

            elif analysis_mode_value == "corr":
                corr_result = run_correlation_analysis_sync(dataset_id=dataset_id)

            elif analysis_mode_value == "factor":
                factor_result = run_factor_analysis_sync(dataset_id=dataset_id)

            elif analysis_mode_value == "nn":
                feature_columns = (
                    [
                        col.strip()
                        for col in feature_columns_raw.split(",")
                        if col.strip()
                    ]
                    if feature_columns_raw
                    else None
                )
                nn_result = run_neural_network_analysis_sync(
                    dataset_id=dataset_id,
                    target_column=target_column,
                    feature_columns=feature_columns,
                )
            else:
                raise ValueError("Неизвестный режим анализа")

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        result=result,
        corr_result=corr_result,
        factor_result=factor_result,
        nn_result=nn_result,
        error=error,
        uploaded_dataset_id=uploaded_dataset_id,
        uploaded_filename=uploaded_filename,
        saved_path=saved_path,
        target_column_value=target_column_value,
        feature_columns_value=feature_columns_value,
        method_value=method_value,
        analysis_mode_value=analysis_mode_value,
    )


if __name__ == "__main__":
    print("GUI:", GUI_PATH)
    print("CSA:", CSA_PROJECT_PATH)
    print("DATA:", CSA_DATA_PATH)
    print("REPORTS:", CSA_REPORTS_PATH)
    app.run(debug=True)
