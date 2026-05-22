from pathlib import Path

from ..celery_app import celery_app
from .sync_pipeline import run_comprehensive_analysis_sync


@celery_app.task(name="run_full_analysis_pipeline")
def run_full_analysis_pipeline(file_path: str, user_id: str):
    """
    Фоновая задача: тот же пайплайн, что и в GUI (dataset_id из имени файла).
    target_column/feature_columns можно расширить при вызове .delay через kwargs позже.
    """
    dataset_id = Path(file_path).stem
    out = run_comprehensive_analysis_sync(
        dataset_id=dataset_id,
        target_column=None,
        feature_columns=None,
    )
    return {"status": "success", **out}
