import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler


class FactorAnalysisService:
    def __init__(self, n_components: int = 3, rotation=None):
        self.n_components = n_components
        # Совместимость с sklearn: параметр rotation убран из FactorAnalysis в новых версиях.
        kwargs = {"n_components": self.n_components, "random_state": 42}
        if rotation is not None:
            try:
                self.model = FactorAnalysis(**kwargs, rotation=rotation)
            except TypeError:
                self.model = FactorAnalysis(**kwargs)
        else:
            self.model = FactorAnalysis(**kwargs)
        self.scaler = StandardScaler()

    def fit_transform(self, df: pd.DataFrame) -> dict:
        """
        Проводит факторный анализ и возвращает факторные нагрузки.
        """
        # Стандартизация данных перед анализом обязательна
        scaled_data = self.scaler.fit_transform(df)

        self.model.fit(scaled_data)

        # Получаем факторные нагрузки (вклад каждой переменной в фактор)
        loadings = pd.DataFrame(
            self.model.components_.T,
            columns=[f"Factor_{i+1}" for i in range(self.n_components)],
            index=df.columns,
        )

        return {"loadings": loadings, "noise_variance": self.model.noise_variance_}
