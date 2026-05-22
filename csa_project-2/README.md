# CSA Core Services

Python-проект собран по предоставленным методическим материалам системы комплексного статистического анализа (CSA).

## Структура

```text
services/
├── __init__.py
├── init.py
├── config.py
├── dispatcher.py
├── exceptions.py
├── logging_config.py
├── data_loader/
│   ├── __init__.py
│   └── service.py
├── preprocessor/
│   ├── __init__.py
│   ├── service.py
│   ├── cleaners.py
│   ├── transformers.py
│   └── validators.py
└── regression_analysis/
    ├── __init__.py
    ├── service.py
    ├── linear_models.py
    ├── logistic_models.py
    ├── regularized_models.py
    └── diagnostics.py
```

Также в проект добавлен блок **комплексного (многомерного) анализа**: предобработка → корреляции → (опционально) факторный анализ → визуализации → (опционально) нейросеть (MLP) → PDF-отчет.

## Установка зависимостей

```bash
pip install -r requirements.txt
```

## Быстрый старт (GUI)

В репозитории есть простой веб-интерфейс на Flask: `csa_gui_html/app.py`.

```bash
cd csa_gui_html
python app.py
```

Откройте в браузере `http://127.0.0.1:5000` и загрузите файл (CSV/XLSX/DOCX-таблица).

## Режимы

1. Регрессионный анализ: sklearn-модель + диагностика + JSON результата (выводится в GUI).
2. Корреляционный + факторный + нейросетевой анализ: корреляции + тепловая карта + факторные нагрузки + (если указана числовая цель) MLP + PDF-отчет.

## Документация

Смотри `docs/` в корне репозитория:

- `docs/BEFORE_YOU_RUN.md` — что нужно перед анализом и чего ждать на выходе.
- `docs/USER_GUIDE.md` — руководство пользователя (GUI/запуск/интерпретация).
