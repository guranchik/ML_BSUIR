import os
import re
import json
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from typing import Optional

# Импортируем конфиг (через относительный импорт, чтобы модуль работал и как package, и из GUI)
from ..config import config

pdfmetrics.registerFont(TTFont(
    "DejaVuSans",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
))

pdfmetrics.registerFont(TTFont(
    "DejaVuSans-Bold",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
))

class ReportGeneratorService:
    def __init__(self):
        # Используем пути из конфига, создаем директорию, если её нет
        self.reports_dir = config.REPORTS_STORAGE_PATH
        os.makedirs(self.reports_dir, exist_ok=True)
        self.styles = getSampleStyleSheet()
        self._font_regular = "DejaVuSans"
        self._font_bold = "DejaVuSans-Bold" 
        # Проставляем шрифты в базовых стилях, чтобы кириллица не превращалась в квадратики.
        for key in ["Normal", "Title", "Heading1", "Heading2", "Heading3", "BodyText"]:
            if key in self.styles.byName:
                self.styles[key].fontName = self._font_regular
        for key in ["Title", "Heading1", "Heading2", "Heading3"]:
            if key in self.styles.byName:
                self.styles[key].fontName = self._font_bold

    def _ensure_cyrillic_fonts(self) -> tuple[str, str]:
        """
        Регистрируем TTF/OTF со встроенной поддержкой кириллицы.
        На macOS почти всегда доступны Arial/Arial Unicode.
        Возвращаем (regular_font_name, bold_font_name) для использования в стилях.
        """
        # Имя шрифта внутри reportlab и путь к файлу
        candidates = [
            ("ArialUnicode", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
            ("ArialUnicode", "/Library/Fonts/Arial Unicode.ttf"),
            ("Arial", "/System/Library/Fonts/Supplemental/Arial.ttf"),
            ("Arial", "/Library/Fonts/Arial.ttf"),
        ]
        bold_candidates = [
            ("ArialBold", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
            ("ArialBold", "/Library/Fonts/Arial Bold.ttf"),
            ("ArialUnicodeBold", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
            ("ArialUnicodeBold", "/Library/Fonts/Arial Unicode.ttf"),
        ]

        regular_name = "Helvetica"
        bold_name = "Helvetica-Bold"

        for name, path in candidates:
            if os.path.exists(path):
                try:
                    if pdfmetrics.getFont(name) is None:
                        raise KeyError
                except Exception:
                    try:
                        pdfmetrics.registerFont(TTFont(name, path))
                    except Exception:
                        continue
                regular_name = name
                break

        for name, path in bold_candidates:
            if os.path.exists(path):
                try:
                    if pdfmetrics.getFont(name) is None:
                        raise KeyError
                except Exception:
                    try:
                        pdfmetrics.registerFont(TTFont(name, path))
                    except Exception:
                        continue
                bold_name = name
                break

        return regular_name, bold_name

    def generate_comprehensive_report(
        self,
        analysis_results: dict,
        filename_prefix: str = "csa_report",
        report_title: Optional[str] = None,
    ) -> str:
        """
        Генерирует PDF-отчет по тем секциям, которые реально присутствуют в analysis_results.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_prefix = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(filename_prefix))[:180]
        if not safe_prefix.strip("_"):
            safe_prefix = "csa_report"
        filename = f"{safe_prefix}_{timestamp}.pdf"
        filepath = os.path.join(self.reports_dir, filename)

        doc = SimpleDocTemplate(filepath, pagesize=A4)
        story = []

        def _p(text: str, style: str = "Normal"):
            story.append(Paragraph(text, self.styles[style]))

        def _kv_table(rows, col_widths=(7.0 * cm, 7.0 * cm)):
            table = Table([["Показатель", "Значение"]] + rows, colWidths=list(col_widths))
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E2E2E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, 0), self._font_bold),
                ("FONTSIZE", (0, 0), (-1, 0), 10),
                ("FONTNAME", (0, 1), (-1, -1), self._font_regular),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F3F3F3")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ]))
            return table

        # Заголовок (по режиму/составу секций)
        inferred_sections = []
        if "correlation_matrix" in analysis_results:
            inferred_sections.append("корреляционный")
        if "factor_loadings" in analysis_results:
            inferred_sections.append("факторный")
        if "nn_metrics" in analysis_results:
            inferred_sections.append("нейросетевой")

        if report_title:
            title = report_title
        elif inferred_sections:
            title = "Отчет: " + " + ".join(inferred_sections) + " анализ (CSA)"
        else:
            title = "Отчет по анализу (CSA)"

        story.append(Paragraph(title, self.styles["Title"]))
        story.append(Spacer(1, 12))
        if inferred_sections:
            _p(
                "Отчет сформирован автоматически. Ниже приведены результаты по разделам: "
                + ", ".join(inferred_sections)
                + "."
            )
        else:
            _p("Отчет сформирован автоматически.")
        story.append(Spacer(1, 10))

        # 1. Секция корреляционного анализа
        if "correlation_matrix" in analysis_results:
            story.append(Paragraph("1. Корреляционный анализ", self.styles["Heading1"]))
            _p(
                "Корреляция Пирсона показывает линейную связь между числовыми признаками: "
                "r близко к 1 или -1 означает сильную связь, r около 0 означает слабую линейную связь."
            )
            story.append(Spacer(1, 12))
            
            # Вставляем график, если он был сгенерирован
            if "corr_plot_path" in analysis_results and os.path.exists(analysis_results["corr_plot_path"]):
                img = Image(analysis_results["corr_plot_path"], width=400, height=300)
                story.append(img)
            story.append(Spacer(1, 12))

            high_pairs = analysis_results.get("high_corr_pairs") or []
            if isinstance(high_pairs, list) and high_pairs:
                story.append(Paragraph("Сильные корреляции (|r| ≥ 0.7)", self.styles["Heading2"]))
                _p(
                    "Это пары признаков, которые могут указывать на мультиколлинеарность (избыточность признаков) "
                    "или на фактическую зависимость между показателями."
                )
                rows = []
                for pair in high_pairs[:15]:
                    f1 = str(pair.get("feature_1", ""))
                    f2 = str(pair.get("feature_2", ""))
                    r = pair.get("correlation", "")
                    try:
                        r_s = f"{float(r):.4f}"
                    except Exception:
                        r_s = str(r)
                    rows.append([f"{f1} ↔ {f2}", r_s])
                story.append(_kv_table(rows, col_widths=(10.0 * cm, 4.0 * cm)))
                story.append(Spacer(1, 12))

        # 2. Секция факторного анализа
        if "factor_loadings" in analysis_results:
            story.append(Paragraph("2. Факторный анализ", self.styles["Heading1"]))
            _p(
                "Факторный анализ пытается объяснить наблюдаемые переменные через небольшое число скрытых факторов. "
                "Факторные нагрузки показывают, какие признаки сильнее связаны с каждым фактором "
                "(по модулю чем больше, тем сильнее)."
            )
            story.append(Spacer(1, 12))
            
            if "factor_plot_path" in analysis_results and os.path.exists(analysis_results["factor_plot_path"]):
                img = Image(analysis_results["factor_plot_path"], width=400, height=300)
                story.append(img)
            story.append(Spacer(1, 12))

            # Таблица топ-нагрузок по факторам (если есть структуры в виде dict)
            loadings = analysis_results.get("factor_loadings")
            if isinstance(loadings, dict) and loadings:
                try:
                    # loadings: {feature: {Factor_1: v, ...}, ...}
                    factors = []
                    for _feat, fvals in loadings.items():
                        if isinstance(fvals, dict):
                            for f in fvals.keys():
                                if f not in factors:
                                    factors.append(f)
                    factors = factors[:6]

                    story.append(Paragraph("Топ-признаки по каждому фактору (|loading|)", self.styles["Heading2"]))
                    for f in factors:
                        ranked = []
                        for feat, fvals in loadings.items():
                            if not isinstance(fvals, dict):
                                continue
                            if f not in fvals:
                                continue
                            try:
                                val = float(fvals[f])
                            except Exception:
                                continue
                            ranked.append((feat, val))
                        ranked.sort(key=lambda x: abs(x[1]), reverse=True)
                        rows = [[str(name), f"{val:.4f}"] for name, val in ranked[:10]]
                        story.append(Paragraph(f, self.styles["Heading3"]))
                        story.append(_kv_table(rows, col_widths=(10.0 * cm, 4.0 * cm)))
                        story.append(Spacer(1, 10))
                except Exception:
                    pass

            noise_var = analysis_results.get("factor_noise_variance")
            if noise_var is not None:
                story.append(Paragraph("Шумовая дисперсия (оценка специфической вариативности)", self.styles["Heading2"]))
                _p(
                    "Чем выше шумовая дисперсия признака, тем меньше он объясняется общими факторами. "
                    "Значения приводятся в порядке исходных признаков (если доступны)."
                )
                _p(f"<font size=9>{str(noise_var)}</font>")
                story.append(Spacer(1, 10))

        # 3. Секция нейросетевого анализа
        if "nn_metrics" in analysis_results:
            story.append(Paragraph("3. Нейросетевой анализ (MLP)", self.styles["Heading1"]))
            _p(
                "MLPRegressor обучается предсказывать целевую переменную по числовым признакам. "
                "Оценка приведена на тестовой выборке (случайное разбиение 80/20)."
            )
            story.append(Spacer(1, 12))
            
            # Формируем таблицу с метриками
            metrics_data = [["Метрика", "Значение"]]
            for key, value in analysis_results["nn_metrics"].items():
                # Форматируем значения до 4 знаков после запятой
                formatted_val = f"{value:.4f}" if isinstance(value, float) else str(value)
                metrics_data.append([key, formatted_val])
                
            table = Table(metrics_data, colWidths=[200, 200])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), self._font_bold),
                ('FONTNAME', (0, 1), (-1, -1), self._font_regular),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            story.append(table)
            story.append(Spacer(1, 10))
            _p(
                "Интерпретация: R2_score ближе к 1 означает хорошее качество; RMSE/MAE измеряются в единицах целевой "
                "переменной (меньше лучше)."
            )

        notices = analysis_results.get("notices")
        if isinstance(notices, list) and notices:
            story.append(Spacer(1, 10))
            story.append(Paragraph("Примечания по прогону", self.styles["Heading2"]))
            for n in notices[:12]:
                _p(f"- {str(n)}")

        # Генерация документа
        doc.build(story)
        return filepath
