"""Bilingual thesis-style reporting from measured experiment results only."""
from __future__ import annotations

import html
import io
from datetime import datetime, timezone
from typing import Any

import numpy as np


def _number(value: Any, digits: int = 4) -> str:
    try:
        if value is None or not np.isfinite(float(value)):
            return "Not available / غير متاح"
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "Not available / غير متاح"


def _rtl_paragraph(paragraph) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    p_pr = paragraph._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    bidi.set(qn("w:val"), "1")
    p_pr.append(bidi)


def _set_cell_shading(cell, fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tc_pr = cell._tc.get_or_add_tcPr()
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), fill)
    tc_pr.append(shade)


def _docx_text(doc, text: str, language: str = "en", style: str | None = None):
    paragraph = doc.add_paragraph(style=style)
    paragraph.add_run(str(text))
    if language == "ar":
        _rtl_paragraph(paragraph)
        paragraph.alignment = 2
    return paragraph


def _add_bilingual_heading(doc, en: str, ar: str, level: int = 1) -> None:
    doc.add_heading(en, level=level)
    p = doc.add_paragraph()
    p.add_run(ar)
    _rtl_paragraph(p)
    p.alignment = 2


def _pdf_arabic(text: str) -> str:
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(str(text)))
    except ImportError:
        return str(text)


def _safe(value: Any) -> str:
    return html.escape(str(value)).replace("\n", "<br/>")


def _make_docx(payload: dict, figures: list[dict]) -> bytes:
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.7)
    section.bottom_margin = Inches(.7)
    for name in ("Normal", "Body Text"):
        if name in doc.styles:
            doc.styles[name].font.name = "Arial"
            doc.styles[name].font.size = Pt(10)
    title_ar = payload.get("title_ar", "تحليل تجريبي للتعرّف على إيماءات اليد بإشارات sEMG")
    title_en = payload.get("title_en", "Experimental Analysis of Hand Gesture Recognition Using sEMG")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(title_en)
    run.bold = True
    run.font.size = Pt(18)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(title_ar).bold = True
    _rtl_paragraph(p)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Thesis experiment report | تقرير التجربة لمشروع التخرج")
    doc.add_page_break()

    # Executive summary based only on the supplied experiment outputs.
    _add_bilingual_heading(doc, "Executive summary", "الملخص التنفيذي", 1)
    ds_summary = payload.get("dataset", {})
    split_summary = payload.get("split", {})
    metrics_summary = payload.get("test_metrics", {})
    _docx_text(
        doc,
        f"Dataset: {ds_summary.get('name', 'Not recorded')}. "
        f"Classes: {', '.join(map(str, ds_summary.get('classes', []))) or 'Not recorded'}. "
        f"Feature windows: {ds_summary.get('feature_rows', 'Not recorded')}. "
        f"Split: {split_summary.get('strategy', 'Not recorded')}.",
    )
    _docx_text(
        doc,
        f"مجموعة البيانات: {ds_summary.get('name', 'غير مسجل')}. "
        f"الفئات: {', '.join(map(str, ds_summary.get('classes', []))) or 'غير مسجلة'}. "
        f"نوافذ الخصائص: {ds_summary.get('feature_rows', 'غير مسجل')}. "
        f"التقسيم: {split_summary.get('strategy', 'غير مسجل')}.",
        "ar",
    )
    for model_name in ("KNN", "PNN"):
        values = metrics_summary.get(model_name, {})
        _docx_text(
            doc,
            f"{model_name} final test — Accuracy: {_number(values.get('Accuracy'))}; "
            f"Macro-F1: {_number(values.get('Macro-F1'))}; "
            f"Balanced accuracy: {_number(values.get('Balanced accuracy'))}.",
        )
    if ds_summary.get("is_synthetic"):
        _docx_text(
            doc,
            "This is a synthetic software-validation run, not empirical evidence from measured human sEMG.",
        )
        _docx_text(
            doc,
            "هذه تجربة تحقق برمجية ببيانات اصطناعية وليست دليلاً تجريبياً مستخلصاً من قياسات sEMG بشرية.",
            "ar",
        )

    _add_bilingual_heading(doc, "Report provenance", "مصدر التقرير", 1)
    ds = payload.get("dataset", {})
    prov_en = (
        f"Dataset/file: {ds.get('name', 'Not recorded')}. "
        f"Data type: {ds.get('kind', 'Not recorded')}. "
        f"SHA-256: {ds.get('sha256', 'Not recorded')}. "
        f"Generated at: {payload.get('generated_at', datetime.now(timezone.utc).isoformat())}."
    )
    prov_ar = (
        f"ملف البيانات: {ds.get('name', 'غير مسجل')}. "
        f"نوع البيانات: {ds.get('kind', 'غير مسجل')}. "
        f"بصمة الملف SHA-256: {ds.get('sha256', 'غير مسجلة')}. "
        f"وقت إنشاء التقرير: {payload.get('generated_at', 'غير مسجل')}."
    )
    _docx_text(doc, prov_en)
    _docx_text(doc, prov_ar, "ar")
    _docx_text(doc, "This report is generated from the dataset and experiment settings explicitly supplied to the application. No missing metrics, observations, sample counts, citations, or p-values are invented.")
    _docx_text(doc, "أُنشئ هذا التقرير من مجموعة البيانات وإعدادات التجربة التي أدخلها المستخدم صراحةً. لا تُختلق مقاييس أو مشاهدات أو أعداد عينات أو مراجع أو قيم احتمالية مفقودة.", "ar")

    _add_bilingual_heading(doc, "Chapter 1 — Study scope and dataset", "الفصل الأول — نطاق الدراسة ومجموعة البيانات", 1)
    _docx_text(doc, f"Raw samples: {ds.get('raw_samples', 'Not available')}; channels: {', '.join(map(str, ds.get('channels', []))) or 'Not recorded'}; gesture classes: {', '.join(map(str, ds.get('classes', []))) or 'Not recorded'}.")
    _docx_text(doc, f"العينات الخام: {ds.get('raw_samples', 'غير متاح')}؛ القنوات: {', '.join(map(str, ds.get('channels', []))) or 'غير مسجلة'}؛ فئات الإيماءات: {', '.join(map(str, ds.get('classes', []))) or 'غير مسجلة'}.", "ar")
    _docx_text(doc, f"Feature rows used in the experiment: {ds.get('feature_rows', 'Not available')}; selected features: {', '.join(map(str, payload.get('features', []))) or 'Not recorded'}.")
    _docx_text(doc, f"صفوف الخصائص المستخدمة في التجربة: {ds.get('feature_rows', 'غير متاح')}؛ الخصائص المختارة: {', '.join(map(str, payload.get('features', []))) or 'غير مسجلة'}.", "ar")
    quality = payload.get("quality_report") or ds.get("quality_report") or {}
    if quality:
        doc.add_heading("Dataset quality assessment", level=2)
        quality_rows = [
            ("Rows", quality.get("rows", "N/A")),
            ("Columns", quality.get("columns", "N/A")),
            ("Missing class labels", quality.get("missing_labels", "N/A")),
            ("Exact duplicate rows (not automatically removed)", quality.get("exact_duplicate_rows", "N/A")),
            ("Subjects", quality.get("subjects", "Not identified")),
            ("Recordings", quality.get("recordings", "Not identified")),
        ]
        quality_table = doc.add_table(rows=1, cols=2)
        quality_table.style = "Light Shading Accent 1"
        for cell, value in zip(quality_table.rows[0].cells, ["Quality indicator", "Observed value"]):
            cell.text = value
        for key, value in quality_rows:
            cells = quality_table.add_row().cells
            cells[0].text = str(key)
            cells[1].text = str(value)
        _docx_text(doc, "تقييم جودة البيانات", "ar")
        _docx_text(
            doc,
            f"عدد الصفوف: {quality.get('rows', 'غير متاح')}؛ "
            f"التسميات المفقودة: {quality.get('missing_labels', 'غير متاح')}؛ "
            f"الصفوف المتطابقة تماماً: {quality.get('exact_duplicate_rows', 'غير متاح')}.",
            "ar",
        )
        missing_channels = quality.get("missing_channel_values", {})
        if missing_channels:
            missing_table = doc.add_table(rows=1, cols=2)
            missing_table.style = "Light Shading Accent 1"
            for cell, value in zip(missing_table.rows[0].cells, ["Channel", "Missing / non-numeric values"]):
                cell.text = value
            for channel, count in missing_channels.items():
                cells = missing_table.add_row().cells
                cells[0].text = str(channel)
                cells[1].text = str(count)
        class_counts = ds.get("class_window_counts") or quality.get("gesture_counts", {})
        if class_counts:
            doc.add_heading("Gesture class distribution", level=2)
            class_table = doc.add_table(rows=1, cols=2)
            class_table.style = "Light Shading Accent 1"
            for cell, value in zip(class_table.rows[0].cells, ["Gesture class", "Window / sample count"]):
                cell.text = value
            for name, count in sorted(class_counts.items(), key=lambda item: str(item[0])):
                cells = class_table.add_row().cells
                cells[0].text = str(name)
                cells[1].text = str(count)
    cleaning = payload.get("cleaning_log") or ds.get("cleaning_log") or {}
    if cleaning:
        _docx_text(
            doc,
            f"Cleaning audit — input rows: {cleaning.get('input_rows', 'N/A')}; "
            f"output rows: {cleaning.get('output_rows', 'N/A')}; "
            f"removed rows: {cleaning.get('rows_removed_total', 0)}; "
            f"operations: {', '.join(cleaning.get('operations', []))}.",
        )
        _docx_text(
            doc,
            f"سجل التنظيف — الصفوف الداخلة: {cleaning.get('input_rows', 'غير متاح')}؛ "
            f"الصفوف الناتجة: {cleaning.get('output_rows', 'غير متاح')}؛ "
            f"الصفوف المستبعدة: {cleaning.get('rows_removed_total', 0)}؛ "
            f"الإجراءات: {', '.join(cleaning.get('operations', []))}.",
            "ar",
        )

    feature_summary = payload.get("feature_summary", [])
    if feature_summary:
        doc.add_heading("Descriptive feature statistics by gesture", level=2)
        summary_table = doc.add_table(rows=1, cols=6)
        summary_table.style = "Light Shading Accent 1"
        for cell, value in zip(
            summary_table.rows[0].cells,
            ["Gesture class", "Feature", "Windows (n)", "Mean", "SD", "Median"],
        ):
            cell.text = value
        for record in feature_summary:
            cells = summary_table.add_row().cells
            values = [
                record.get("class", ""),
                record.get("feature", ""),
                record.get("count", ""),
                _number(record.get("mean")),
                _number(record.get("std")),
                _number(record.get("median")),
            ]
            for cell, value in zip(cells, values):
                cell.text = str(value)
        _docx_text(
            doc,
            "الإحصاءات الوصفية للخصائص حسب فئة الحركة. يعرض التقرير حتى أول 20 خاصية مختارة لتجنب اتساع الجداول؛ تبقى جميع الخصائص متاحة في ملف الخصائص CSV.",
            "ar",
        )

    if ds.get("is_synthetic"):
        _docx_text(doc, "CRITICAL: this run uses synthetic demonstration data. Its scores are software-pipeline checks only and must not be reported as empirical findings from human sEMG recordings.", "en")
        _docx_text(doc, "تنبيه جوهري: تستخدم هذه التجربة بيانات اصطناعية توضيحية. تُعد نتائجها فحصًا لمسار البرنامج فقط ولا يجوز عرضها بوصفها نتائج تجريبية لقياسات sEMG بشرية.", "ar")

    _add_bilingual_heading(doc, "Chapter 2 — Signal preprocessing and feature extraction", "الفصل الثاني — المعالجة المسبقة واستخراج الخصائص", 1)
    prep = payload.get("preprocessing", {})
    details_en = (
        f"Sampling rate: {prep.get('sampling_rate_hz', 'Not recorded')} Hz. "
        f"Band-pass: {prep.get('bandpass_hz') or 'not applied'}. "
        f"Notch: {prep.get('notch_hz') or 'not applied'}. "
        f"Filter order: {prep.get('filter_order') or 'not applicable'}. "
        f"Window length: {prep.get('window_samples', 'Not recorded')} samples; "
        f"overlap: {prep.get('overlap_percent', 'Not recorded')}%."
    )
    details_ar = (
        f"تردد أخذ العينات: {prep.get('sampling_rate_hz', 'غير مسجل')} هرتز. "
        f"مرشح Band-pass: {prep.get('bandpass_hz') or 'لم يطبق'}. "
        f"مرشح Notch: {prep.get('notch_hz') or 'لم يطبق'}. "
        f"رتبة المرشح: {prep.get('filter_order') or 'غير مطبقة'}. "
        f"طول النافذة: {prep.get('window_samples', 'غير مسجل')} عينة؛ "
        f"التداخل: {prep.get('overlap_percent', 'غير مسجل')}%."
    )
    _docx_text(doc, details_en)
    _docx_text(doc, details_ar, "ar")
    duration_ms = prep.get("window_duration_ms")
    if duration_ms is None:
        window_duration_en = (
            f"{prep.get('window_samples', 'Not recorded')} samples "
            "(sampling rate unavailable; duration in milliseconds not determined)"
        )
        window_duration_ar = (
            f"{prep.get('window_samples', 'غير مسجل')} عينة "
            "(تردد أخذ العينات غير متوفر؛ لم تُحدد المدة بالمللي ثانية)"
        )
    else:
        window_duration_en = f"{_number(duration_ms, 2)} ms"
        window_duration_ar = f"{_number(duration_ms, 2)} مللي ثانية"
    _docx_text(
        doc,
        f"Window duration: {window_duration_en}; step: "
        f"{prep.get('step_samples', 'Not recorded')} samples; "
        f"filter segments processed: {prep.get('filter_segments_processed', 0)}; "
        f"filter segments skipped: {prep.get('filter_segments_skipped', 0)}.",
    )
    _docx_text(
        doc,
        f"مدة النافذة: {window_duration_ar}؛ "
        f"خطوة الانتقال: {prep.get('step_samples', 'غير مسجل')} عينة؛ "
        f"المقاطع التي رُشحت: {prep.get('filter_segments_processed', 0)}؛ "
        f"المقاطع التي لم ترشح: {prep.get('filter_segments_skipped', 0)}.",
        "ar",
    )
    for note in payload.get("processing_notes", prep.get("processing_notes", [])):
        _docx_text(doc, str(note))
    _docx_text(
        doc,
        "ملاحظات المعالجة الآلية: " + "؛ ".join(
            map(str, payload.get("processing_notes", prep.get("processing_notes", [])))
        ),
        "ar",
    )
    _docx_text(
        doc,
        f"Selected time-domain features: {', '.join(map(str, payload.get('features', [])))}.",
    )
    _docx_text(
        doc,
        f"الخصائص الزمنية المختارة: {', '.join(map(str, payload.get('features', [])))}.",
        "ar",
    )
    _docx_text(doc, "Features were calculated with the implementations selected in the application. Filtering is only described as applied when the corresponding preprocessing option was enabled; no unrecorded filtering is assumed.")
    _docx_text(doc, "حُسبت الخصائص باستخدام الإعدادات المختارة في التطبيق. ولا يذكر التقرير تطبيق الترشيح إلا عند تفعيله فعليًا؛ ولا يفترض أي ترشيح لم يُسجّل.", "ar")

    _add_bilingual_heading(doc, "Chapter 3 — Experimental design", "الفصل الثالث — تصميم التجربة", 1)
    split = payload.get("split", {})
    _docx_text(doc, f"Split strategy: {split.get('strategy', 'Not recorded')}. Counts — train: {split.get('train', 'N/A')}; validation: {split.get('validation', 'N/A')}; test: {split.get('test', 'N/A')}. Random seed: {payload.get('seed', 'Not recorded')}.")
    _docx_text(doc, f"استراتيجية التقسيم: {split.get('strategy', 'غير مسجلة')}. الأعداد — التدريب: {split.get('train', 'غير متاح')}؛ التحقق: {split.get('validation', 'غير متاح')}؛ الاختبار: {split.get('test', 'غير متاح')}. البذرة العشوائية: {payload.get('seed', 'غير مسجلة')}.", "ar")
    split_class_counts = payload.get("split_class_counts", {})
    if split_class_counts:
        doc.add_heading("Class coverage across partitions", level=2)
        partition_names = ("train", "validation", "test")
        class_names = sorted({
            str(class_name)
            for counts in split_class_counts.values()
            for class_name in counts
        })
        class_table = doc.add_table(rows=1, cols=1 + len(partition_names))
        class_table.style = "Light Shading Accent 1"
        for cell, value in zip(class_table.rows[0].cells, ["Class", *partition_names]):
            cell.text = value
        for class_name in class_names:
            cells = class_table.add_row().cells
            cells[0].text = class_name
            for column_index, partition in enumerate(partition_names, start=1):
                cells[column_index].text = str(
                    split_class_counts.get(partition, {}).get(class_name, 0)
                )
        _docx_text(doc, "يبين الجدول تغطية كل فئة داخل التدريب والتحقق والاختبار.", "ar")
    design = payload.get("experiment_design", {})
    if design:
        _docx_text(
            doc,
            f"Automatic design recommendation: {design.get('strategy', 'not recorded')}; "
            f"minimum independent groups per class: {design.get('min_groups_per_class', 'N/A')}; "
            f"design note: {design.get('message', '')}.",
        )
        _docx_text(
            doc,
            f"التوصية التلقائية للتصميم: {design.get('strategy', 'غير مسجل')}؛ "
            f"أقل عدد مجموعات مستقلة لكل فئة: {design.get('min_groups_per_class', 'غير متاح')}؛ "
            f"ملاحظة التصميم: {design.get('message', '')}.",
            "ar",
        )

    params = payload.get("parameters", {})
    _docx_text(doc, f"Selected model parameters: KNN neighbours K={params.get('knn_k', 'N/A')}; PNN Gaussian kernel bandwidth sigma={params.get('pnn_sigma', 'N/A')}; PNN prior={params.get('pnn_prior', 'N/A')}.")
    _docx_text(doc, f"معلمات النماذج المختارة: عدد جيران KNN هو K={params.get('knn_k', 'غير متاح')}؛ عرض نواة PNN هو sigma={params.get('pnn_sigma', 'غير متاح')}؛ الاحتمال القبلي لـ PNN هو {params.get('pnn_prior', 'غير متاح')}.", "ar")
    validation_metrics = payload.get("validation_metrics", {})
    doc.add_heading("Validation metrics used for model selection", level=2)
    validation_table = doc.add_table(rows=1, cols=4)
    validation_table.style = "Light Shading Accent 1"
    for cell, value in zip(validation_table.rows[0].cells, ["Model", "Accuracy", "Macro-F1", "Balanced accuracy"]):
        cell.text = value
        _set_cell_shading(cell, "E8EEF4")
    for model in ("KNN", "PNN"):
        values = validation_metrics.get(model, {})
        cells = validation_table.add_row().cells
        for cell, value in zip(cells, [model, _number(values.get("Accuracy")), _number(values.get("Macro-F1")), _number(values.get("Balanced accuracy"))]):
            cell.text = value
    _docx_text(doc, "تُعرض مقاييس Validation التي استُخدمت لاختيار معلمات النماذج قبل تقييم مجموعة الاختبار.", "ar")
    _docx_text(doc, "The scaler is fitted on training data only. Model parameters are selected using validation data; the held-out test set is used for final evaluation and must not be used for further tuning.")
    _docx_text(doc, "يُلاءم مقياس الخصائص على بيانات التدريب فقط. تُختار معلمات النماذج باستخدام بيانات التحقق، وتُستخدم مجموعة الاختبار المنفصلة للتقييم النهائي ولا يجوز استخدامها لضبط المعلمات.", "ar")
    tuning_rows = payload.get("tuning", [])
    if tuning_rows:
        doc.add_heading("Validation hyperparameter search", level=2)
        tuning_table = doc.add_table(rows=1, cols=3)
        tuning_table.style = "Light Shading Accent 1"
        for cell, value in zip(tuning_table.rows[0].cells, ["Model", "Candidate", "Validation Macro-F1"]):
            cell.text = value
        for record in tuning_rows:
            cells = tuning_table.add_row().cells
            for cell, value in zip(
                cells,
                [
                    record.get("model", ""),
                    record.get("parameter", ""),
                    _number(record.get("validation_macro_f1")),
                ],
            ):
                cell.text = str(value)
        _docx_text(doc, "سجل جميع قيم المعلمات التي جرى تقييمها على Validation ودرجة Macro-F1 لكل مرشح.", "ar")

    _add_bilingual_heading(doc, "Chapter 4 — Results", "الفصل الرابع — النتائج", 1)
    metrics = payload.get("test_metrics", {})
    table = doc.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Light Shading Accent 1"
    headers = ["Model", "Accuracy", "Macro-F1", "Balanced accuracy"]
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
        _set_cell_shading(cell, "D9EAF7")
    for model in ("KNN", "PNN"):
        m = metrics.get(model, {})
        cells = table.add_row().cells
        values = [model, _number(m.get("Accuracy")), _number(m.get("Macro-F1")), _number(m.get("Balanced accuracy"))]
        for cell, value in zip(cells, values):
            cell.text = value
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    _docx_text(doc, "مقاييس الاختبار النهائي موضحة في الجدول أعلاه. لا تُعرض قيمة لأي مقياس غير متوفر في نتائج التجربة.", "ar")

    confusion_matrices = payload.get("confusion_matrices", {})
    class_labels = list(payload.get("classes", []))
    for model_name, matrix_values in confusion_matrices.items():
        doc.add_heading(f"{model_name} — confusion matrix", level=2)
        matrix = np.asarray(matrix_values, dtype=int)
        if matrix.ndim == 2 and matrix.shape == (len(class_labels), len(class_labels)):
            matrix_table = doc.add_table(rows=1, cols=len(class_labels) + 1)
            matrix_table.style = "Light Shading Accent 1"
            for cell, value in zip(matrix_table.rows[0].cells, ["True / Predicted", *class_labels]):
                cell.text = str(value)
            for row_index, label in enumerate(class_labels):
                cells = matrix_table.add_row().cells
                cells[0].text = str(label)
                for col_index in range(len(class_labels)):
                    cells[col_index + 1].text = str(int(matrix[row_index, col_index]))
    per_class = payload.get("per_class", {})
    for model, rows in per_class.items():
        doc.add_heading(f"{model} — per-class metrics", level=2)
        cls_table = doc.add_table(rows=1, cols=5)
        cls_table.style = "Light Shading Accent 1"
        for cell, label in zip(cls_table.rows[0].cells, ["Class", "Precision", "Recall", "F1-score", "Support"]):
            cell.text = label
        for class_name, vals in rows.items():
            cells = cls_table.add_row().cells
            for cell, value in zip(cells, [class_name, _number(vals.get("precision")), _number(vals.get("recall")), _number(vals.get("f1-score")), vals.get("support", "N/A")]):
                cell.text = str(value)

    for figure in figures:
        doc.add_heading(figure.get("caption_en", figure.get("name", "Figure")), level=2)
        _docx_text(doc, figure.get("caption_ar", "شكل توضيحي"), "ar")
        if figure.get("png"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(io.BytesIO(figure["png"]), width=Inches(6.2))

    _add_bilingual_heading(doc, "Chapter 5 — Discussion and limitations", "الفصل الخامس — المناقشة والقيود", 1)
    model_names = [m for m in ("KNN", "PNN") if metrics.get(m)]
    if len(model_names) == 2:
        best = max(model_names, key=lambda x: float(metrics[x].get("Macro-F1", -1)))
        a = float(metrics[model_names[0]].get("Macro-F1", np.nan))
        b = float(metrics[model_names[1]].get("Macro-F1", np.nan))
        diff = abs(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan
        en = f"On this held-out test partition, {best} has the higher Macro-F1. The absolute Macro-F1 difference is {_number(diff)}. This descriptive comparison does not establish statistical significance or guarantee generalisation to new subjects, sessions, devices, or protocols."
        ar = f"في قسم الاختبار المنفصل لهذه التجربة، حقق {best} قيمة Macro-F1 الأعلى. بلغ الفرق المطلق بين القيمتين {_number(diff)}. هذه مقارنة وصفية ولا تثبت الدلالة الإحصائية ولا تضمن التعميم على أشخاص أو جلسات أو أجهزة أو بروتوكولات جديدة."
        _docx_text(doc, en)
        _docx_text(doc, ar, "ar")
    else:
        _docx_text(doc, "A model comparison could not be calculated from the supplied result object.", "en")
        _docx_text(doc, "تعذر حساب مقارنة بين النموذجين من النتائج المتاحة.", "ar")
    for text in [
        "Results depend on the selected dataset, label definition, preprocessing, windowing, feature set, grouping strategy, and random seed.",
        "If windows overlap, group-aware splitting should keep related windows from the same subject/recording in a single partition.",
        "No causal, clinical, physiological, or population-level conclusion is inferred from classification scores alone.",
        "The application does not create literature references. The related-work chapter must be completed using verified scholarly sources cited by the student.",
    ]:
        _docx_text(doc, text)
    for text in [
        "تعتمد النتائج على مجموعة البيانات وتعريف الفئات والمعالجة المسبقة وتقسيم النوافذ والخصائص واستراتيجية التجميع والبذرة العشوائية المختارة.",
        "عند تداخل النوافذ، ينبغي أن يحافظ التقسيم المعتمد على المجموعات على وجود نوافذ الشخص أو التسجيل نفسه في قسم واحد فقط.",
        "لا تُستنتج علاقة سببية أو نتيجة سريرية أو فسيولوجية أو تعميم سكاني من مقاييس التصنيف وحدها.",
        "لا ينشئ التطبيق مراجع أدبية؛ يجب استكمال فصل الدراسات السابقة بمصادر علمية موثقة يتحقق منها الطالب.",
    ]:
        _docx_text(doc, text, "ar")

    _add_bilingual_heading(doc, "Chapter 6 — Conclusion and reproducibility", "الفصل السادس — الاستنتاج وقابلية إعادة التجربة", 1)
    _docx_text(doc, f"Reproducibility record: dataset SHA-256={ds.get('sha256', 'not recorded')}; random seed={payload.get('seed', 'not recorded')}; software versions={payload.get('software_versions', {})}.")
    _docx_text(doc, f"سجل إعادة التجربة: بصمة مجموعة البيانات SHA-256={ds.get('sha256', 'غير مسجلة')}؛ البذرة العشوائية={payload.get('seed', 'غير مسجلة')}؛ إصدارات البرمجيات={payload.get('software_versions', {})}.", "ar")
    _docx_text(doc, "Before submission, verify the dataset licence, cite the original dataset paper and method references, document the exact subject/session protocol, and review each figure and table against the exported raw results.")
    _docx_text(doc, "قبل التسليم، تحقق من ترخيص مجموعة البيانات، واستشهد بالبحث الأصلي للبيانات ومراجع الطرق، ووثّق بروتوكول الأشخاص والجلسات بدقة، وراجع كل شكل وجدول بمقارنته مع النتائج الخام المصدّرة.", "ar")
    _docx_text(doc, "References / المراجع: To be completed with verified publications. No bibliographic entries have been fabricated.", "en")
    # Consistent page numbering in the generated Word document.
    for report_section in doc.sections:
        footer = report_section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer.add_run("sEMG Scientific Lab | ")
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        page_field = OxmlElement("w:fldSimple")
        page_field.set(qn("w:instr"), "PAGE")
        footer._p.append(page_field)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _make_pdf(payload: dict, figures: list[dict]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
    from matplotlib import font_manager

    font_path = font_manager.findfont("DejaVu Sans")
    pdfmetrics.registerFont(TTFont("DejaVu", font_path))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleCustom", parent=styles["Title"], fontName="DejaVu", fontSize=17, leading=23, alignment=TA_CENTER, spaceAfter=12))
    styles.add(ParagraphStyle(name="HeadingCustom", parent=styles["Heading1"], fontName="DejaVu", fontSize=14, leading=19, spaceBefore=10, spaceAfter=7))
    styles.add(ParagraphStyle(name="BodyCustom", parent=styles["BodyText"], fontName="DejaVu", fontSize=8.5, leading=13, spaceAfter=6))
    styles.add(ParagraphStyle(name="ArabicCustom", parent=styles["BodyText"], fontName="DejaVu", fontSize=8.5, leading=14, alignment=TA_RIGHT, spaceAfter=7))
    styles.add(ParagraphStyle(name="ArabicHeading", parent=styles["Heading2"], fontName="DejaVu", fontSize=11, leading=16, alignment=TA_RIGHT, spaceBefore=7, spaceAfter=6))
    styles.add(ParagraphStyle(name="CaptionCustom", parent=styles["BodyText"], fontName="DejaVu", fontSize=8, leading=11, alignment=TA_CENTER, spaceAfter=5))
    story = []
    def p(text, style="BodyCustom"):
        story.append(Paragraph(_safe(text), styles[style]))
    def heading(en, ar):
        story.append(Paragraph(_safe(en), styles["HeadingCustom"]))
        story.append(Paragraph(_safe(_pdf_arabic(ar)), styles["ArabicHeading"]))

    p(payload.get("title_en", "Experimental Analysis of Hand Gesture Recognition Using sEMG"), "TitleCustom")
    p(_pdf_arabic(payload.get("title_ar", "تحليل تجريبي للتعرّف على إيماءات اليد بإشارات sEMG")), "TitleCustom")
    p("Thesis experiment report | تقرير التجربة لمشروع التخرج", "CaptionCustom")
    story.append(PageBreak())

    ds = payload.get("dataset", {})
    heading("Report provenance", "مصدر التقرير")
    p(f"Dataset/file: {ds.get('name', 'Not recorded')}; type: {ds.get('kind', 'Not recorded')}; SHA-256: {ds.get('sha256', 'Not recorded')}. Generated at: {payload.get('generated_at', 'Not recorded')}.")
    p(_pdf_arabic(f"ملف البيانات: {ds.get('name', 'غير مسجل')}؛ النوع: {ds.get('kind', 'غير مسجل')}؛ بصمة SHA-256: {ds.get('sha256', 'غير مسجلة')}. وقت الإنشاء: {payload.get('generated_at', 'غير مسجل')}."), "ArabicCustom")
    p("No metrics, observations, sample counts, citations, or p-values are invented.")
    p(_pdf_arabic("لا تُختلق مقاييس أو مشاهدات أو أعداد عينات أو مراجع أو قيم احتمالية."), "ArabicCustom")

    heading("Chapter 1 — Study scope and dataset", "الفصل الأول — نطاق الدراسة ومجموعة البيانات")
    p(f"Raw samples: {ds.get('raw_samples', 'N/A')}; feature rows: {ds.get('feature_rows', 'N/A')}; channels: {', '.join(map(str, ds.get('channels', [])))}; classes: {', '.join(map(str, ds.get('classes', [])))}.")
    p(_pdf_arabic(f"العينات الخام: {ds.get('raw_samples', 'غير متاح')}؛ صفوف الخصائص: {ds.get('feature_rows', 'غير متاح')}؛ القنوات: {', '.join(map(str, ds.get('channels', [])))}؛ الفئات: {', '.join(map(str, ds.get('classes', [])))}."), "ArabicCustom")
    if ds.get("is_synthetic"):
        p("CRITICAL: synthetic demonstration data only. Do not present these scores as empirical sEMG findings.")
        p(_pdf_arabic("تنبيه: بيانات اصطناعية توضيحية فقط. لا تعرض هذه النتائج بوصفها نتائج تجريبية لقياسات sEMG."), "ArabicCustom")

    heading("Chapter 2 — Preprocessing and features", "الفصل الثاني — المعالجة المسبقة والخصائص")
    prep = payload.get("preprocessing", {})
    p(f"Sampling rate: {prep.get('sampling_rate_hz', 'N/A')} Hz; band-pass: {prep.get('bandpass_hz') or 'not applied'}; notch: {prep.get('notch_hz') or 'not applied'}; window: {prep.get('window_samples', 'N/A')} samples; overlap: {prep.get('overlap_percent', 'N/A')}%.")
    p(_pdf_arabic(f"تردد أخذ العينات: {prep.get('sampling_rate_hz', 'غير متاح')} هرتز؛ Band-pass: {prep.get('bandpass_hz') or 'لم يطبق'}؛ Notch: {prep.get('notch_hz') or 'لم يطبق'}؛ طول النافذة: {prep.get('window_samples', 'غير متاح')}؛ التداخل: {prep.get('overlap_percent', 'غير متاح')}%."), "ArabicCustom")
    p(f"Selected features: {', '.join(map(str, payload.get('features', [])))}.")
    p(_pdf_arabic(f"الخصائص المختارة: {', '.join(map(str, payload.get('features', [])))}."), "ArabicCustom")

    heading("Chapter 3 — Experimental design", "الفصل الثالث — تصميم التجربة")
    split = payload.get("split", {})
    p(f"Split: {split.get('strategy', 'N/A')}; train={split.get('train', 'N/A')}; validation={split.get('validation', 'N/A')}; test={split.get('test', 'N/A')}; seed={payload.get('seed', 'N/A')}.")
    p(_pdf_arabic(f"التقسيم: {split.get('strategy', 'غير متاح')}؛ التدريب={split.get('train', 'غير متاح')}؛ التحقق={split.get('validation', 'غير متاح')}؛ الاختبار={split.get('test', 'غير متاح')}؛ البذرة={payload.get('seed', 'غير متاح')}."), "ArabicCustom")
    params = payload.get("parameters", {})
    p(f"KNN K={params.get('knn_k', 'N/A')}; PNN sigma={params.get('pnn_sigma', 'N/A')}; PNN prior={params.get('pnn_prior', 'N/A')}.")
    p(_pdf_arabic(f"معلمات النماذج: KNN K={params.get('knn_k', 'غير متاح')}؛ PNN sigma={params.get('pnn_sigma', 'غير متاح')}؛ الاحتمال القبلي={params.get('pnn_prior', 'غير متاح')}."), "ArabicCustom")
    p("Scaling is fitted on training data only. Validation is used for tuning; the test set is held out for final evaluation.")
    p(_pdf_arabic("يُلاءم التقييس على التدريب فقط. يُستخدم التحقق لضبط المعلمات، ويُحفظ الاختبار للتقييم النهائي."), "ArabicCustom")
    validation_metrics = payload.get("validation_metrics", {})
    p("Validation metrics used for model selection", "CaptionCustom")
    validation_rows = [["Model", "Accuracy", "Macro-F1", "Balanced accuracy"]]
    for model in ("KNN", "PNN"):
        values = validation_metrics.get(model, {})
        validation_rows.append([
            model, _number(values.get("Accuracy")),
            _number(values.get("Macro-F1")),
            _number(values.get("Balanced accuracy")),
        ])
    validation_table = Table(validation_rows, colWidths=[3*cm, 3*cm, 3*cm, 5*cm], repeatRows=1)
    validation_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF4")),
        ("GRID", (0, 0), (-1, -1), .4, colors.grey),
        ("FONTNAME", (0, 0), (-1, -1), "DejaVu"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))
    story.append(validation_table)
    story.append(Spacer(1, .2*cm))
    p(_pdf_arabic("يعرض هذا الجدول مقاييس التحقق التي استُخدمت لاختيار معلمات النماذج قبل فتح مجموعة الاختبار."), "ArabicCustom")

    heading("Chapter 4 — Results", "الفصل الرابع — النتائج")
    metrics = payload.get("test_metrics", {})
    rows = [["Model", "Accuracy", "Macro-F1", "Balanced accuracy"]]
    for model in ("KNN", "PNN"):
        m = metrics.get(model, {})
        rows.append([model, _number(m.get("Accuracy")), _number(m.get("Macro-F1")), _number(m.get("Balanced accuracy"))])
    table = Table(rows, colWidths=[3*cm, 3*cm, 3*cm, 5*cm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
        ("GRID", (0, 0), (-1, -1), .4, colors.grey),
        ("FONTNAME", (0, 0), (-1, -1), "DejaVu"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    story.append(Spacer(1, .2*cm))
    p(_pdf_arabic("تعرض الجداول المقاييس المتاحة فقط من نتائج الاختبار النهائي."), "ArabicCustom")
    for model_name, class_rows in payload.get("per_class", {}).items():
        p(f"{model_name} — per-class metrics", "CaptionCustom")
        class_table_rows = [["Class", "Precision", "Recall", "F1-score", "Support"]]
        for class_name, vals in class_rows.items():
            class_table_rows.append([
                str(class_name),
                _number(vals.get("precision")),
                _number(vals.get("recall")),
                _number(vals.get("f1-score")),
                str(vals.get("support", "N/A")),
            ])
        class_table = Table(
            class_table_rows,
            colWidths=[3.2*cm, 2.5*cm, 2.5*cm, 2.5*cm, 2.2*cm],
            repeatRows=1,
        )
        class_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF4")),
            ("GRID", (0, 0), (-1, -1), .35, colors.grey),
            ("FONTNAME", (0, 0), (-1, -1), "DejaVu"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(class_table)
        story.append(Spacer(1, .2*cm))
    for fig in figures:
        p(fig.get("caption_en", fig.get("name", "Figure")), "CaptionCustom")
        p(_pdf_arabic(fig.get("caption_ar", "شكل توضيحي")), "ArabicCustom")
        if fig.get("png"):
            img = Image(io.BytesIO(fig["png"]))
            img._restrictSize(16*cm, 9*cm)
            story.append(img)
            story.append(Spacer(1, .25*cm))

    heading("Chapter 5 — Discussion and limitations", "الفصل الخامس — المناقشة والقيود")
    models = [m for m in ("KNN", "PNN") if metrics.get(m)]
    if len(models) == 2:
        best = max(models, key=lambda x: float(metrics[x].get("Macro-F1", -1)))
        a = float(metrics[models[0]].get("Macro-F1", np.nan))
        b = float(metrics[models[1]].get("Macro-F1", np.nan))
        p(f"On this held-out test partition, {best} has the higher Macro-F1; absolute difference={_number(abs(a-b))}. This descriptive comparison does not establish statistical significance or guarantee generalisation.")
        p(_pdf_arabic(f"في قسم الاختبار المنفصل، حقق {best} قيمة Macro-F1 الأعلى؛ والفرق المطلق={_number(abs(a-b))}. هذه مقارنة وصفية لا تثبت الدلالة الإحصائية ولا تضمن التعميم."), "ArabicCustom")
    for en, ar in [
        ("Results depend on the dataset, labels, preprocessing, windowing, features, grouping, and seed.", "تعتمد النتائج على البيانات والفئات والمعالجة والنوافذ والخصائص والتجميع والبذرة العشوائية."),
        ("No clinical, physiological, causal, or population-level conclusion is inferred from classification scores alone.", "لا يُستنتج تفسير سريري أو فسيولوجي أو سببي أو سكاني من مقاييس التصنيف وحدها."),
        ("Literature references are not generated; add verified papers and dataset citations before submission.", "لا تُنشأ مراجع أدبية آليًا؛ أضف أبحاثًا موثقة ومراجع مجموعة البيانات قبل التسليم."),
    ]:
        p(en)
        p(_pdf_arabic(ar), "ArabicCustom")

    heading("Chapter 6 — Reproducibility", "الفصل السادس — قابلية إعادة التجربة")
    p(f"Dataset SHA-256: {ds.get('sha256', 'N/A')}; seed: {payload.get('seed', 'N/A')}; software: {payload.get('software_versions', {})}.")
    p(_pdf_arabic(f"بصمة البيانات SHA-256: {ds.get('sha256', 'غير متاح')}؛ البذرة: {payload.get('seed', 'غير متاح')}؛ البرمجيات: {payload.get('software_versions', {})}."), "ArabicCustom")
    p("References: to be completed with verified sources; none have been fabricated.")
    p(_pdf_arabic("المراجع: تُستكمل باستخدام مصادر موثقة؛ لم تُختلق أي مراجع."), "ArabicCustom")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=1.6*cm, leftMargin=1.6*cm, topMargin=1.5*cm, bottomMargin=1.5*cm, title="Bilingual sEMG Thesis Experiment Report")
    doc.build(story)
    return buffer.getvalue()


def build_thesis_reports(payload: dict, figures: list[dict] | None = None) -> tuple[bytes, bytes]:
    """Return bilingual thesis-style DOCX and PDF containing only supplied results."""
    if not payload.get("test_metrics"):
        raise ValueError("لا يمكن إنشاء تقرير نتائج قبل تنفيذ الاختبار النهائي.")
    figures = figures or []
    return _make_docx(payload, figures), _make_pdf(payload, figures)
