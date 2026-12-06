"""Generate a concise English study from measured experiment results."""
from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape

from docx import Document
from docx.shared import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


def _safe(value: Any, fallback: str = "Not reported") -> str:
    if value is None or (isinstance(value, str) and value == ""):
        return fallback
    return str(value)


def _study_sections(payload: dict) -> dict:
    dataset = payload.get("dataset", {})
    preprocessing = payload.get("preprocessing", {})
    split = payload.get("split", {})
    metrics = payload.get("test_metrics", {})
    parameters = payload.get("parameters", {})
    classes = payload.get("classes", dataset.get("classes", []))
    features = payload.get("features", [])
    per_class = payload.get("per_class", {})
    readiness = payload.get("readiness_report", {})
    plan = payload.get("analysis_plan", {})
    provenance = payload.get("provenance", {})
    intervals = payload.get("group_confidence_intervals", {})
    generated = payload.get("generated_at")
    if isinstance(generated, str):
        generated = generated.replace("T", " ").replace("+00:00", " UTC")[:19] + " UTC"
    participants = dataset.get("subjects")
    subject_count = len(participants) if isinstance(participants, (list, tuple, set)) else dataset.get("subject_count")
    recordings = dataset.get("recordings")
    sample_rate = preprocessing.get("sampling_rate_hz", dataset.get("sampling_rate_hz"))
    window = preprocessing.get("window_samples")
    overlap = preprocessing.get("overlap_percent")
    if window is None and preprocessing.get("window_duration_ms") and sample_rate:
        window = round(float(preprocessing["window_duration_ms"]) * float(sample_rate) / 1000)
    limitations = []
    if not sample_rate:
        limitations.append("The sampling frequency was not documented; time-based filtering was not applied.")
    if subject_count in (None, 0, 1):
        limitations.append("Only one or no participant identifier was available; these results do not establish generalisation to unseen people.")
    if "window" in _safe(split.get("strategy")).lower():
        limitations.append("The split was performed at window level; dependence between windows from the same recording may remain.")
    if not limitations:
        limitations.append("Results are limited to the uploaded dataset and the stated recording-level split; external validation is still required.")
    return {
        "date": _safe(generated, datetime.utcnow().strftime("%Y-%m-%d UTC")),
        "dataset_name": _safe(dataset.get("name", dataset.get("kind"))),
        "files": _safe(", ".join(map(str, dataset.get("files", []))) if dataset.get("files") else None),
        "raw_samples": _safe(dataset.get("raw_samples")),
        "window_count": _safe(dataset.get("feature_rows")),
        "participants": _safe(subject_count),
        "recordings": _safe(recordings),
        "channels": _safe(", ".join(map(str, dataset.get("channels", []))) if dataset.get("channels") else None),
        "sample_rate": f"{sample_rate} Hz" if sample_rate else "Not documented",
        "window": f"{window} samples" if window else _safe(preprocessing.get("window_duration_ms"), "Not reported"),
        "overlap": f"{overlap}%" if overlap is not None else "Not reported",
        "classes": ", ".join(map(str, classes)) if classes else "Not reported",
        "features": ", ".join(map(str, features)) if features else "Not reported",
        "split": _safe(split.get("strategy")),
        "train": _safe(split.get("train")),
        "validation": _safe(split.get("validation")),
        "test": _safe(split.get("test")),
        "parameters": parameters,
        "metrics": metrics,
        "per_class": per_class,
        "readiness": readiness,
        "analysis_plan": plan,
        "provenance": provenance,
        "intervals": intervals,
        "limitations": limitations,
    }


def _paragraphs(info: dict) -> tuple[str, str, str]:
    knn = info["metrics"].get("KNN", {})
    pnn = info["metrics"].get("PNN", {})
    knn_acc = knn.get("Accuracy")
    pnn_acc = pnn.get("Accuracy")
    knn_f1 = knn.get("Macro-F1")
    pnn_f1 = pnn.get("Macro-F1")
    if knn_acc is None or pnn_acc is None:
        raise ValueError("Final test metrics are required before generating the study report.")
    winner = "KNN" if knn_acc > pnn_acc else "PNN" if pnn_acc > knn_acc else "Both models achieved the same accuracy"
    abstract = (
        f"This brief study evaluated K-nearest neighbours (KNN) and a probabilistic neural network (PNN) "
        f"for classifying {len([x for x in info['classes'].split(', ') if x and x != 'Not reported'])} "
        f"surface electromyography (sEMG) gesture classes. The analysis used "
        f"{info['window_count']} feature windows from {info['dataset_name']}. On the held-out test partition, "
        f"KNN achieved {knn_acc:.3f} accuracy and {knn_f1:.3f} macro-F1; PNN achieved {pnn_acc:.3f} accuracy "
        f"and {_safe(pnn_f1)} macro-F1. {winner} had the higher observed test accuracy."
    )
    methods = (
        f"The dataset contained {info['raw_samples']} raw samples, {info['channels']} channel(s), "
        f"{info['participants']} participant(s), and {info['recordings']} recordings. Sampling rate: "
        f"{info['sample_rate']}. Windowing: {info['window']} with {info['overlap']} overlap. "
        f"The selected features were {info['features']}. Data were partitioned using {info['split']} "
        f"(training n={info['train']}, validation n={info['validation']}, test n={info['test']}). "
        f"Hyperparameters were selected using validation data; the final scaler and models were refit on training plus validation data, then evaluated on the held-out test partition."
    )
    ci = info["intervals"]
    uncertainty = (
        "Group-level 95% bootstrap intervals are reported in the appendix."
        if ci.get("available") else "No confidence interval is reported because independent test-group IDs were unavailable or insufficient."
    )
    discussion = (
        f"Observed performance favoured {winner} by test accuracy, while macro-F1 should also be considered "
        f"when gesture counts are uneven. {uncertainty} This is a descriptive comparison on one uploaded dataset; no "
        f"statistical significance or causal claim is made. The study should be repeated with independent "
        f"participants or an external dataset before making broader claims."
    )
    return abstract, methods, discussion


def build_english_study(payload: dict, figures: list[dict] | None = None) -> tuple[bytes, bytes]:
    """Return an English DOCX and PDF brief study with selected figures embedded."""
    if not payload.get("test_metrics"):
        raise ValueError("Run the final test evaluation before generating the English study.")
    info = _study_sections(payload)
    abstract, methods, discussion = _paragraphs(info)
    figures = figures or []
    chosen_figures = [f for f in figures if f.get("name") in {"class_distribution", "model_metrics", "confusion_knn", "confusion_pnn"}]

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.65)
    section.bottom_margin = Inches(.65)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(9)
    title = doc.add_heading("Brief Experimental Study", 0)
    title.alignment = 1
    sub = doc.add_paragraph("Surface EMG Gesture Classification with KNN and PNN")
    sub.alignment = 1
    doc.add_paragraph(f"Dataset: {info['dataset_name']} | Generated: {info['date']}")
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(abstract)
    doc.add_heading("Dataset and methods", level=1)
    doc.add_paragraph(methods)
    table = doc.add_table(rows=1, cols=3)
    table.style = "Light Shading Accent 1"
    for cell, text in zip(table.rows[0].cells, ["Model", "Accuracy", "Macro-F1"]):
        cell.text = text
    for model in ("KNN", "PNN"):
        values = info["metrics"].get(model, {})
        row = table.add_row().cells
        row[0].text = model
        row[1].text = f"{values.get('Accuracy', 0):.3f}"
        row[2].text = f"{values.get('Macro-F1', 0):.3f}"
    doc.add_heading("Results and interpretation", level=1)
    doc.add_paragraph(discussion)
    params = info["parameters"]
    doc.add_paragraph(
        f"Selected settings: K={_safe(params.get('knn_k'))}; "
        f"PNN sigma={_safe(params.get('pnn_sigma'))}; prior={_safe(params.get('pnn_prior'))}."
    )
    doc.add_heading("Data quality and analysis decisions", level=1)
    readiness = info["readiness"]
    checks = readiness.get("checks", {})
    doc.add_paragraph(
        f"Readiness status: {_safe(readiness.get('status'))}. "
        f"Rows: {_safe(checks.get('rows'))}; missing label rows: {_safe(checks.get('missing_label_rows'))}; "
        f"exact duplicate rows: {_safe(checks.get('exact_duplicate_rows'))}. "
        "Source data were inspected read-only; transformations are documented in the run metadata."
    )
    for note in readiness.get("warnings", []):
        doc.add_paragraph(str(note), style="List Bullet")
    plan_steps = info["analysis_plan"].get("steps", [])
    if plan_steps:
        doc.add_paragraph(
            "Analysis plan: " + "; ".join(
                f"{item.get('step')}: {item.get('action')}" for item in plan_steps
            )
        )
    doc.add_heading("Uncertainty and reproducibility", level=1)
    intervals = info["intervals"]
    if intervals.get("available"):
        doc.add_paragraph(
            f"Cluster bootstrap by independent group ({intervals.get('groups')} groups; "
            f"{intervals.get('replicates')} resamples; 95% intervals): "
            + json.dumps(intervals.get("intervals", {}), sort_keys=True)
        )
    else:
        doc.add_paragraph(_safe(intervals.get("reason"), "Confidence intervals unavailable; independent group identifiers were not provided."))
    doc.add_paragraph("Run provenance: " + json.dumps(info["provenance"], sort_keys=True, default=str))
    doc.add_heading("Limitations", level=1)
    for note in info["limitations"]:
        doc.add_paragraph(note, style="List Bullet")
    doc.add_heading("Methodological references", level=1)
    doc.add_paragraph("Scikit-learn developers. Common pitfalls and recommended practices: data leakage. https://scikit-learn.org/stable/common_pitfalls.html")
    doc.add_paragraph("Scikit-learn developers. Cross-validation: group-wise evaluation. https://scikit-learn.org/stable/modules/cross_validation.html")
    doc.add_paragraph("Consensus for Experimental Design in Electromyography (CEDE). Checklist for reporting and critically appraising studies using EMG (CEDE-Check). https://www.sciencedirect.com/science/article/pii/S105064112400018X")
    for fig in chosen_figures:
        if not fig.get("png"):
            continue
        doc.add_heading(fig.get("caption_en", fig.get("name", "Figure")), level=2)
        doc.add_picture(io.BytesIO(fig["png"]), width=Inches(5.8))
    docx_buffer = io.BytesIO()
    doc.save(docx_buffer)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="StudyTitle", parent=styles["Title"], alignment=TA_CENTER, fontSize=17, leading=21, spaceAfter=8))
    styles.add(ParagraphStyle(name="StudyBody", parent=styles["BodyText"], fontSize=8.5, leading=12, spaceAfter=6))
    pdf_buffer = io.BytesIO()
    pdf = SimpleDocTemplate(pdf_buffer, pagesize=A4, rightMargin=1.6*cm, leftMargin=1.6*cm, topMargin=1.3*cm, bottomMargin=1.3*cm)
    story = [Paragraph("Brief Experimental Study", styles["StudyTitle"]),
             Paragraph("Surface EMG Gesture Classification with KNN and PNN", styles["Heading2"]),
             Paragraph(f"Dataset: {info['dataset_name']} | Generated: {info['date']}", styles["StudyBody"]),
             Paragraph("Abstract", styles["Heading2"]), Paragraph(abstract, styles["StudyBody"]),
             Paragraph("Dataset and methods", styles["Heading2"]), Paragraph(methods, styles["StudyBody"])]
    table_data = [["Model", "Accuracy", "Macro-F1"]]
    for model in ("KNN", "PNN"):
        values = info["metrics"].get(model, {})
        table_data.append([model, f"{values.get('Accuracy', 0):.3f}", f"{values.get('Macro-F1', 0):.3f}"])
    table = Table(table_data, colWidths=[5*cm, 4*cm, 4*cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#235B73")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#CBD5DF")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [table, Spacer(1, 8), Paragraph("Results and interpretation", styles["Heading2"]),
              Paragraph(escape(discussion), styles["StudyBody"]),
              Paragraph("Data quality and analysis decisions", styles["Heading2"])]
    quality_line = (
        f"Readiness: {readiness.get('status', 'not reported')}; rows: {checks.get('rows', 'not reported')}; "
        f"missing labels: {checks.get('missing_label_rows', 'not reported')}; exact duplicate rows: "
        f"{checks.get('exact_duplicate_rows', 'not reported')}."
    )
    story.append(Paragraph(escape(quality_line), styles["StudyBody"]))
    story += [Paragraph(escape(str(note)), styles["StudyBody"]) for note in readiness.get("warnings", [])]
    if plan_steps:
        story.append(Paragraph(escape("Analysis plan: " + "; ".join(
            f"{item.get('step')}: {item.get('action')}" for item in plan_steps
        )), styles["StudyBody"]))
    story.append(Paragraph("Uncertainty and reproducibility", styles["Heading2"]))
    ci_text = json.dumps(intervals.get("intervals", {}), sort_keys=True) if intervals.get("available") else intervals.get("reason", "No independent-group confidence interval available.")
    story.append(Paragraph(escape(str(ci_text)), styles["StudyBody"]))
    story.append(Paragraph("Run provenance: " + escape(json.dumps(info["provenance"], sort_keys=True, default=str)), styles["StudyBody"]))
    story.append(Paragraph("Limitations", styles["Heading2"]))
    story += [Paragraph(escape(f"• {note}"), styles["StudyBody"]) for note in info["limitations"]]
    story.append(Paragraph("Methodological references", styles["Heading2"]))
    references = [
        "Scikit-learn. Common pitfalls and recommended practices: data leakage. https://scikit-learn.org/stable/common_pitfalls.html",
        "Scikit-learn. Cross-validation: group-wise evaluation. https://scikit-learn.org/stable/modules/cross_validation.html",
        "CEDE. Checklist for reporting and critically appraising studies using EMG (CEDE-Check). https://www.sciencedirect.com/science/article/pii/S105064112400018X",
    ]
    story += [Paragraph(escape(reference), styles["StudyBody"]) for reference in references]
    for fig in chosen_figures:
        if fig.get("png"):
            story += [Paragraph(fig.get("caption_en", fig.get("name", "Figure")), styles["Heading3"]),
                      Image(io.BytesIO(fig["png"]), width=15*cm, height=8.5*cm, kind="proportional")]
    pdf.build(story)
    return docx_buffer.getvalue(), pdf_buffer.getvalue()
