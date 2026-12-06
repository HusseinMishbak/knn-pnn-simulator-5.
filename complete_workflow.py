"""One-click, dataset-aware end-to-end sEMG experiment workflow."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from core import _contiguous_runs, extract_features, split_data
from data_sources import audit_raw_dataset, clean_raw_dataset
from experiment_design import recommend_experiment_design
from experiments import run_experiment
from signal_processing import preprocess_emg
from data_quality import build_analysis_plan, inspect_dataset, runtime_provenance


DEFAULT_FEATURES = ("MAV", "RMS", "WL", "STD", "MAD")
DEFAULT_WINDOW_MS = 200.0
DEFAULT_OVERLAP_PERCENT = 50
DEFAULT_SEED = 17


def _normalise_columns(frame: pd.DataFrame, columns: Sequence[str]) -> list[str]:
    return [str(column).replace("\ufeff", "").strip() for column in columns if column is not None]


def _usable_sampling_rate(value: Any) -> float | None:
    try:
        rate = float(value)
    except (TypeError, ValueError):
        return None
    return rate if np.isfinite(rate) and rate > 0 else None


def _choose_window(
    frame: pd.DataFrame,
    label_col: str,
    boundary_cols: Sequence[str],
    order_col: str | None,
    sampling_rate: float | None,
    target_window_ms: float = DEFAULT_WINDOW_MS,
    overlap_percent: int = DEFAULT_OVERLAP_PERCENT,
    fallback_window_samples: int = 200,
) -> tuple[int, int, int]:
    grouping = [label_col, *boundary_cols]
    runs = list(_contiguous_runs(frame, grouping, order_col))
    lengths = [end - start for start, end in runs if end > start]
    if not lengths:
        raise ValueError("لم أجد مقاطع متصلة صالحة لاستخراج الخصائص.")
    max_run = max(lengths)
    target_samples = (
        int(round(sampling_rate * target_window_ms / 1000.0))
        if sampling_rate else int(fallback_window_samples)
    )
    window = min(max(16, target_samples), max_run)
    if window < 16:
        raise ValueError(
            "أطول مقطع متصل أقصر من 16 عينة؛ لا يمكن استخراج خصائص زمنية موثوقة."
        )
    step = max(1, int(round(window * (1 - overlap_percent / 100.0))))
    return window, step, max_run


def run_complete_experiment(
    raw_frame: pd.DataFrame,
    label_column: str,
    channel_columns: Sequence[str],
    boundary_columns: Sequence[str] = (),
    group_candidates: Sequence[str] = (),
    dataset_info: dict | None = None,
    sampling_rate_hz: float | None = None,
    seed: int = DEFAULT_SEED,
    selected_features: Sequence[str] = DEFAULT_FEATURES,
    window_duration_ms: float = DEFAULT_WINDOW_MS,
    window_samples_if_unknown: int = 200,
    overlap_percent: int = DEFAULT_OVERLAP_PERCENT,
    apply_bandpass: bool = True,
    notch_hz: float | None = None,
    filter_order: int = 4,
    pnn_prior: str = "متساوية",
) -> dict:
    """Prepare, feature-engineer, split, tune, evaluate, and package run metadata.

    The routine only applies filters when a valid sampling rate is known and all
    selected signal channels are finite. A mains notch filter is deliberately
    omitted unless separately specified by the user. It never silently falls
    back to row-level splitting when group identifiers exist but are inadequate.
    """
    if raw_frame is None or raw_frame.empty:
        raise ValueError("لا توجد بيانات خام لتشغيل التجربة.")
    channels = _normalise_columns(raw_frame, channel_columns)
    boundaries = _normalise_columns(raw_frame, boundary_columns)
    groups = _normalise_columns(raw_frame, group_candidates)
    label_col = str(label_column).replace("\ufeff", "").strip()
    if not channels:
        raise ValueError("اختر قناة sEMG واحدة على الأقل.")

    raw_name_map = {
        str(column).replace("\ufeff", "").strip(): column
        for column in raw_frame.columns
    }
    missing = [
        c for c in [label_col, *channels, *boundaries, *groups]
        if c not in raw_name_map
    ]
    if missing:
        raise ValueError("أعمدة غير موجودة في البيانات: " + ", ".join(sorted(set(missing))))

    raw_label_col = raw_name_map[label_col]
    raw_channels = [raw_name_map[c] for c in channels]
    readiness = inspect_dataset(
        raw_frame, raw_label_col, raw_channels, groups, boundaries,
        overlap_percent, sampling_rate_hz,
    )
    if readiness["status"] == "blocked":
        raise ValueError("فشل فحص جاهزية البيانات: " + "؛ ".join(readiness["blockers"]))
    analysis_plan = build_analysis_plan(readiness, {"sampling_rate_hz": sampling_rate_hz, "window_duration_ms": window_duration_ms, "overlap_percent": overlap_percent})
    quality_before = audit_raw_dataset(raw_frame, raw_channels, raw_label_col)
    cleaned, cleaning_log = clean_raw_dataset(
        raw_frame,
        channel_cols=raw_channels,
        label_col=raw_label_col,
        drop_exact_duplicates=False,
        drop_invalid_signal_rows=False,
    )
    # Column names may be normalised by the cleaning helper.
    if label_col not in cleaned.columns or any(c not in cleaned.columns for c in channels):
        raise ValueError("تعذر مطابقة أسماء أعمدة الفئة والقنوات بعد توحيد أسماء الأعمدة.")
    boundaries = _normalise_columns(cleaned, boundaries)
    groups = _normalise_columns(cleaned, groups)

    cleaned[label_col] = cleaned[label_col].astype("string").str.strip()
    classes = sorted(cleaned[label_col].dropna().astype(str).unique().tolist())
    if len(classes) < 2:
        raise ValueError(
            "يلزم وجود فئتين حقيقيتين على الأقل لتدريب KNN وPNN. "
            "يمكن استخراج خصائص وصفية لفئة واحدة، لكن لا يمكن إنشاء نموذج تصنيف."
        )

    rate = _usable_sampling_rate(sampling_rate_hz)
    if not np.isfinite(float(window_duration_ms)) or float(window_duration_ms) <= 0:
        raise ValueError("مدة النافذة يجب أن تكون أكبر من صفر مللي ثانية.")
    if int(window_samples_if_unknown) < 16:
        raise ValueError("طول النافذة بالعينات يجب ألا يقل عن 16 عينة.")
    if int(overlap_percent) < 0 or int(overlap_percent) > 90:
        raise ValueError("نسبة تداخل النوافذ يجب أن تكون بين 0 و90%.")
    if int(filter_order) < 1 or int(filter_order) > 10:
        raise ValueError("رتبة المرشح يجب أن تكون بين 1 و10.")
    order_col = "sample_index" if "sample_index" in cleaned.columns else None
    window, step, max_run = _choose_window(
        cleaned, label_col, boundaries, order_col, rate,
        target_window_ms=float(window_duration_ms),
        overlap_percent=int(overlap_percent),
        fallback_window_samples=int(window_samples_if_unknown),
    )

    processed = cleaned.copy()
    bandpass = None
    chosen_notch = None
    filter_details = {
        "sampling_rate_hz": rate,
        "bandpass_hz": None,
        "notch_hz": None,
        "filter_order": int(filter_order),
        "boundary_columns": [label_col, *boundaries],
        "order_column": order_col,
        "segments_processed": 0,
        "segments_skipped_or_partially_skipped": 0,
        "phase": "not applied",
    }
    processing_notes: list[str] = []

    finite_channels = all(
        np.isfinite(pd.to_numeric(processed[c], errors="coerce").to_numpy(float)).all()
        for c in channels
    )
    if rate is None and (apply_bandpass or notch_hz is not None):
        processing_notes.append(
            "لم تطبق المرشحات لأن تردد أخذ العينات غير متوفر أو غير موثوق."
        )
    elif not finite_channels and (apply_bandpass or notch_hz is not None):
        processing_notes.append(
            "لم تطبق المرشحات لأن بعض قنوات الإشارة تحتوي قيماً مفقودة/غير رقمية؛ "
            "لم تُحذف هذه الصفوف تلقائياً."
        )
    elif rate is not None:
        nyquist = rate / 2.0
        if apply_bandpass:
            high_cut = min(450.0, nyquist * 0.90)
            if high_cut > 30.0:
                bandpass = (20.0, high_cut)
            else:
                processing_notes.append(
                    f"لم يطبق Band-pass لأن تردد Nyquist ({nyquist:g} Hz) "
                    "لا يتيح نطاقاً عملياً آمناً."
                )
        if notch_hz is not None:
            notch_value = float(notch_hz)
            if 0 < notch_value < nyquist:
                chosen_notch = notch_value
            else:
                raise ValueError(
                    f"تردد Notch ({notch_value:g} Hz) يجب أن يكون موجباً وأقل من Nyquist ({nyquist:g} Hz)."
                )
        if bandpass is not None or chosen_notch is not None:
            processed, filter_details = preprocess_emg(
                processed,
                channels,
                rate,
                bandpass=bandpass,
                notch_hz=chosen_notch,
                boundary_cols=[label_col, *boundaries],
                filter_order=int(filter_order),
                order_col=order_col,
            )
            if bandpass is not None:
                processing_notes.append(
                    f"طُبق Butterworth Band-pass بين 20 و{bandpass[1]:g} Hz "
                    "بمرشح صفري الطور، مع احترام حدود التسجيلات."
                )
            if chosen_notch is not None:
                processing_notes.append(
                    f"طُبق Notch عند {chosen_notch:g} Hz كما اختاره المستخدم."
                )
            if filter_details["segments_skipped_or_partially_skipped"]:
                processing_notes.append(
                    "بعض المقاطع القصيرة لم تُرشّح؛ احتُفظ بها دون تغيير."
                )
        elif not apply_bandpass and chosen_notch is None:
            processing_notes.append("لم تُفعّل أي مرشحات؛ احتُفظ بالإشارة كما هي.")
    if notch_hz is None:
        processing_notes.append(
            "لم يطبق Notch؛ لا يُفترض تردد تداخل كهربائي دون تأكيد المستخدم."
        )
    if not apply_bandpass and chosen_notch is None:
        processing_notes.append("لم تُفعّل المرشحات؛ احتُفظ بالإشارة كما هي.")

    feature_set = list(dict.fromkeys(str(x).upper() for x in selected_features))
    if not feature_set:
        raise ValueError("لا توجد خصائص زمنية محددة.")
    features = extract_features(
        processed,
        label_col,
        channels,
        boundaries,
        window,
        step,
        feature_set,
        threshold=0.01,
        order_col=order_col,
    )
    # Numeric identifiers (e.g. subject_id=1 or repetition=2) are metadata,
    # never model predictors. Keep only the engineered signal features.
    non_feature_columns = {
        label_col, "sample_index", "window_start", "window_end",
        *boundaries, *groups,
    }
    model_feature_columns = [
        column for column in features.select_dtypes(include=np.number).columns
        if column not in non_feature_columns
    ]
    if not model_feature_columns:
        raise ValueError("لم يتم إنشاء أي خصائص رقمية قابلة للتدريب.")
    feature_classes = sorted(features[label_col].astype(str).unique().tolist())
    usable_feature_rows = features[
        [label_col, *model_feature_columns]
    ].replace([np.inf, -np.inf], np.nan).dropna()
    feature_summary_rows = []
    for class_name, class_frame in usable_feature_rows.groupby(label_col, sort=True):
        for feature_name in model_feature_columns[:20]:
            values = pd.to_numeric(class_frame[feature_name], errors="coerce").dropna()
            if values.empty:
                continue
            feature_summary_rows.append({
                "class": str(class_name),
                "feature": feature_name,
                "count": int(values.size),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if values.size > 1 else None,
                "median": float(values.median()),
            })
    if len(feature_classes) < 2:
        raise ValueError(
            "بعد استخراج النوافذ لم تبقَ فئتان على الأقل. راجع التسميات وأطوال التسجيلات."
        )

    valid_groups = [
        column for column in dict.fromkeys([*groups, *boundaries])
        if column in features.columns and column != label_col
    ]
    design = recommend_experiment_design(
        features,
        label_col,
        group_candidates=valid_groups,
        preferred_groups=valid_groups,
        seed=seed,
        feature_columns=model_feature_columns,
    )
    if design["status"] == "blocked":
        raise ValueError(
            "تعذر إعداد تقسيم مستقل صالح تلقائياً. "
            + design["message"]
            + " لا يسمح المختبر بتجزئة النوافذ عشوائياً لتجاوز هذا القيد."
        )

    split_groups = list(design["split_groups"])
    train, validation, test = split_data(
        features,
        model_feature_columns,
        label_col,
        split_groups,
        float(design["test_size"]),
        float(design["validation_size"]),
        int(design["seed"]),
    )
    experiment = run_experiment(
        train,
        validation,
        test,
        model_feature_columns,
        label_col,
        knn_k=5,
        pnn_sigma=0.7,
        pnn_prior=pnn_prior,
        auto_tune=True,
        seed=int(design["seed"]),
        group_columns=split_groups,
    )

    strategy = (
        "تقسيم مستقل حسب المجموعة: " + ", ".join(split_groups)
        if split_groups
        else "تقسيم طبقي على مستوى النوافذ — استكشافي مع احتمال تسرب"
    )
    split_counts = {
        "train": int(len(train)),
        "validation": int(len(validation)),
        "test": int(len(test)),
    }
    split_class_counts = {
        name: part[label_col].astype(str).value_counts().sort_index().to_dict()
        for name, part in (
            ("train", train), ("validation", validation), ("test", test)
        )
    }
    dataset = dict(dataset_info or {})
    dataset.update({
        "raw_samples": int(len(cleaned)),
        "feature_rows": int(len(features)),
        "feature_rows_complete": int(len(usable_feature_rows)),
        "feature_summary_features": model_feature_columns[:20],
        "channels": channels,
        "classes": feature_classes,
        "is_synthetic": bool(dataset.get("is_synthetic", False)),
        "quality_report": quality_before,
        "readiness_report": readiness,
        "analysis_plan": analysis_plan,
        "provenance": runtime_provenance(dataset.get("sha256"), {"window_samples": int(window), "overlap_percent": int(overlap_percent), "features": feature_set, "groups": split_groups}),
        "cleaning_log": cleaning_log,
        "class_window_counts": features[label_col].astype(str).value_counts().sort_index().to_dict(),
        "group_columns": split_groups,
        "groups_per_class_minimum": int(design["min_groups_per_class"]),
    })

    preprocessing = {
        "sampling_rate_hz": rate,
        "bandpass_hz": list(bandpass) if bandpass else None,
        "notch_hz": chosen_notch,
        "filtering_enabled": bool(bandpass or chosen_notch is not None),
        "filter_order": int(filter_order) if (bandpass or chosen_notch is not None) else None,
        "filter_phase": filter_details.get("phase"),
        "filter_segments_processed": int(filter_details.get("segments_processed", 0)),
        "filter_segments_skipped": int(filter_details.get("segments_skipped_or_partially_skipped", 0)),
        "window_samples": int(window),
        "window_duration_ms": float(window / rate * 1000.0) if rate else None,
        "target_window_duration_ms": float(window_duration_ms) if rate else None,
        "window_unit": "milliseconds" if rate else "samples",
        "window_samples_if_unknown": int(window_samples_if_unknown) if rate is None else None,
        "overlap_percent": int(overlap_percent),
        "step_samples": int(step),
        "max_contiguous_run_samples": int(max_run),
        "selected_features": feature_set,
        "zc_ssc_threshold": 0.01,
        "processing_notes": processing_notes,
        "cleaning_log": cleaning_log,
    }
    return {
        "processed_raw": processed,
        "features": features,
        "feature_summary": feature_summary_rows,
        "model_feature_columns": model_feature_columns,
        "label_column": label_col,
        "channels": channels,
        "boundary_columns": boundaries,
        "split_groups": split_groups,
        "split_strategy": strategy,
        "split_counts": split_counts,
        "split_class_counts": split_class_counts,
        "train": train,
        "validation": validation,
        "test": test,
        "experiment_design": design,
        "quality_report": quality_before,
        "readiness_report": readiness,
        "analysis_plan": analysis_plan,
        "provenance": runtime_provenance(dataset.get("sha256"), {"window_samples": int(window), "overlap_percent": int(overlap_percent), "features": feature_set, "groups": split_groups}),
        "cleaning_log": cleaning_log,
        "dataset": dataset,
        "preprocessing": preprocessing,
        "experiment": experiment,
        "processing_notes": processing_notes,
    }

