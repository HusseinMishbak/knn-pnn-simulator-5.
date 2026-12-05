"""Subject-independent evaluation utilities for sEMG experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from experiments import run_experiment


def _recording_groups(frame: pd.DataFrame, subject_col: str, recording_cols: list[str]) -> np.ndarray:
    columns = [subject_col, *recording_cols]
    return frame[columns].astype(str).fillna("<NA>").agg("¦".join, axis=1).to_numpy()


def _grouped_train_validation_split(
    frame: pd.DataFrame,
    label_col: str,
    groups: np.ndarray,
    validation_size: float,
    seed: int,
    attempts: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Make class-balanced folds while keeping every recording intact."""
    labels = frame[label_col].astype(str).to_numpy()
    classes = set(np.unique(labels))
    group_counts = (
        pd.DataFrame({"label": labels, "group": groups})
        .groupby("label")["group"]
        .nunique()
    )
    min_groups_per_class = int(group_counts.min())
    if min_groups_per_class < 2:
        raise ValueError(
            "يلزم تسجيلان مستقلان على الأقل لكل فئة في بيانات التدريب "
            "حتى يمكن إنشاء Validation دون تسرب."
        )

    target_folds = max(2, int(round(1.0 / validation_size)))
    n_splits = min(5, target_folds, min_groups_per_class)
    for offset in range(attempts):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed + offset,
        )
        for train_idx, val_idx in splitter.split(
            np.zeros((len(frame), 1)), labels, groups
        ):
            if set(labels[train_idx]) == classes and set(labels[val_idx]) == classes:
                train_groups = set(groups[train_idx])
                val_groups = set(groups[val_idx])
                if train_groups.isdisjoint(val_groups):
                    return frame.iloc[train_idx].copy(), frame.iloc[val_idx].copy(), n_splits

    raise ValueError(
        "تعذر إنشاء قسم تحقق متوازن يحافظ على استقلال التسجيلات. "
        "أضف تسجيلات مستقلة لكل فئة أو راجع توزيعها."
    )

def run_cross_subject_evaluation(
    feature_frame: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    subject_col: str,
    recording_cols: list[str],
    validation_size: float = 0.20,
    knn_k: int = 5,
    pnn_sigma: float = 0.7,
    pnn_prior: str = "متساوية",
    auto_tune: bool = True,
    seed: int = 17,
) -> dict:
    """Leave-one-subject-out evaluation with recording-grouped validation.

    Every participant is held out once. Hyperparameters are tuned only on a
    recording-disjoint validation subset of the remaining participants.
    The held-out participant is never used for scaling, tuning, or fitting.
    """
    if not feature_cols:
        raise ValueError("اختر خاصية رقمية واحدة على الأقل.")
    if not 0.05 <= validation_size <= 0.40:
        raise ValueError("نسبة التحقق يجب أن تكون بين 5% و40%.")
    if subject_col not in feature_frame.columns:
        raise ValueError(f"عمود الشخص غير موجود: {subject_col}")
    if not recording_cols:
        raise ValueError(
            "يلزم اختيار معرّف تسجيل مستقل واحد على الأقل لإنشاء Validation "
            "دون تسرب النوافذ المتداخلة."
        )
    missing = [
        c for c in [*feature_cols, label_col, subject_col, *recording_cols]
        if c not in feature_frame.columns
    ]
    if missing:
        raise ValueError("أعمدة غير موجودة: " + ", ".join(missing))

    required = list(dict.fromkeys([*feature_cols, label_col, subject_col, *recording_cols]))
    clean = feature_frame[required].copy()
    clean[feature_cols] = clean[feature_cols].replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(subset=required).reset_index(drop=True)
    clean[label_col] = clean[label_col].astype(str)
    clean[subject_col] = clean[subject_col].astype(str)
    clean[recording_cols] = clean[recording_cols].astype(str)

    subjects = sorted(clean[subject_col].unique().tolist())
    if len(subjects) < 2:
        raise ValueError("يحتاج التقييم بين الأشخاص إلى مشاركين اثنين على الأقل.")
    if clean[label_col].nunique() < 2:
        raise ValueError("يلزم وجود فئتين حقيقيتين على الأقل للتصنيف.")

    all_classes = set(clean[label_col].unique())
    for subject in subjects:
        subject_classes = set(clean.loc[clean[subject_col] == subject, label_col].unique())
        if subject_classes != all_classes:
            missing_classes = sorted(all_classes - subject_classes)
            extra_classes = sorted(subject_classes - all_classes)
            details = []
            if missing_classes:
                details.append("الفئات الناقصة: " + ", ".join(missing_classes))
            if extra_classes:
                details.append("فئات إضافية: " + ", ".join(extra_classes))
            raise ValueError(
                f"لا يمكن مقارنة الأشخاص بعدالة: المشارك {subject} لا يحتوي جميع الفئات. "
                + "؛ ".join(details)
            )

    fold_results = []
    metric_rows = []
    prediction_frames = []
    tuning_frames = []

    for fold_index, held_out in enumerate(subjects):
        pool = clean.loc[clean[subject_col] != held_out].reset_index(drop=True)
        test = clean.loc[clean[subject_col] == held_out].reset_index(drop=True)
        pool_classes = set(pool[label_col].unique())
        test_classes = set(test[label_col].unique())
        if pool_classes != test_classes or pool_classes != all_classes:
            raise ValueError(
                f"تعذر إنشاء الطية الخاصة بالمشارك {held_out}: "
                "كل الفئات يجب أن تكون موجودة في التدريب والاختبار."
            )

        group_ids = _recording_groups(pool, subject_col, recording_cols)
        train, validation, validation_folds = _grouped_train_validation_split(
            pool,
            label_col,
            group_ids,
            validation_size,
            seed + fold_index * 10000,
        )

        result = run_experiment(
            train,
            validation,
            test,
            feature_cols,
            label_col,
            knn_k=knn_k,
            pnn_sigma=pnn_sigma,
            pnn_prior=pnn_prior,
            auto_tune=auto_tune,
            seed=seed + fold_index,
        )

        held_subjects = sorted(pool[subject_col].unique().tolist())
        fold_results.append({
            "held_out_subject": held_out,
            "training_subjects": held_subjects,
            "train_windows": int(len(train)),
            "validation_windows": int(len(validation)),
            "validation_fraction": float(len(validation) / (len(train) + len(validation))),
            "validation_folds": int(validation_folds),
            "test_windows": int(len(test)),
            "classes": sorted(all_classes),
            "parameters": result["parameters"],
            "validation_metrics": result["validation_metrics"],
            "test_metrics": result["test_metrics"],
            "result": result,
        })

        for model_name, metrics in result["test_metrics"].items():
            for metric_name, value in metrics.items():
                metric_rows.append({
                    "held_out_subject": held_out,
                    "model": model_name,
                    "metric": metric_name,
                    "score": float(value),
                })

        predictions = result["predictions"].copy()
        predictions.insert(0, "held_out_subject", held_out)
        prediction_frames.append(predictions)

        tuning = result["tuning"].copy()
        tuning.insert(0, "held_out_subject", held_out)
        tuning_frames.append(tuning)

    subject_metrics = pd.DataFrame(metric_rows)
    aggregate = (
        subject_metrics.groupby(["model", "metric"])["score"]
        .agg(mean="mean", std="std", minimum="min", maximum="max")
        .reset_index()
    )
    aggregate["std"] = aggregate["std"].fillna(0.0)

    return {
        "protocol": "Leave-One-Subject-Out (LOSO)",
        "subject_col": subject_col,
        "recording_cols": list(recording_cols),
        "subjects": subjects,
        "classes": sorted(all_classes),
        "folds": fold_results,
        "subject_metrics": subject_metrics,
        "aggregate_metrics": aggregate,
        "predictions": pd.concat(prediction_frames, ignore_index=True),
        "tuning": pd.concat(tuning_frames, ignore_index=True),
        "seed": int(seed),
        "validation_size": float(validation_size),
        "note": (
            "تُحجز بيانات الشخص المختبَر بالكامل خارج التدريب والتحقق. "
            "يجري ضبط المعلمات على تسجيلات مستقلة من بقية الأشخاص فقط."
        ),
    }
