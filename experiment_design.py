"""Dataset-aware recommendations for reproducible sEMG experiment splits."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


_PERSON_TOKENS = ("subject", "subj", "participant", "person")
_GROUP_TOKENS = (
    "subject", "subj", "participant", "person",
    "recording", "record", "trial", "repetition", "rerepetition",
    "session", "source_file", "archive_member",
)


def _group_columns_for_split(columns: Sequence[str]) -> list[str]:
    """Mirror split_data's subject-priority behavior."""
    person_columns = [
        column for column in columns
        if any(token in str(column).lower() for token in _PERSON_TOKENS)
    ]
    return [person_columns[0]] if person_columns else list(columns)


def _minimum_groups_per_class(
    frame: pd.DataFrame,
    label_column: str,
    group_columns: Sequence[str],
    feature_columns: Sequence[str] = (),
) -> int:
    required = list(dict.fromkeys([label_column, *feature_columns, *group_columns]))
    clean = frame[required].copy().replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return 0
    clean[label_column] = clean[label_column].astype(str)
    active_groups = _group_columns_for_split(group_columns)
    if not active_groups:
        return 0
    clean[active_groups] = clean[active_groups].astype(str)
    if len(active_groups) == 1:
        clean["_group_id"] = clean[active_groups[0]]
    else:
        clean["_group_id"] = clean[active_groups].agg("¦".join, axis=1)
    per_class = (
        clean[[label_column, "_group_id"]]
        .drop_duplicates()
        .groupby(label_column)["_group_id"]
        .nunique()
    )
    return int(per_class.min()) if not per_class.empty else 0


def recommend_experiment_design(
    frame: pd.DataFrame,
    label_column: str,
    group_candidates: Sequence[str] = (),
    preferred_groups: Sequence[str] = (),
    seed: int = 17,
    feature_columns: Sequence[str] = (),
) -> dict:
    """Recommend a feasible train/validation/test strategy without hiding leakage risks.

    A group-independent split is preferred whenever usable subject/recording
    identifiers exist. Every class must occur in at least three independent
    groups for the current three-way GroupShuffleSplit workflow. Row-stratified
    splitting is suggested only when no group identifiers exist at all.
    """
    base = {
        "status": "blocked",
        "strategy": "unavailable",
        "test_size": 0.20,
        "validation_size": 0.20,
        "seed": int(seed),
        "split_groups": [],
        "classes": 0,
        "min_class_windows": 0,
        "min_groups_per_class": 0,
        "message": "",
    }

    if frame is None or frame.empty or label_column not in frame.columns:
        base["message"] = "لا توجد مجموعة خصائص جاهزة أو أن عمود الفئة غير متاح."
        return base

    valid_columns = list(dict.fromkeys([label_column, *feature_columns]))
    valid_columns = [column for column in valid_columns if column in frame.columns]
    valid_rows = frame[valid_columns].copy().replace([np.inf, -np.inf], np.nan).dropna()
    labels = valid_rows[label_column].astype(str)
    class_counts = labels.value_counts()
    base["classes"] = int(class_counts.size)
    base["min_class_windows"] = int(class_counts.min()) if not class_counts.empty else 0
    if class_counts.size < 2:
        base["message"] = "يلزم وجود فئتين حقيقيتين على الأقل لتدريب KNN وPNN."
        return base

    available = [
        column for column in dict.fromkeys([*preferred_groups, *group_candidates])
        if column in frame.columns and column != label_column
        and any(token in str(column).lower() for token in _GROUP_TOKENS)
        and not any(token in str(column).lower() for token in ("gesture", "label", "class", "code"))
    ]

    candidates: list[list[str]] = []
    # Subject-independent evaluation is the strongest default when it is
    # feasible, even when the user previously selected recording identifiers.
    subject_candidates = [
        column for column in available
        if any(token in str(column).lower() for token in _PERSON_TOKENS)
    ]
    recording_candidates = [
        column for column in available if column not in subject_candidates
    ]
    for column in subject_candidates:
        candidates.append([column])

    if preferred_groups:
        preferred = [column for column in preferred_groups if column in available]
        if preferred and preferred not in candidates:
            candidates.append(preferred)

    for column in recording_candidates:
        option = [column]
        if option not in candidates:
            candidates.append(option)

    seen: set[tuple[str, ...]] = set()
    for candidate in candidates:
        active = _group_columns_for_split(candidate)
        signature = tuple(active)
        if not active or signature in seen:
            continue
        seen.add(signature)
        min_groups = _minimum_groups_per_class(frame, label_column, active, feature_columns)
        if min_groups >= 3:
            return {
                **base,
                "status": "ready",
                "strategy": "group",
                "split_groups": active,
                "min_groups_per_class": min_groups,
                "message": (
                    "تم العثور على معرّف مستقل يتيح إبقاء الأشخاص/التسجيلات كاملة "
                    "داخل قسم واحد، مع وجود ثلاث مجموعات مستقلة على الأقل لكل فئة."
                ),
            }

    if available:
        base["min_groups_per_class"] = max(
            (_minimum_groups_per_class(frame, label_column, group, feature_columns) for group in candidates),
            default=0,
        )
        base["message"] = (
            "توجد معرّفات أشخاص أو تسجيلات، لكنها لا توفر ثلاث مجموعات مستقلة على الأقل "
            "لكل فئة. لا يمكن اعتماد تقسيم مستقل موثوق تلقائيًا؛ أضف تسجيلات مستقلة "
            "لكل حركة بدل تقسيم نوافذ التسجيل نفسه."
        )
        return base

    if base["min_class_windows"] < 5:
        base["message"] = (
            "عدد النوافذ في إحدى الفئات أقل من الحد الأدنى المقترح لتقسيم تدريب/تحقق/اختبار. "
            "أضف بيانات قبل تشغيل التصنيف."
        )
        return base

    return {
        **base,
        "status": "ready_with_warning",
        "strategy": "stratified_rows",
        "message": (
            "لا تتوفر معرّفات أشخاص أو تسجيلات. سيُستخدم تقسيم طبقي على مستوى النوافذ "
            "كتجربة استكشافية فقط؛ لا يثبت التعميم على أشخاص أو تسجيلات جديدة وقد يسبب تسربًا."
        ),
    }
