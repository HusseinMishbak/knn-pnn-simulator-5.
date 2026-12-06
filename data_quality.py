"""Conservative intake checks and an auditable analysis plan for sEMG data."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
import pandas as pd


SUBJECT_ALIASES = ("subject_id", "subject", "participant_id", "participant", "person_id", "user_id")
RECORDING_ALIASES = ("recording_id", "recording", "trial_id", "trial", "session_id", "source_file", "filename")


def _column(frame: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    by_normalized = {str(c).strip().casefold(): str(c) for c in frame.columns}
    return next((by_normalized[name] for name in candidates if name in by_normalized), None)


def inspect_dataset(
    frame: pd.DataFrame,
    label_column: str,
    signal_columns: Sequence[str],
    group_columns: Sequence[str] = (),
    boundary_columns: Sequence[str] = (),
    overlap_percent: int | None = None,
    sampling_rate_hz: float | None = None,
) -> dict[str, Any]:
    """Return reproducible diagnostics; never changes the uploaded data."""
    if frame is None or frame.empty:
        return {"status": "blocked", "blockers": ["No rows were found."], "warnings": [], "checks": {}}

    label = label_column if label_column in frame else None
    signals = [c for c in signal_columns if c in frame]
    groups = [c for c in group_columns if c in frame]
    subject = _column(frame, SUBJECT_ALIASES)
    recording = _column(frame, RECORDING_ALIASES)
    try:
        confirmed_rate = float(sampling_rate_hz)
        if not np.isfinite(confirmed_rate) or confirmed_rate <= 0:
            confirmed_rate = None
    except (TypeError, ValueError):
        confirmed_rate = None
    suggestions = {
        "label_column": {"value": label, "confidence": 1.0 if label else 0.0, "source": "user selection" if label else "unresolved"},
        "subject_column": {"value": subject, "confidence": .90 if subject else 0.0, "source": "recognized column name" if subject else "not found"},
        "recording_column": {"value": recording, "confidence": .85 if recording else 0.0, "source": "recognized column name" if recording else "not found"},
        "sampling_rate_hz": {
            "value": confirmed_rate,
            "confidence": .99 if confirmed_rate else 0.0,
            "source": "user-confirmed setting" if confirmed_rate else "not inferred from row count or file name",
        },
    }
    missing_labels = int(frame[label].isna().sum()) if label else len(frame)
    class_counts = frame[label].dropna().astype(str).value_counts().sort_index().to_dict() if label else {}
    numeric = frame[signals].apply(pd.to_numeric, errors="coerce") if signals else pd.DataFrame(index=frame.index)
    missing_signal = {str(c): int(numeric[c].isna().sum()) for c in numeric}
    nonfinite_signal = {
        str(c): int((~np.isfinite(numeric[c].to_numpy(dtype=float, na_value=np.nan))).sum())
        for c in numeric if numeric[c].notna().any()
    }
    group_class_coverage = {}
    if groups and label:
        g = groups[0]
        valid = frame[[g, label]].dropna().copy()
        table = valid.assign(_label=valid[label].astype(str)).groupby("_label")[g].nunique()
        group_class_coverage = {str(k): int(v) for k, v in table.items()}
    blockers: list[str] = []
    warnings: list[str] = []
    if label is None:
        blockers.append("The selected target label column is missing.")
    if not signals:
        blockers.append("No selected signal channels are present.")
    if missing_labels:
        blockers.append(f"{missing_labels} rows have missing labels. Exclude them explicitly with a recorded reason before training.")
    if len(class_counts) < 2:
        blockers.append("يلزم وجود فئتين حقيقيتين على الأقل للتصنيف (at least two non-empty target classes).")
    if any(missing_signal.values()):
        blockers.append("One or more signal channels contain missing or non-numeric values; automatic repair is disabled to preserve raw measurements.")
    if any(nonfinite_signal.values()):
        warnings.append("Non-finite signal values were detected and must be excluded or handled with an explicit, recorded policy.")
    if len(frame.columns) != len(set(map(str, frame.columns))):
        blockers.append("Duplicate column names make the data schema ambiguous.")
    if groups:
        null_groups = sum(int(frame[c].isna().sum()) for c in groups)
        if null_groups:
            warnings.append(f"{null_groups} rows lack one or more selected group identifiers.")
    elif overlap_percent and overlap_percent > 0:
        warnings.append("Overlapping windows without subject/recording group IDs cannot support an independent generalization estimate.")
    if group_class_coverage and min(group_class_coverage.values(), default=0) < 2:
        warnings.append("At least one class occurs in fewer than two independent groups; group-held-out validation may be impossible.")

    checks = {
        "rows": int(len(frame)), "columns": int(len(frame.columns)),
        "label_column": label, "signal_columns": signals, "group_columns": groups,
        "boundary_columns": [c for c in boundary_columns if c in frame],
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "missing_label_rows": missing_labels, "missing_signal_values": missing_signal,
        "nonfinite_signal_values": nonfinite_signal,
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "subject_column_candidate": subject, "recording_column_candidate": recording,
        "group_class_coverage": group_class_coverage,
        "overlap_percent": overlap_percent,
    }
    return {
        "status": "blocked" if blockers else "ready_with_warnings" if warnings else "ready",
        "blockers": blockers, "warnings": warnings, "checks": checks,
        "suggestions": suggestions,
        "policy": "Read-only intake inspection; source data are never modified.",
    }


def build_analysis_plan(readiness: dict[str, Any], requested: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a machine-readable plan that distinguishes facts from suggestions."""
    checks = readiness.get("checks", {})
    groups = checks.get("group_columns", [])
    overlap = checks.get("overlap_percent") or 0
    return {
        "status": readiness.get("status", "blocked"),
        "confidence": "high" if readiness.get("status") == "ready" else "review_required",
        "steps": [
            {"step": "preserve_source", "action": "keep_uploaded_bytes_immutable", "automatic": True},
            {"step": "schema", "action": "use_confirmed_label_and_signal_columns", "automatic": True},
            {"step": "sampling_rate", "action": "use_documented_rate_only", "value": (requested or {}).get("sampling_rate_hz"), "automatic": bool((requested or {}).get("sampling_rate_hz"))},
            {"step": "preprocessing", "action": "process_within_recording_boundaries", "automatic": True},
            {"step": "evaluation", "action": "group_holdout" if groups else "exploratory_only", "groups": groups, "overlap_percent": overlap, "automatic": bool(groups)},
            {"step": "report", "action": "include_provenance_limitations_and_per_class_metrics", "automatic": True},
        ],
        "unresolved": list(readiness.get("blockers", [])) + list(readiness.get("warnings", [])),
        "requested": requested or {},
    }


def runtime_provenance(dataset_hash: str | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compact reproducibility manifest; safe to embed in each report."""
    encoded = json.dumps(config or {}, sort_keys=True, default=str, separators=(",", ":")).encode()
    packages = {}
    for package in ("numpy", "pandas", "scikit-learn", "scipy", "streamlit"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not installed"
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": packages,
        "dataset_sha256": dataset_hash or "not supplied",
        "configuration_sha256": hashlib.sha256(encoded).hexdigest(),
        "application_revision": __import__("os").environ.get("GIT_COMMIT") or __import__("os").environ.get("GITHUB_SHA", "not exposed by runtime"),
    }


def diagnose_failure(error: BaseException, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Provide bounded, non-mutating recovery advice for known failure classes."""
    message = str(error)
    kind = type(error).__name__
    low = message.casefold()
    if "sampling" in low or "nyquist" in low:
        next_step = "Confirm the sampling frequency and units from the acquisition metadata; do not infer it from array length."
    elif "empty" in low or "at least two" in low or "class" in low:
        next_step = "Review the label mapping and class coverage, then correct the schema or upload additional independent recordings."
    elif "group" in low or "split" in low or "validation" in low:
        next_step = "Review participant/recording identifiers and class coverage per group; keep all windows from each group together."
    elif "mat" in low or "zip" in low or "csv" in low:
        next_step = "Confirm file format and schema; preserve the original file and retry with an explicit variable/column mapping."
    else:
        next_step = "Download the incident record and reproduce the failure on a copy; no application code or source data were changed."
    return {"error_type": kind, "message": message[:2000], "next_step": next_step, "context": context or {}, "code_modified": False, "source_data_modified": False}
