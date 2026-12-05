"""Reproducible, boundary-aware EMG signal preprocessing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt


def _contiguous_slices(frame: pd.DataFrame, boundary_cols: list[str] | tuple[str, ...], order_col: str | None = None):
    if not boundary_cols:
        yield slice(0, len(frame))
        return
    keys = frame[list(boundary_cols)].astype(str).fillna("<NA>").to_numpy()
    breaks = np.any(keys[1:] != keys[:-1], axis=1)
    if order_col is not None:
        order_values = pd.to_numeric(frame[order_col], errors="coerce").to_numpy(float)
        breaks |= np.diff(order_values) != 1
    starts = np.r_[0, np.flatnonzero(breaks) + 1]
    ends = np.r_[starts[1:], len(frame)]
    for start, end in zip(starts, ends):
        yield slice(int(start), int(end))


def preprocess_emg(
    frame: pd.DataFrame,
    channel_cols: list[str],
    sampling_rate: float,
    bandpass: tuple[float, float] | None = None,
    notch_hz: float | None = None,
    boundary_cols: list[str] | tuple[str, ...] = (),
    filter_order: int = 4,
    order_col: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Apply optional zero-phase Butterworth band-pass and notch filtering.

    Filtering is performed independently on contiguous recording/event segments.
    Segments too short for zero-phase filtering are retained unchanged and reported.
    """
    if not channel_cols:
        raise ValueError("اختر قناة رقمية واحدة على الأقل.")
    if sampling_rate <= 0 or not np.isfinite(sampling_rate):
        raise ValueError("تردد أخذ العينات يجب أن يكون رقمًا موجبًا.")
    if filter_order < 1 or filter_order > 10:
        raise ValueError("رتبة المرشح يجب أن تكون بين 1 و10.")
    missing = [c for c in [*channel_cols, *boundary_cols, *([order_col] if order_col else [])] if c not in frame.columns]
    if missing:
        raise ValueError("أعمدة غير موجودة: " + ", ".join(missing))
    nyquist = sampling_rate / 2.0
    sos = None
    if bandpass is not None:
        low, high = map(float, bandpass)
        if not (0 < low < high < nyquist):
            raise ValueError(f"يجب أن تحقق حدود Band-pass الشرط 0 < low < high < Nyquist ({nyquist:g} Hz).")
        sos = butter(filter_order, [low, high], btype="bandpass", fs=sampling_rate, output="sos")
    notch = None
    if notch_hz is not None:
        if not (0 < float(notch_hz) < nyquist):
            raise ValueError("تردد Notch يجب أن يكون أقل من تردد Nyquist.")
        notch = iirnotch(float(notch_hz), Q=30, fs=sampling_rate)

    result = frame.copy().reset_index(drop=True)
    skipped = 0
    processed = 0
    for span in _contiguous_slices(result, boundary_cols, order_col):
        length = span.stop - span.start
        if length < 2:
            skipped += 1
            continue
        for col in channel_cols:
            col_index = result.columns.get_loc(col)
            values = pd.to_numeric(result.iloc[span, col_index], errors="coerce").to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError(f"توجد قيم غير رقمية أو غير منتهية في القناة {col}.")
            filtered = values.copy()
            try:
                if sos is not None:
                    filtered = sosfiltfilt(sos, filtered)
                if notch is not None:
                    b, a = notch
                    filtered = filtfilt(b, a, filtered)
                result.iloc[span, col_index] = filtered
            except ValueError:
                skipped += 1
                continue
        processed += 1

    details = {
        "sampling_rate_hz": float(sampling_rate),
        "bandpass_hz": list(map(float, bandpass)) if bandpass is not None else None,
        "notch_hz": float(notch_hz) if notch_hz is not None else None,
        "filter_order": int(filter_order),
        "boundary_columns": list(boundary_cols),
        "order_column": order_col,
        "segments_processed": int(processed),
        "segments_skipped_or_partially_skipped": int(skipped),
        "phase": "zero-phase forward-backward",
    }
    return result, details
