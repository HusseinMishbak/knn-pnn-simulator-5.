"""MATLAB and CSV ingestion helpers for reproducible sEMG experiments."""
from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np
import pandas as pd


def _store_numeric(out: dict[str, np.ndarray], name: str, value: Any) -> None:
    try:
        arr = np.asarray(value)
    except Exception:
        return
    if arr.dtype.kind in "biufcUS" and arr.size:
        out[name] = np.squeeze(arr)


def _flatten_scipy(value: Any, prefix: str, out: dict[str, np.ndarray], depth: int = 0) -> None:
    """Flatten dictionaries, MATLAB structs and object containers into named arrays."""
    if depth > 12:
        return
    if isinstance(value, dict):
        for key, child in value.items():
            if not str(key).startswith("__"):
                _flatten_scipy(child, f"{prefix}.{key}" if prefix else str(key), out, depth + 1)
        return
    fields = getattr(value, "_fieldnames", None)
    if fields:
        for field in fields:
            _flatten_scipy(getattr(value, field), f"{prefix}.{field}" if prefix else field, out, depth + 1)
        return
    arr = np.asarray(value)
    if arr.dtype.names:
        for field in arr.dtype.names:
            _flatten_scipy(arr[field], f"{prefix}.{field}" if prefix else field, out, depth + 1)
        return
    if arr.dtype.kind == "O":
        for index, child in enumerate(arr.flat):
            child_prefix = prefix if arr.size == 1 else f"{prefix}[{index}]"
            _flatten_scipy(child, child_prefix, out, depth + 1)
        return
    _store_numeric(out, prefix, arr)


def load_mat_variables(file_bytes: bytes) -> dict[str, np.ndarray]:
    """Read ordinary MATLAB MAT files and common v7.3/HDF5 datasets."""
    if not file_bytes:
        raise ValueError("ملف MAT فارغ.")
    try:
        from scipy.io import loadmat
        loaded = loadmat(io.BytesIO(file_bytes), squeeze_me=True, struct_as_record=False)
        variables: dict[str, np.ndarray] = {}
        _flatten_scipy(loaded, "", variables)
        if variables:
            return variables
    except NotImplementedError:
        pass
    except ValueError as exc:
        # scipy reports v7.3/HDF5 files with a NotImplementedError in some versions
        if "7.3" not in str(exc) and "HDF" not in str(exc).upper():
            raise

    try:
        import h5py
        variables = {}
        with h5py.File(io.BytesIO(file_bytes), "r") as handle:
            def visit(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    try:
                        value = obj[()]
                        _store_numeric(variables, name, value)
                    except (TypeError, ValueError, OSError):
                        return
            handle.visititems(visit)
        if not variables:
            raise ValueError("لم أعثر على مصفوفات رقمية داخل ملف MAT.")
        return variables
    except ImportError as exc:
        raise RuntimeError("قراءة ملفات MATLAB v7.3 تتطلب تثبيت h5py.") from exc


def orient_signal_matrix(value: Any) -> np.ndarray:
    """Return a samples-by-channels matrix; infer the smaller axis as channels."""
    arr = np.asarray(value)
    arr = np.squeeze(arr)
    if arr.ndim != 2 or arr.dtype.kind not in "biufc":
        raise ValueError("اختر متغيرًا رقميًا ثنائي الأبعاد يمثل الإشارة.")
    if min(arr.shape) < 1:
        raise ValueError("مصفوفة الإشارة فارغة.")
    if arr.shape[0] <= 64 < arr.shape[1]:
        arr = arr.T
    elif arr.shape[1] <= 64 < arr.shape[0]:
        pass
    elif arr.shape[0] < arr.shape[1]:
        arr = arr.T
    if arr.shape[1] > 256:
        raise ValueError("عدد القنوات المستنتج كبير جدًا؛ تحقق من اختيار متغير الإشارة واتجاه المصفوفة.")
    if arr.shape[0] < 2:
        raise ValueError("عدد عينات الإشارة غير كافٍ.")
    return np.asarray(arr, dtype=np.float64)


def aligned_vector_variables(variables: dict[str, np.ndarray], n_samples: int) -> list[str]:
    """List 1-D-like variables whose element count matches the signal sample count."""
    matches = []
    for name, value in variables.items():
        arr = np.asarray(value)
        if arr.ndim <= 2 and arr.size == n_samples:
            matches.append(name)
    return sorted(matches, key=lambda x: (x.lower() not in {"stimulus", "restimulus", "repetition"}, x.lower()))


def build_emg_frame(
    variables: dict[str, np.ndarray],
    signal_name: str,
    label_name: str,
    group_names: list[str] | tuple[str, ...] = (),
    selected_channels: list[int] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build a tidy sample-level frame from a signal matrix and aligned label vectors."""
    if signal_name not in variables:
        raise ValueError(f"متغير الإشارة غير موجود: {signal_name}")
    signal = orient_signal_matrix(variables[signal_name])
    n_samples, n_channels = signal.shape
    vectors = aligned_vector_variables(variables, n_samples)
    if label_name not in vectors:
        raise ValueError("متغير الفئة يجب أن يكون متجهًا بمحاذاة عدد عينات الإشارة.")
    required = [label_name, *group_names]
    missing = [name for name in required if name not in vectors]
    if missing:
        raise ValueError("متغيرات غير متطابقة مع الإشارة: " + ", ".join(missing))
    if selected_channels is None:
        selected_channels = list(range(n_channels))
    if not selected_channels or any(ch < 0 or ch >= n_channels for ch in selected_channels):
        raise ValueError("اختيار القنوات غير صالح.")
    channel_names = [f"ch_{ch + 1:02d}" for ch in selected_channels]
    frame = pd.DataFrame(signal[:, selected_channels], columns=channel_names)
    frame.insert(0, label_name, np.asarray(variables[label_name]).reshape(-1))
    for name in group_names:
        frame[name] = np.asarray(variables[name]).reshape(-1)
    frame.insert(0, "sample_index", np.arange(n_samples, dtype=np.int64))
    frame[label_name] = frame[label_name].astype(str).str.strip()
    return frame, channel_names



def build_emg_frame_with_file_label(
    variables: dict[str, np.ndarray],
    signal_name: str,
    class_label: str,
    group_names: list[str] | tuple[str, ...] = (),
    selected_channels: list[int] | None = None,
    label_column: str = "gesture_label",
) -> tuple[pd.DataFrame, list[str]]:
    """Build a sample-level frame when one uploaded MAT file is one known class.

    This is an explicit, user-supplied file-level label; it must not be inferred
    from the filename. Use only when the whole file contains a single gesture.
    """
    if not str(class_label).strip():
        raise ValueError("يجب إدخال تسمية الحركة لهذا الملف.")
    if signal_name not in variables:
        raise ValueError(f"متغير الإشارة غير موجود: {signal_name}")

    signal = orient_signal_matrix(variables[signal_name])
    n_samples, n_channels = signal.shape
    vectors = aligned_vector_variables(variables, n_samples)
    missing = [name for name in group_names if name not in vectors]
    if missing:
        raise ValueError("متغيرات حدود المقاطع غير متطابقة مع الإشارة: " + ", ".join(missing))

    if selected_channels is None:
        selected_channels = list(range(n_channels))
    if not selected_channels or any(ch < 0 or ch >= n_channels for ch in selected_channels):
        raise ValueError("اختيار القنوات غير صالح.")

    channel_names = [f"ch_{ch + 1:02d}" for ch in selected_channels]
    frame = pd.DataFrame(signal[:, selected_channels], columns=channel_names)
    frame.insert(0, label_column, str(class_label).strip())
    for name in group_names:
        frame[name] = np.asarray(variables[name]).reshape(-1)
    frame.insert(0, "sample_index", np.arange(n_samples, dtype=np.int64))
    frame[label_column] = frame[label_column].astype(str)
    return frame, channel_names


def sha256_bytes(file_bytes: bytes) -> str:
    """Stable content fingerprint for experiment provenance (not an identity claim)."""
    return hashlib.sha256(file_bytes).hexdigest()
