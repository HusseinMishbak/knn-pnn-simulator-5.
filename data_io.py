"""MATLAB and CSV ingestion helpers for reproducible sEMG experiments."""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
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




_GESTURE_CODE_LABELS = {
    "cyl": "Cylindrical",
    "hook": "Hook",
    "tip": "Tip",
    "palm": "Palm",
    "spher": "Spherical",
    "lat": "Lateral",
}


def detect_paired_gesture_channel_matrices(
    variables: dict[str, np.ndarray],
) -> dict[str, Any] | None:
    """Detect MAT files storing one repetitions-by-samples matrix per gesture/channel.

    Expected variables are named <gesture>_ch1 and <gesture>_ch2. The first
    matrix axis represents repetitions and the second axis represents ordered
    samples within each repetition. The helper is deliberately strict so a
    general MAT file is not misinterpreted as this recording layout.
    """
    parsed: dict[str, dict[int, str]] = {}
    pattern = re.compile(r"^(?P<gesture>[A-Za-z][A-Za-z0-9]*)_ch(?P<channel>[12])$", re.IGNORECASE)
    for name in variables:
        match = pattern.fullmatch(str(name).split(".")[-1])
        if match:
            gesture = match.group("gesture").lower()
            channel = int(match.group("channel"))
            parsed.setdefault(gesture, {})[channel] = name

    if len(parsed) < 2:
        return None

    incomplete = [
        gesture for gesture, channels in parsed.items()
        if set(channels) != {1, 2}
    ]
    if incomplete:
        raise ValueError(
            "بنية MAT تشبه مصفوفات الحركات متعددة القنوات، لكنها تفتقد أزواج القنوات "
            "ch1/ch2 للحركات: " + ", ".join(sorted(incomplete))
        )

    shapes = set()
    for gesture, channels in parsed.items():
        for channel, name in channels.items():
            array = np.asarray(variables[name])
            if array.ndim != 2 or not np.issubdtype(array.dtype, np.number):
                raise ValueError(
                    f"المتغير {name} يجب أن يكون مصفوفة رقمية ثنائية الأبعاد."
                )
            if array.shape[0] < 2 or array.shape[1] < 16 or array.shape[1] <= array.shape[0]:
                raise ValueError(
                    f"شكل المتغير {name} غير متوافق مع (التكرارات × العينات): {array.shape}."
                )
            if not np.isfinite(array).all():
                raise ValueError(f"المتغير {name} يحتوي قيماً مفقودة أو غير منتهية.")
            shapes.add(tuple(array.shape))

    if len(shapes) != 1:
        raise ValueError(
            "أبعاد مصفوفات الحركات والقنوات غير متطابقة داخل ملف MAT: "
            + ", ".join(f"{name}={np.asarray(variables[name]).shape}" for pairs in parsed.values() for name in pairs.values())
        )

    shape = next(iter(shapes))
    ordered_gestures = sorted(parsed)
    return {
        "gesture_codes": ordered_gestures,
        "gesture_labels": {
            gesture: _GESTURE_CODE_LABELS.get(gesture, gesture.title())
            for gesture in ordered_gestures
        },
        "shape": shape,
        "repetitions_per_gesture": int(shape[0]),
        "samples_per_repetition": int(shape[1]),
        "variables": parsed,
    }


def build_paired_gesture_mat_frame(
    variables: dict[str, np.ndarray],
    subject_id: str,
    source_file: str,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Convert paired gesture/channel MAT matrices into one labelled raw-sEMG table.

    Every matrix row becomes a separate recording. The row index is the
    repetition number and the column index is the sample index. Class labels
    come from each variable's gesture prefix, never from the file's sex/name.
    """
    info = detect_paired_gesture_channel_matrices(variables)
    if info is None:
        raise ValueError(
            "لم يتم التعرف على بنية مصفوفات الحركة المزدوجة <gesture>_ch1/ch2."
        )

    repetitions, samples = info["shape"]
    sample_index = np.tile(np.arange(samples, dtype=np.int64), repetitions)
    repetition_index = np.repeat(np.arange(1, repetitions + 1, dtype=np.int16), samples)
    frames = []

    for gesture in info["gesture_codes"]:
        channels = info["variables"][gesture]
        ch1 = np.asarray(variables[channels[1]], dtype=np.float64).reshape(-1)
        ch2 = np.asarray(variables[channels[2]], dtype=np.float64).reshape(-1)
        recording_ids = [
            f"{subject_id}_{gesture}_R{rep:02d}"
            for rep in range(1, repetitions + 1)
        ]
        frames.append(pd.DataFrame({
            "subject_id": str(subject_id),
            "recording_id": np.repeat(recording_ids, samples),
            "source_file": str(source_file),
            "gesture_code": gesture,
            "gesture_label": info["gesture_labels"][gesture],
            "repetition": repetition_index,
            "sample_index": sample_index,
            "ch_01": ch1,
            "ch_02": ch2,
        }))

    frame = pd.concat(frames, ignore_index=True)
    metadata = {
        "layout": "gesture_prefix_paired_channels",
        "subject_id": str(subject_id),
        "subject_id_source": "MAT filename stem; verify one file per participant",
        "source_file": str(source_file),
        "gesture_codes": list(info["gesture_codes"]),
        "gesture_labels": dict(info["gesture_labels"]),
        "repetitions_per_gesture": repetitions,
        "samples_per_repetition": samples,
        "channels": ["ch_01", "ch_02"],
        "raw_sample_rows": int(len(frame)),
        "recordings": int(len(info["gesture_codes"]) * repetitions),
        "sampling_rate_hz": None,
        "sampling_rate_source": "not stored in detected MAT variables",
    }
    return frame, ["ch_01", "ch_02"], metadata


def sha256_bytes(file_bytes: bytes) -> str:
    """Stable content fingerprint for experiment provenance (not an identity claim)."""
    return hashlib.sha256(file_bytes).hexdigest()
