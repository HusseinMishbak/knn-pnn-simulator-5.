"""Conservative automatic gesture-label inference for MAT recordings."""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np


# Exact token/phrase aliases only. These names are deliberately conservative:
# demographic/session tokens such as male, female, day, and subject are not labels.
_GESTURE_ALIASES = {
    "Resting": (
        "rest", "resting", "baseline", "relax", "relaxed", "relaxation",
        "راحة", "استرخاء",
    ),
    "Fist": ("fist", "fist_clench", "hand_fist", "قبضة", "قبض"),
    "Open hand": ("open", "open_hand", "hand_open", "open_palm", "palm", "يد_مفتوحة"),
    "Cylindrical grasp": ("cyl", "cylinder", "cylindrical", "cylindrical_grasp"),
    "Spherical grasp": ("sph", "sphere", "spherical", "spherical_grasp"),
    "Lateral pinch": ("lat", "lateral", "lateral_pinch", "key_pinch"),
    "Tip pinch": ("tip", "tip_pinch"),
    "Tripod pinch": ("tripod", "tripod_pinch", "three_jaw_pinch"),
    "Palmar pinch": ("palmar", "palmar_pinch"),
    "Hook grasp": ("hook", "hook_grasp"),
    "Power grasp": ("power", "power_grasp"),
    "Precision grasp": ("precision", "precision_grasp"),
    "Flexion": ("flexion", "flex"),
    "Extension": ("extension", "extend"),
    "Pronation": ("pronation", "pronate"),
    "Supination": ("supination", "supinate"),
    "Point": ("point", "pointing", "index_point"),
    "Pinch": ("pinch",),
}

_LABEL_SCALAR_FIELDS = {
    "gesture", "gesture_name", "gesture_label", "class", "class_name",
    "class_label", "label", "label_name", "target", "target_name",
    "movement", "movement_name", "movement_label", "activity",
    "activity_name", "activity_label", "gesture_id", "class_id",
    "movement_id", "activity_id", "target_id",
}


def _tokens(value: str) -> list[str]:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(value))
    value = value.casefold().replace(".mat", " ")
    value = re.sub(r"[^a-z0-9\u0600-\u06ff]+", " ", value)
    return [token for token in value.split() if token]


def _phrase_present(tokens: list[str], phrase: str) -> bool:
    phrase_tokens = _tokens(phrase)
    if not phrase_tokens or len(phrase_tokens) > len(tokens):
        return False
    width = len(phrase_tokens)
    return any(tokens[index:index + width] == phrase_tokens for index in range(len(tokens) - width + 1))


def _named_labels(value: str) -> set[str]:
    tokens = _tokens(value)
    found = {
        label
        for label, aliases in _GESTURE_ALIASES.items()
        if any(_phrase_present(tokens, alias) for alias in aliases)
    }
    return found


def _gesture_code(value: str) -> str | None:
    tokens = _tokens(value)
    for token in tokens:
        match = re.fullmatch(r"(?:g|gesture|class|movement|activity)(\d+)", token)
        if match:
            return f"Gesture G{match.group(1)}"
    for index in range(len(tokens) - 1):
        if tokens[index] in {"g", "gesture", "class", "movement", "activity"} and tokens[index + 1].isdigit():
            return f"Gesture G{tokens[index + 1]}"
    return None


def _label_from_text(value: str) -> str | None:
    labels = _named_labels(value)
    if len(labels) == 1:
        return next(iter(labels))
    if len(labels) > 1:
        return None
    return _gesture_code(value)


def _scalar_metadata_label(variables: Mapping[str, Any] | None) -> str | None:
    if not variables:
        return None
    found: set[str] = set()
    for name, value in variables.items():
        leaf = str(name).split(".")[-1].strip("_").casefold()
        if leaf not in _LABEL_SCALAR_FIELDS:
            continue
        try:
            array = np.asarray(value)
            if array.size != 1:
                continue
            scalar = array.reshape(-1)[0]
            if isinstance(scalar, bytes):
                scalar = scalar.decode("utf-8", errors="ignore")
            if isinstance(scalar, (str, np.str_)):
                label = _label_from_text(str(scalar).strip())
                if label is None and str(scalar).strip():
                    label = str(scalar).strip()
            elif np.issubdtype(array.dtype, np.number):
                numeric = float(scalar)
                if np.isfinite(numeric):
                    code = int(numeric) if numeric.is_integer() else numeric
                    label = f"Gesture {code}"
                else:
                    label = None
            else:
                label = None
            if label:
                found.add(label)
        except (TypeError, ValueError, UnicodeError):
            continue
    return next(iter(found)) if len(found) == 1 else None


def infer_recording_gesture(
    filename: str,
    signal_variable: str | None = None,
    variables: Mapping[str, Any] | None = None,
) -> tuple[str | None, str]:
    """Infer a single class only from an explicit class marker or metadata.

    Precedence: explicit filename label/code, scalar class metadata inside MAT,
    then a known gesture token in the selected signal variable name. Returns
    (None, 'غير محدد') when the evidence is absent or ambiguous.
    """
    filename_label = _label_from_text(filename)
    if filename_label:
        return filename_label, "اسم الملف"

    metadata_label = _scalar_metadata_label(variables)
    if metadata_label:
        return metadata_label, "متغير فئة مفرد داخل MAT"

    signal_label = _label_from_text(signal_variable or "")
    if signal_label:
        return signal_label, "اسم متغير الإشارة"

    return None, "غير محدد"
