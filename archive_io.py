"""Safe ZIP ingestion and auditable cleaning for raw sEMG CSV datasets.

Archive members are read in memory. No member is extracted to the filesystem.
The loader is intentionally conservative: it validates archive limits and CSV
schemas, infers identifiers only from explicit filename patterns, and never
silently interpolates or invents signal values.
"""
from __future__ import annotations

import io
import re
import stat
import zipfile
from pathlib import PurePosixPath
from typing import Any

import numpy as np
import pandas as pd


MAX_ARCHIVE_MEMBERS = 250
MAX_MEMBER_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 250 * 1024 * 1024
MAX_COMPRESSION_RATIO = 150.0

_METADATA_ALIASES = {
    "subject_id": ("subject_id", "subject", "subj", "participant_id", "participant", "person_id"),
    "gesture_label": ("gesture_label", "gesture", "class", "label", "action", "movement", "target"),
    "recording_id": ("recording_id", "recording", "record_id", "trial_id", "trial", "session_id", "session"),
    "sample_index": ("sample_index", "sample_id", "sample", "index"),
}


def parse_recording_filename(filename: str) -> dict[str, str] | None:
    """Infer subject, gesture and recording from common P1_G2_Fist_R01 names."""
    stem = PurePosixPath(filename.replace("\\", "/")).stem
    match = re.match(
        r"(?i)^(?P<subject>P\d+)[_-](?:(?P<gesture_code>G\d+)[_-])?"
        r"(?P<gesture>.+?)[_-](?P<recording>R\d+)$",
        stem,
    )
    if not match:
        return None

    gesture = re.sub(r"[_-]+", " ", match.group("gesture")).strip()
    if not gesture:
        return None
    parsed = {
        "subject_id": match.group("subject").upper(),
        "gesture_label": gesture,
        "recording_id": match.group("recording").upper(),
    }
    if match.group("gesture_code"):
        parsed["gesture_code"] = match.group("gesture_code").upper()
    return parsed


def _safe_member_name(name: str) -> bool:
    """Reject absolute paths, traversal, backslash paths and control characters."""
    if not name or "\x00" in name:
        return False
    if "\\" in name:
        return False
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"..", "."} for part in path.parts):
        return False
    if path.parts and ":" in path.parts[0]:
        return False
    if any(ord(char) < 32 for char in name):
        return False
    return True


def inspect_csv_zip(zip_bytes: bytes) -> dict[str, Any]:
    """Validate a ZIP archive and return safe CSV member metadata.

    The archive is never extracted to disk. Unsupported members are listed in
    metadata as skipped; unsafe members or resource-limit violations reject
    the archive so the user can correct it.
    """
    if not zip_bytes:
        raise ValueError("ملف ZIP فارغ.")
    try:
        archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("تعذر فتح الأرشيف؛ تحقق من سلامة ملف ZIP.") from exc

    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_ARCHIVE_MEMBERS:
            raise ValueError(
                f"يحتوي الأرشيف على {len(infos)} عنصرًا؛ الحد الأقصى "
                f"{MAX_ARCHIVE_MEMBERS} عنصر."
            )

        total_uncompressed = 0
        csv_members: list[dict[str, Any]] = []
        ignored: list[str] = []
        seen_names: set[str] = set()

        for info in infos:
            if not _safe_member_name(info.filename):
                raise ValueError(f"مسار ملف غير آمن داخل الأرشيف: {info.filename}")
            if info.filename in seen_names:
                raise ValueError(
                    f"اسم ملف مكرر داخل الأرشيف وغير واضح أي نسخة يجب استخدامها: {info.filename}"
                )
            seen_names.add(info.filename)
            if info.is_dir():
                continue

            # Ignore macOS metadata and common OS-generated files.
            base = PurePosixPath(info.filename).name
            if "__MACOSX" in PurePosixPath(info.filename).parts or base in {".DS_Store", "Thumbs.db"}:
                ignored.append(info.filename)
                continue

            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise ValueError(f"الأرشيف يحتوي رابطًا رمزيًا غير مسموح: {info.filename}")
            if info.flag_bits & 0x1:
                raise ValueError(f"الملف المشفر بكلمة مرور غير مدعوم: {info.filename}")

            total_uncompressed += int(info.file_size)
            if info.file_size > MAX_MEMBER_UNCOMPRESSED_BYTES:
                raise ValueError(
                    f"الملف {info.filename} أكبر من الحد المسموح "
                    f"({MAX_MEMBER_UNCOMPRESSED_BYTES // (1024 * 1024)} MB)."
                )
            if total_uncompressed > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                raise ValueError(
                    "الحجم الكلي بعد فك الضغط يتجاوز الحد المسموح "
                    f"({MAX_ARCHIVE_UNCOMPRESSED_BYTES // (1024 * 1024)} MB)."
                )
            if info.file_size and info.compress_size == 0:
                raise ValueError(f"نسبة ضغط غير صالحة في الملف {info.filename}.")
            if info.compress_size:
                ratio = info.file_size / info.compress_size
                if ratio > MAX_COMPRESSION_RATIO:
                    raise ValueError(
                        f"نسبة الضغط مرتفعة بشكل غير آمن في الملف {info.filename}."
                    )

            suffix = PurePosixPath(info.filename).suffix.lower()
            if suffix == ".csv":
                csv_members.append({
                    "name": info.filename,
                    "size_bytes": int(info.file_size),
                    "compressed_bytes": int(info.compress_size),
                    "metadata": parse_recording_filename(info.filename),
                })
            else:
                ignored.append(info.filename)

        if not csv_members:
            supported = "لم يُعثر على أي ملف CSV صالح داخل الأرشيف."
            if ignored:
                supported += " تم تجاهل الملفات غير المدعومة أو ملفات النظام."
            raise ValueError(supported)

        return {
            "members": csv_members,
            "ignored": ignored,
            "member_count": len(infos),
            "csv_count": len(csv_members),
            "uncompressed_bytes": int(total_uncompressed),
        }


def _find_alias(columns: list[str], canonical: str) -> str | None:
    lookup = {str(column).strip().lower(): column for column in columns}
    for alias in _METADATA_ALIASES[canonical]:
        if alias in lookup:
            return lookup[alias]
    return None


def _values_agree(series: pd.Series, inferred_value: str) -> bool:
    values = series.dropna().astype(str).str.strip()
    if values.empty:
        return True
    # Compare both exact values and normalized gesture spelling.
    if canonical_name := inferred_value:
        normalized = re.sub(r"[_\-\s]+", " ", canonical_name).casefold()
        return all(
            re.sub(r"[_\-\s]+", " ", value).casefold() == normalized
            for value in values.unique()
        )
    return True


def read_csv_zip_archive(zip_bytes: bytes) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read homogeneous raw CSVs from ZIP and add auditable filename metadata."""
    inspection = inspect_csv_zip(zip_bytes)
    file_frames: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []
    expected_columns: list[str] | None = None

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for member in inspection["members"]:
            name = member["name"]
            try:
                payload = archive.read(name)
                frame = pd.read_csv(io.BytesIO(payload), low_memory=False)
            except Exception as exc:
                raise ValueError(f"تعذر قراءة CSV داخل الأرشيف ({name}): {exc}") from exc

            if frame.empty:
                raise ValueError(f"الملف {name} لا يحتوي صفوف بيانات.")
            if len(frame.columns) == 0 or any(not str(c).strip() for c in frame.columns):
                raise ValueError(f"الملف {name} يحتوي أسماء أعمدة غير صالحة.")

            columns = list(frame.columns)
            if expected_columns is None:
                expected_columns = columns
            elif set(columns) != set(expected_columns):
                missing = sorted(set(expected_columns) - set(columns))
                extra = sorted(set(columns) - set(expected_columns))
                raise ValueError(
                    f"بنية الأعمدة غير متطابقة في {name}. "
                    f"الأعمدة الناقصة: {missing or 'لا يوجد'}؛ "
                    f"الأعمدة الإضافية: {extra or 'لا يوجد'}. "
                    "وحّد بنية ملفات CSV قبل دمجها."
                )
            else:
                frame = frame[expected_columns]

            inferred = member["metadata"] or {}
            original_row_count = int(len(frame))
            missing_cells = int(frame.isna().sum().sum())
            duplicate_rows = int(frame.duplicated().sum())

            metadata_added: list[str] = []
            for canonical in ("subject_id", "gesture_label", "recording_id"):
                inferred_value = inferred.get(canonical)
                alias_col = _find_alias(list(frame.columns), canonical)
                if canonical in frame.columns:
                    source_col = canonical
                elif alias_col is not None:
                    source_col = alias_col
                    frame[canonical] = frame[source_col]
                    metadata_added.append(canonical)
                elif inferred_value is not None:
                    frame[canonical] = inferred_value
                    metadata_added.append(canonical)
                    source_col = None
                else:
                    source_col = None

                if inferred_value is not None and source_col is not None:
                    if not _values_agree(frame[source_col], inferred_value):
                        raise ValueError(
                            f"القيمة الموجودة في العمود {source_col} لا تتطابق مع "
                            f"اسم الملف {name} (القيمة المستنتجة: {inferred_value}). "
                            "راجع أسماء الملفات أو بياناتها قبل الدمج."
                        )

            if "sample_index" not in frame.columns:
                alias_col = _find_alias(list(frame.columns), "sample_index")
                if alias_col is not None:
                    frame["sample_index"] = frame[alias_col]
                    metadata_added.append("sample_index")
                else:
                    frame["sample_index"] = np.arange(len(frame), dtype=np.int64)
                    metadata_added.append("sample_index")

            frame["archive_member"] = name
            metadata_added.append("archive_member")

            # Count signal-like cells that fail numeric conversion. Identifier and
            # class columns are excluded from this diagnostic.
            excluded = {
                "subject_id", "gesture_label", "recording_id", "source_file",
                "archive_member",
            }
            candidate_columns = [c for c in frame.columns if c not in excluded]
            numeric_invalid = 0
            numeric_values: dict[str, np.ndarray] = {}
            for column in candidate_columns:
                original = frame[column]
                numeric = pd.to_numeric(original, errors="coerce")
                numeric_invalid += int((original.notna() & numeric.isna()).sum())
                numeric_values[str(column).strip().lower()] = numeric.to_numpy(dtype=float, na_value=np.nan)

            time_aliases = {"time", "time (ms)", "time_ms", "time (milliseconds)", "timestamp"}
            index_aliases = {"sample_index", "sample_id", "sample", "index"}
            time_key = next((key for key in numeric_values if key in time_aliases), None)
            index_key = next((key for key in numeric_values if key in index_aliases), None)
            sequence_key = time_key or index_key
            non_increasing = 0
            irregular_steps = 0
            median_step = np.nan
            if sequence_key is not None:
                sequence = numeric_values[sequence_key]
                sequence = sequence[np.isfinite(sequence)]
                if len(sequence) > 1:
                    differences = np.diff(sequence)
                    non_increasing = int(np.sum(differences <= 0))
                    positive = differences[differences > 0]
                    if len(positive):
                        median_step = float(np.median(positive))
                        irregular_steps = int(np.sum(
                            ~np.isclose(positive, median_step, rtol=1e-3, atol=1e-9)
                        ))

            file_frames.append(frame)
            parsed = member["metadata"] or {}
            audit_rows.append({
                "الملف": name,
                "الصفوف": original_row_count,
                "الحجم (بايت)": int(member["size_bytes"]),
                "الشخص المستنتج": parsed.get("subject_id", ""),
                "رمز الإيماءة": parsed.get("gesture_code", ""),
                "الإيماءة المستنتجة": parsed.get("gesture_label", ""),
                "التسجيل المستنتج": parsed.get("recording_id", ""),
                "القيم المفقودة": missing_cells,
                "الصفوف المكررة بالكامل": duplicate_rows,
                "الخلايا غير الرقمية المحتملة": numeric_invalid,
                "قيم التسلسل غير المتزايدة": non_increasing,
                "فواصل زمنية/عينات غير منتظمة": irregular_steps,
                "الفاصل الوسيط (ms أو عينة)": median_step,
                "الأعمدة المضافة": ", ".join(metadata_added),
            })

    combined = pd.concat(file_frames, ignore_index=True, sort=False)
    manifest = {
        "archive_members": [m["name"] for m in inspection["members"]],
        "ignored_members": inspection["ignored"],
        "csv_files": len(file_frames),
        "rows": int(len(combined)),
        "uncompressed_bytes": inspection["uncompressed_bytes"],
        "schema_columns": expected_columns or [],
    }
    return combined, pd.DataFrame(audit_rows), manifest


def clean_raw_emg_dataframe(
    frame: pd.DataFrame,
    label_col: str,
    channel_cols: list[str],
    boundary_cols: list[str] | None = None,
    remove_exact_duplicates: bool = False,
    remove_invalid_rows: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create a cleaned copy and return a complete before/after audit.

    Signal values that cannot be parsed numerically and infinite values become
    NaN markers. They are never imputed. Row deletion only happens when the
    corresponding explicit option is enabled.
    """
    if frame.empty:
        raise ValueError("لا توجد بيانات لتنظيفها.")
    if not channel_cols:
        raise ValueError("حدد قناة EMG واحدة على الأقل.")
    boundaries = list(boundary_cols or [])
    required = [label_col, *boundaries, *channel_cols]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("أعمدة غير موجودة: " + ", ".join(missing))

    cleaned = frame.copy(deep=True)
    before_rows = int(len(cleaned))
    before_duplicates = int(cleaned.duplicated().sum())
    converted_invalid: dict[str, int] = {}
    nonfinite: dict[str, int] = {}

    for column in channel_cols:
        original = cleaned[column]
        numeric = pd.to_numeric(original, errors="coerce")
        converted_invalid[column] = int((original.notna() & numeric.isna()).sum())
        numeric_array = numeric.to_numpy(dtype=float, na_value=np.nan)
        nonfinite[column] = int(np.isinf(numeric_array).sum())
        numeric_array[~np.isfinite(numeric_array)] = np.nan
        cleaned[column] = numeric_array

    removed_duplicates = 0
    if remove_exact_duplicates:
        cleaned = cleaned.drop_duplicates().copy()
        removed_duplicates = before_rows - int(len(cleaned))

    critical = list(dict.fromkeys([label_col, *boundaries, *channel_cols]))
    missing_mask = cleaned[critical].isna().any(axis=1)
    rows_with_missing_critical = int(missing_mask.sum())
    removed_invalid = 0
    if remove_invalid_rows and rows_with_missing_critical:
        previous = len(cleaned)
        cleaned = cleaned.loc[~missing_mask].copy()
        removed_invalid = previous - int(len(cleaned))

    audit = {
        "rows_before": before_rows,
        "rows_after": int(len(cleaned)),
        "rows_removed_exact_duplicates": int(removed_duplicates),
        "rows_with_missing_critical_fields_before_optional_drop": rows_with_missing_critical,
        "rows_removed_for_missing_critical_fields": int(removed_invalid),
        "duplicate_rows_detected_before": before_duplicates,
        "invalid_numeric_cells_by_channel": converted_invalid,
        "infinite_cells_by_channel": nonfinite,
        "imputation_performed": False,
        "original_frame_modified": False,
    }
    return cleaned.reset_index(drop=True), audit
