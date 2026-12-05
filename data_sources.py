"""Safe ZIP ingestion and transparent dataset auditing for sEMG CSV collections."""
from __future__ import annotations

import io
import re
import stat
import zipfile
from pathlib import PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd


MAX_ARCHIVE_BYTES = 150 * 1024 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 500 * 1024 * 1024
MAX_MEMBER_BYTES = 120 * 1024 * 1024
MAX_CSV_FILES = 1000
MAX_COMPRESSION_RATIO = 200


def _safe_member_path(name: str) -> bool:
    """Reject absolute paths, traversal, drive paths, and malformed names."""
    normalized = str(name).replace("\\", "/")
    posix = PurePosixPath(normalized)
    windows = PureWindowsPath(str(name))
    if not normalized or normalized.startswith("/") or windows.is_absolute():
        return False
    if windows.drive or any(part in {"..", ""} for part in posix.parts):
        return False
    if posix.parts and ":" in posix.parts[0]:
        return False
    return True


def _infer_filename_metadata(filename: str) -> dict[str, str]:
    """Infer metadata only from an explicit Pn_Gn_label_Rn filename pattern."""
    stem = PurePosixPath(filename).stem.strip()
    pattern = re.compile(
        r"^(?P<subject>(?:P|S)\d+)[_-]G(?P<gesture_code>\d+)[_-]"
        r"(?P<gesture_label>.+?)[_-]R(?P<recording>\d+)$",
        flags=re.IGNORECASE,
    )
    match = pattern.match(stem)
    if not match:
        return {}

    raw_label = re.sub(r"[_\s]+", " ", match.group("gesture_label")).strip()
    if not raw_label:
        return {}

    known_labels = {
        "rest": "Resting",
        "resting": "Resting",
        "fist": "Fist",
        "fist with wrist flexion": "Fist With Wrist Flexion",
    }
    label = known_labels.get(raw_label.casefold(), raw_label)
    subject = match.group("subject").upper()
    gesture_code = "G" + match.group("gesture_code")
    recording_no = match.group("recording")
    return {
        "subject_id": subject,
        "gesture_code": gesture_code,
        "gesture_label": label,
        "recording_id": f"{subject}_{gesture_code}_R{recording_no}",
    }


def _read_csv_bytes(payload: bytes, member_name: str) -> pd.DataFrame:
    """Read CSV bytes with explicit encoding fallback and normalized headers."""
    try:
        frame = pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig")
    except UnicodeDecodeError:
        frame = pd.read_csv(io.BytesIO(payload), encoding="cp1252")
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"ملف CSV فارغ: {member_name}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"تعذر تحليل CSV في الملف {member_name}: {exc}") from exc

    normalized = [
        str(column).replace("\ufeff", "").strip()
        for column in frame.columns
    ]
    if any(not name for name in normalized):
        raise ValueError(f"يوجد اسم عمود فارغ في {member_name}.")
    if len(set(normalized)) != len(normalized):
        raise ValueError(
            f"تكررت أسماء أعمدة بعد إزالة المسافات في {member_name}; "
            "راجع رأس الملف يدويًا."
        )
    frame.columns = normalized

    # Empty lines carry no samples and can safely be omitted with an audit count.
    empty_rows_removed = int(frame.isna().all(axis=1).sum())
    frame = frame.dropna(how="all").reset_index(drop=True)
    frame.attrs["empty_rows_removed"] = empty_rows_removed
    if frame.empty:
        raise ValueError(f"لا توجد عينات بعد استبعاد الصفوف الفارغة في {member_name}.")

    return frame


def load_zip_csv_dataset(
    archive_bytes: bytes,
    *,
    max_archive_bytes: int = MAX_ARCHIVE_BYTES,
    max_total_uncompressed_bytes: int = MAX_TOTAL_UNCOMPRESSED_BYTES,
    max_member_bytes: int = MAX_MEMBER_BYTES,
    max_csv_files: int = MAX_CSV_FILES,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load CSV recordings from a ZIP in memory, without extracting to disk.

    Supports individual raw recording CSVs and combined CSV datasets. It does
    not execute archive content, overwrite input columns, or fabricate labels.
    """
    if not isinstance(archive_bytes, (bytes, bytearray)):
        raise TypeError("يجب تمرير محتوى ZIP بصيغة bytes.")
    if not archive_bytes:
        raise ValueError("ملف ZIP فارغ.")
    if len(archive_bytes) > max_archive_bytes:
        raise ValueError(
            f"حجم ملف ZIP أكبر من الحد المسموح ({max_archive_bytes // (1024*1024)} MB)."
        )

    try:
        archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("الملف ليس أرشيف ZIP صالحًا أو أنه تالف.") from exc

    frames: list[pd.DataFrame] = []
    manifest_rows: list[dict] = []
    skipped_files: list[str] = []
    total_uncompressed = 0
    csv_members = []

    with archive:
        infos = archive.infolist()
        if len(infos) > max_csv_files * 3:
            raise ValueError("يحتوي الأرشيف على عدد كبير جدًا من العناصر.")

        for info in infos:
            raw_name = info.filename
            if info.is_dir():
                continue
            if not _safe_member_path(raw_name):
                raise ValueError(f"رُفض مسار غير آمن داخل الأرشيف: {raw_name}")

            unix_mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(unix_mode):
                raise ValueError(f"لا يُسمح بالروابط الرمزية داخل الأرشيف: {raw_name}")

            basename = PurePosixPath(raw_name).name
            if basename.startswith(".") or "__MACOSX" in PurePosixPath(raw_name).parts:
                skipped_files.append(raw_name)
                continue

            suffix = PurePosixPath(raw_name).suffix.casefold()
            if suffix != ".csv":
                skipped_files.append(raw_name)
                continue

            if info.file_size < 1:
                skipped_files.append(raw_name)
                continue
            if info.file_size > max_member_bytes:
                raise ValueError(f"الملف داخل الأرشيف يتجاوز الحد المسموح: {raw_name}")

            total_uncompressed += info.file_size
            if total_uncompressed > max_total_uncompressed_bytes:
                raise ValueError("الحجم الإجمالي بعد فك الضغط يتجاوز الحد المسموح.")
            if info.compress_size == 0:
                raise ValueError(f"حجم ضغط غير صالح للملف: {raw_name}")
            ratio = info.file_size / info.compress_size
            if ratio > MAX_COMPRESSION_RATIO:
                raise ValueError(
                    f"نسبة ضغط غير معتادة قد تشير إلى ملف ZIP قنبلة ضغط: {raw_name}"
                )
            csv_members.append(info)

        if not csv_members:
            mat_members = [
                name for name in skipped_files
                if PurePosixPath(name).suffix.casefold() == ".mat"
            ]
            if mat_members:
                raise ValueError(
                    "يحتوي الأرشيف على ملفات MATLAB MAT فقط أو لا يحتوي CSV. "
                    "استخدم مصدر MATLAB MAT حاليًا؛ دعم ZIP لملفات MAT غير مفعّل في هذا الإصدار."
                )
            raise ValueError("لم أجد ملفات CSV قابلة للقراءة داخل الأرشيف.")

        if len(csv_members) > max_csv_files:
            raise ValueError(f"عدد ملفات CSV أكبر من الحد المسموح ({max_csv_files}).")

        reference_columns: set[str] | None = None
        schema_mismatches = []
        all_names = set()

        for info in csv_members:
            try:
                payload = archive.read(info)
            except (RuntimeError, zipfile.BadZipFile, OSError) as exc:
                raise ValueError(f"تعذر قراءة الملف من الأرشيف: {info.filename}") from exc

            frame = _read_csv_bytes(payload, info.filename)
            empty_rows_removed = int(frame.attrs.get("empty_rows_removed", 0))
            original_columns = list(frame.columns)
            current_columns = set(original_columns)
            if reference_columns is None:
                reference_columns = current_columns
            elif current_columns != reference_columns:
                schema_mismatches.append({
                    "file": info.filename,
                    "missing_columns": sorted(reference_columns - current_columns),
                    "additional_columns": sorted(current_columns - reference_columns),
                })

            # Standardize row order within each member without modifying its source values.
            if "sample_index" not in frame.columns:
                frame["sample_index"] = np.arange(len(frame), dtype=np.int64)

            inferred = _infer_filename_metadata(info.filename)
            inferred_fields = []
            for field, value in inferred.items():
                if field not in frame.columns:
                    frame[field] = value
                    inferred_fields.append(field)
                else:
                    existing = frame[field]
                    empty_mask = existing.isna() | existing.astype(str).str.strip().eq("")
                    fill_count = int(empty_mask.sum())
                    if fill_count:
                        frame.loc[empty_mask, field] = value
                        inferred_fields.append(f"{field} (filled {fill_count} empty rows)")

            # Preserve any explicit recording identifier. If absent, use the
            # filename-derived identifier; source_file separately retains the
            # physical archive member as an independent boundary.

            frame["source_file"] = info.filename
            frame["archive_member"] = info.filename
            frames.append(frame)
            all_names.update(frame.columns)

            manifest_rows.append({
                "file": info.filename,
                "rows": int(len(frame)),
                "columns": len(original_columns),
                "empty_rows_removed": empty_rows_removed,
                "metadata_inferred": ", ".join(inferred_fields) if inferred_fields else "none",
                "subject_id": inferred.get("subject_id", ""),
                "gesture_label": inferred.get("gesture_label", ""),
                "recording_id": inferred.get("recording_id", ""),
                "compressed_bytes": int(info.compress_size),
                "uncompressed_bytes": int(info.file_size),
            })

    combined = pd.concat(frames, ignore_index=True, sort=False)
    # Convert common signal/time/index columns to numeric when possible. Invalid
    # non-empty text becomes NaN and remains visible to the quality audit.
    numeric_name = re.compile(
        r"(?i)(^time\b|time\s*\(|^sample_index$|^channel[\s_-]*\d|^ch[_-]?\d|emg)"
    )
    numeric_conversion_log = {}
    for column in combined.columns:
        if numeric_name.search(str(column)):
            before = combined[column]
            converted = pd.to_numeric(before, errors="coerce")
            newly_invalid = int((before.notna() & converted.isna()).sum())
            combined[column] = converted
            if newly_invalid:
                numeric_conversion_log[column] = newly_invalid

    original_schema = sorted(reference_columns or set())
    summary = {
        "archive_members": len(infos),
        "csv_files_loaded": len(csv_members),
        "skipped_files": skipped_files,
        "schema_mismatches": schema_mismatches,
        "schema_reference": original_schema,
        "numeric_conversion_invalid": numeric_conversion_log,
        "total_uncompressed_bytes": int(total_uncompressed),
        "combined_rows": int(len(combined)),
        "combined_columns": int(len(combined.columns)),
        "unique_subjects": (
            sorted(combined["subject_id"].dropna().astype(str).unique().tolist())
            if "subject_id" in combined else []
        ),
        "unique_gestures": (
            sorted(combined["gesture_label"].dropna().astype(str).unique().tolist())
            if "gesture_label" in combined else []
        ),
    }
    manifest = pd.DataFrame(manifest_rows)
    return combined, manifest, summary


def clean_raw_dataset(
    frame: pd.DataFrame,
    *,
    channel_cols: list[str],
    label_col: str,
    drop_exact_duplicates: bool = False,
    drop_invalid_signal_rows: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Create a traceable analysis copy; never overwrite the imported source."""
    original_columns = list(frame.columns)
    normalized_columns = [str(c).replace("\ufeff", "").strip() for c in original_columns]
    if len(set(normalized_columns)) != len(normalized_columns) or any(not c for c in normalized_columns):
        raise ValueError("أسماء الأعمدة غير صالحة أو مكررة بعد إزالة المسافات.")

    column_map = dict(zip(original_columns, normalized_columns))
    label_col = column_map.get(label_col, label_col)
    channel_cols = [column_map.get(c, c) for c in channel_cols]
    missing = [c for c in [label_col, *channel_cols] if c not in normalized_columns]
    if missing:
        raise ValueError("أعمدة غير موجودة للتنظيف: " + ", ".join(missing))

    cleaned = frame.copy()
    log = {
        "input_rows": int(len(cleaned)),
        "duplicate_rows_removed": 0,
        "invalid_signal_rows_removed": 0,
        "numeric_values_coerced_to_missing": {},
        "operations": [],
    }

    if normalized_columns != original_columns:
        cleaned.columns = normalized_columns
        log["operations"].append("trimmed column-name whitespace")

    for column in channel_cols:
        before = cleaned[column]
        converted = pd.to_numeric(before, errors="coerce")
        invalid = int((before.notna() & converted.isna()).sum())
        if invalid:
            log["numeric_values_coerced_to_missing"][column] = invalid
        cleaned[column] = converted
    cleaned[label_col] = cleaned[label_col].astype("string").str.strip()

    if drop_exact_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        log["duplicate_rows_removed"] = int(before - len(cleaned))
        if before != len(cleaned):
            log["operations"].append("removed exact duplicate rows")

    if drop_invalid_signal_rows:
        before = len(cleaned)
        cleaned = cleaned.dropna(subset=[label_col, *channel_cols]).reset_index(drop=True)
        log["invalid_signal_rows_removed"] = int(before - len(cleaned))
        if before != len(cleaned):
            log["operations"].append("removed rows with missing label/channel values")

    log["output_rows"] = int(len(cleaned))
    log["rows_removed_total"] = int(log["input_rows"] - log["output_rows"])
    if not log["operations"]:
        log["operations"].append("numeric conversion and label trimming only; rows retained")
    return cleaned, log


def audit_raw_dataset(
    frame: pd.DataFrame,
    channel_cols: list[str],
    label_col: str,
) -> dict:
    """Return descriptive QA findings without silently changing the dataset."""
    missing_columns = [c for c in [label_col, *channel_cols] if c not in frame.columns]
    if missing_columns:
        raise ValueError("أعمدة غير موجودة للفحص: " + ", ".join(missing_columns))

    channel_missing = {
        column: int(pd.to_numeric(frame[column], errors="coerce").isna().sum())
        for column in channel_cols
    }
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "missing_labels": int(frame[label_col].isna().sum()),
        "missing_channel_values": channel_missing,
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "gesture_counts": frame[label_col].astype("string").value_counts(dropna=False).to_dict(),
        "subjects": (
            int(frame["subject_id"].nunique(dropna=True))
            if "subject_id" in frame else None
        ),
        "recordings": (
            int(frame["source_file"].nunique(dropna=True))
            if "source_file" in frame else (
                int(frame["recording_id"].nunique(dropna=True))
                if "recording_id" in frame else None
            )
        ),
    }
