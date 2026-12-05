import io
import unittest
import zipfile

import numpy as np
import pandas as pd

from data_sources import (
    load_zip_csv_dataset,
    clean_raw_dataset,
    audit_raw_dataset,
)


def make_zip(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


class ZipSourceTests(unittest.TestCase):
    def test_imports_multiple_recordings_and_infers_filename_metadata(self):
        csv_1 = (
            "Time (ms),Channel 1,Channel 2,Channel 3\n"
            "1,0.1,0.2,0.3\n"
            "2,0.2,0.3,0.4\n"
            "3,0.3,0.4,0.5\n"
        )
        csv_2 = (
            "Time (ms),Channel 1,Channel 2,Channel 3\n"
            "1,1.1,1.2,1.3\n"
            "2,1.2,1.3,1.4\n"
            "3,1.3,1.4,1.5\n"
        )
        payload = make_zip({
            "P1/P1_G1_Resting_R01.csv": csv_1,
            "P1/P1_G2_Fist_R02 .csv": csv_2,
            "README.txt": "not a data file",
        })
        frame, manifest, summary = load_zip_csv_dataset(payload)

        self.assertEqual(len(frame), 6)
        self.assertEqual(summary["csv_files_loaded"], 2)
        self.assertEqual(len(manifest), 2)
        self.assertEqual(set(frame["subject_id"]), {"P1"})
        self.assertEqual(set(frame["gesture_label"]), {"Resting", "Fist"})
        self.assertEqual(set(frame["gesture_code"]), {"G1", "G2"})
        self.assertEqual(frame["source_file"].nunique(), 2)
        self.assertEqual(set(frame.groupby("source_file")["sample_index"].min()), {0})
        self.assertEqual(summary["skipped_files"], ["README.txt"])

    def test_import_preserves_explicit_metadata_in_combined_csv(self):
        csv_data = (
            "subject_id,gesture_label,recording_id,sample_index,Channel 1\n"
            "P2,Fist,P2_G2_R16,0,0.5\n"
            "P2,Resting,P2_G1_R16,1,0.2\n"
        )
        payload = make_zip({"combined.csv": csv_data})
        frame, _, summary = load_zip_csv_dataset(payload)
        self.assertEqual(set(frame["gesture_label"]), {"Fist", "Resting"})
        self.assertEqual(set(frame["subject_id"]), {"P2"})
        self.assertEqual(set(frame["recording_id"]), {"P2_G2_R16", "P2_G1_R16"})
        self.assertEqual(summary["combined_rows"], 2)

    def test_rejects_path_traversal_archive_members(self):
        payload = make_zip({"../outside.csv": "Channel 1\n1\n"})
        with self.assertRaisesRegex(ValueError, "مسار غير آمن"):
            load_zip_csv_dataset(payload)

    def test_rejects_invalid_zip(self):
        with self.assertRaisesRegex(ValueError, "أرشيف ZIP صالح"):
            load_zip_csv_dataset(b"not a zip file")

    def test_cleaning_is_transparent_and_keeps_rows_by_default(self):
        frame = pd.DataFrame({
            " gesture_label ": ["Resting", "Resting", "Fist"],
            " Channel 1 ": ["0.1", "0.1", "bad"],
            "recording_id": ["r1", "r1", "r2"],
        })
        cleaned, log = clean_raw_dataset(
            frame, channel_cols=[" Channel 1 "],
            label_col=" gesture_label ",
            drop_exact_duplicates=False,
            drop_invalid_signal_rows=False,
        )
        self.assertEqual(len(cleaned), 3)
        self.assertTrue(pd.isna(cleaned.loc[2, "Channel 1"]))
        self.assertEqual(log["numeric_values_coerced_to_missing"][" Channel 1 "], 1)
        self.assertEqual(log["rows_removed_total"], 0)

    def test_cleaning_can_optionally_remove_duplicates_and_invalid_rows(self):
        frame = pd.DataFrame({
            "gesture_label": ["Resting", "Resting", "Fist"],
            "Channel 1": [0.1, 0.1, np.nan],
        })
        cleaned, log = clean_raw_dataset(
            frame, channel_cols=["Channel 1"], label_col="gesture_label",
            drop_exact_duplicates=True, drop_invalid_signal_rows=True,
        )
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(log["duplicate_rows_removed"], 1)
        self.assertEqual(log["invalid_signal_rows_removed"], 1)
        self.assertEqual(log["rows_removed_total"], 2)

    def test_audit_reports_missingness_and_duplicates_without_mutation(self):
        frame = pd.DataFrame({
            "gesture_label": ["Resting", "Resting"],
            "Channel 1": [0.1, np.nan],
            "recording_id": ["r1", "r1"],
        })
        before = frame.copy(deep=True)
        report = audit_raw_dataset(frame, ["Channel 1"], "gesture_label")
        self.assertEqual(report["rows"], 2)
        self.assertEqual(report["missing_channel_values"]["Channel 1"], 1)
        self.assertEqual(report["exact_duplicate_rows"], 0)
        pd.testing.assert_frame_equal(frame, before)


if __name__ == "__main__":
    unittest.main()
