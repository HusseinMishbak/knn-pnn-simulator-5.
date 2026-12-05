import io
import unittest

import numpy as np
import pandas as pd
from scipy.io import savemat

from core import synthetic_data, pnn_predict, extract_features, split_data
from data_io import load_mat_variables, orient_signal_matrix, build_emg_frame
from signal_processing import preprocess_emg
from experiments import run_experiment
from advanced_evaluation import run_cross_subject_evaluation
from reporting import build_thesis_reports
from archive_io import parse_recording_filename, read_csv_zip_archive, clean_raw_emg_dataframe


class CoreTests(unittest.TestCase):
    def test_pnn_numerical_stability(self):
        X = np.array([[0, 0], [.1, .1], [10, 10], [10.1, 10.1]], float)
        y = np.array([0, 0, 1, 1])
        pred, prob = pnn_predict(X, y, np.array([[.02, .02], [10.02, 10.02]]), .2)
        self.assertEqual(pred.tolist(), [0, 1])
        self.assertTrue(np.allclose(prob.sum(axis=1), 1))

    def test_feature_windows_respect_recording_boundaries(self):
        rows = []
        for label, rec, offset in [("open", "r1", 0), ("close", "r2", 100)]:
            for i in range(32):
                rows.append({"label": label, "recording": rec, "ch1": np.sin(i/3)+offset})
        frame = extract_features(pd.DataFrame(rows), "label", ["ch1"], ["recording"],
                                 16, 16, ["MAV", "RMS", "WL", "STD"])
        self.assertEqual(len(frame), 4)
        self.assertEqual(set(frame.recording), {"r1", "r2"})

    def test_noncontiguous_repeated_label_is_not_merged(self):
        rows = []
        for label, offset in [("open", 0), ("close", 10), ("open", 20)]:
            for i in range(16):
                rows.append({"label": label, "recording": "same_recording", "ch1": np.sin(i/3)+offset})
        extracted = extract_features(
            pd.DataFrame(rows), "label", ["ch1"], ["recording"],
            16, 16, ["MAV", "RMS"]
        )
        self.assertEqual(len(extracted), 3)
        self.assertEqual(extracted["label"].tolist(), ["open", "close", "open"])
        self.assertEqual(extracted["window_start"].tolist(), [0, 16, 32])


    def test_mad_matches_matlab_default_mean_absolute_deviation(self):
        frame = pd.DataFrame({
            "label": ["gesture"] * 4,
            "ch1": [0.0, 1.0, 2.0, 3.0],
        })
        features = extract_features(
            frame, "label", ["ch1"], [], 4, 4,
            ["MAD", "STD", "VAR", "ZC"], threshold=0.0
        )
        self.assertAlmostEqual(features.loc[0, "ch1_MAD"], 1.0)
        self.assertAlmostEqual(features.loc[0, "ch1_VAR"], 5.0 / 3.0)
        self.assertAlmostEqual(features.loc[0, "ch1_STD"], np.sqrt(5.0 / 3.0))

    def test_group_split_no_subject_overlap(self):
        df = synthetic_data(600, 3, .7, 9)
        tr, va, te = split_data(df, ["MAV_demo", "RMS_demo", "WL_demo"], "label",
                                ["subject_id"], .2, .2, 9)
        self.assertFalse(set(tr.subject_id) & set(va.subject_id))
        self.assertFalse(set(tr.subject_id) & set(te.subject_id))
        self.assertFalse(set(va.subject_id) & set(te.subject_id))
        self.assertEqual(set(tr.label), set(va.label))
        self.assertEqual(set(tr.label), set(te.label))


    def test_subject_split_takes_precedence_over_recording_ids(self):
        df = synthetic_data(600, 3, .7, 9)
        df["recording_id"] = [
            f"{subject}_R{index % 2}"
            for index, subject in enumerate(df["subject_id"])
        ]
        tr, va, te = split_data(
            df, ["MAV_demo", "RMS_demo", "WL_demo"], "label",
            ["subject_id", "recording_id"], .2, .2, 9
        )
        self.assertFalse(set(tr.subject_id) & set(va.subject_id))
        self.assertFalse(set(tr.subject_id) & set(te.subject_id))
        self.assertFalse(set(va.subject_id) & set(te.subject_id))

    def test_row_split_retains_all_rows(self):
        df = synthetic_data(300, 3, .8, 4)
        tr, va, te = split_data(df, ["MAV_demo", "RMS_demo", "WL_demo"], "label",
                                test_size=.2, validation_size=.2, seed=4)
        self.assertEqual(len(tr)+len(va)+len(te), len(df))

    def test_mat_variable_reader_and_orientation(self):
        buffer = io.BytesIO()
        signal = np.arange(16*120, dtype=float).reshape(16, 120)
        labels = np.tile([1, 2, 3], 40).reshape(-1, 1)
        repetitions = np.repeat(np.arange(1, 7), 20)
        savemat(buffer, {"emg": signal, "restimulus": labels, "repetition": repetitions})
        variables = load_mat_variables(buffer.getvalue())
        oriented = orient_signal_matrix(variables["emg"])
        self.assertEqual(oriented.shape, (120, 16))
        frame, channels = build_emg_frame(
            variables, "emg", "restimulus", ["repetition"], list(range(16))
        )
        self.assertEqual(frame.shape, (120, 19))
        self.assertEqual(channels[0], "ch_01")
        self.assertEqual(set(frame["restimulus"]), {"1", "2", "3"})

    def test_mat_loader_rejects_unlabelled_signal_alignment(self):
        buffer = io.BytesIO()
        savemat(buffer, {"emg": np.ones((100, 8)), "label": np.ones(90)})
        variables = load_mat_variables(buffer.getvalue())
        with self.assertRaises(ValueError):
            build_emg_frame(variables, "emg", "label")

    def test_preprocessing_preserves_length_and_finiteness(self):
        fs = 1000.0
        t = np.arange(1200) / fs
        frame = pd.DataFrame({
            "label": ["move"] * 600 + ["rest"] * 600,
            "recording": ["r1"] * 600 + ["r2"] * 600,
            "ch1": np.sin(2*np.pi*10*t) + .5*np.sin(2*np.pi*100*t),
        }, index=np.arange(1200) + 10)
        filtered, meta = preprocess_emg(
            frame, ["ch1"], fs, bandpass=(20, 200), boundary_cols=["label", "recording"]
        )
        self.assertEqual(len(filtered), len(frame))
        self.assertTrue(np.isfinite(filtered["ch1"]).all())
        self.assertEqual(meta["segments_processed"], 2)


    def test_feature_extraction_does_not_bridge_sample_index_gap(self):
        rows = []
        for sample_index in list(range(12)) + list(range(20, 32)):
            rows.append({
                "label": "open",
                "recording": "same_recording",
                "sample_index": sample_index,
                "ch1": float(np.sin(sample_index / 3)),
            })
        frame = pd.DataFrame(rows)
        with self.assertRaises(ValueError):
            extract_features(
                frame, "label", ["ch1"], ["recording"], 16, 16,
                ["MAV", "RMS"], order_col="sample_index"
            )

    def test_preprocessing_splits_same_recording_when_sample_index_has_gap(self):
        fs = 1000.0
        n = 300
        t = np.arange(n) / fs
        values = np.r_[np.sin(2*np.pi*30*t), np.sin(2*np.pi*30*t)]
        frame = pd.DataFrame({
            "label": ["move"] * (2*n),
            "recording": ["r1"] * (2*n),
            "sample_index": list(range(n)) + list(range(n+20, 2*n+20)),
            "ch1": values,
        })
        _, meta = preprocess_emg(
            frame, ["ch1"], fs, bandpass=(20, 200),
            boundary_cols=["label", "recording"], order_col="sample_index"
        )
        self.assertEqual(meta["segments_processed"], 2)

    def test_preprocessing_rejects_invalid_nyquist(self):
        frame = pd.DataFrame({"ch1": np.sin(np.arange(100)), "label": ["a"]*100})
        with self.assertRaises(ValueError):
            preprocess_emg(frame, ["ch1"], 100.0, bandpass=(20, 60))

    def test_experiment_tunes_on_validation_and_tests_on_holdout(self):
        df = synthetic_data(450, 3, .75, 12)
        tr, va, te = split_data(
            df, ["MAV_demo", "RMS_demo", "WL_demo"], "label",
            test_size=.2, validation_size=.2, seed=12
        )
        result = run_experiment(
            tr, va, te, ["MAV_demo", "RMS_demo", "WL_demo"], "label",
            auto_tune=True, seed=12
        )
        self.assertEqual(set(result["test_metrics"]), {"KNN", "PNN"})
        self.assertEqual(len(result["predictions"]), len(te))
        for model in ("KNN", "PNN"):
            for metric in ("Accuracy", "Macro-F1", "Balanced accuracy"):
                value = result["test_metrics"][model][metric]
                self.assertTrue(np.isfinite(value))
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
        self.assertIn("validation_macro_f1", result["tuning"].columns)


    def test_end_to_end_mat_to_features_models_and_thesis_report(self):
        buffer = io.BytesIO()
        rng = np.random.default_rng(42)
        samples_per_gesture = 120
        labels = np.tile(np.repeat([1, 2, 3], samples_per_gesture), 3)
        repetitions = np.repeat([1, 2, 3], 3 * samples_per_gesture)
        t = np.arange(len(labels), dtype=float)
        signal = np.column_stack([
            np.sin(t * (0.015 + labels * 0.006)) * labels + rng.normal(0, .03, len(t)),
            np.cos(t * (0.012 + labels * 0.004)) * (labels + .5) + rng.normal(0, .03, len(t)),
            np.sin(t * .03) * (labels * .5) + rng.normal(0, .02, len(t)),
        ])
        savemat(buffer, {
            "emg": signal,
            "restimulus": labels.reshape(-1, 1),
            "rerepetition": repetitions.reshape(-1, 1),
            "Frequency": np.array([[200.0]]),
            "Subject": np.array([[2]]),
        })
        variables = load_mat_variables(buffer.getvalue())
        raw, channel_names = build_emg_frame(
            variables, "emg", "restimulus", ["rerepetition"], [0, 1, 2]
        )
        self.assertEqual(raw.shape[0], len(labels))
        self.assertEqual(channel_names, ["ch_01", "ch_02", "ch_03"])
        self.assertEqual(float(np.asarray(variables["Frequency"]).squeeze()), 200.0)
        self.assertEqual(str(np.asarray(variables["Subject"]).squeeze().item()), "2")

        feature_frame = extract_features(
            raw, "restimulus", channel_names, ["rerepetition"], 20, 20,
            ["MAV", "RMS", "MAD", "WL", "STD"], order_col="sample_index"
        )
        feature_cols = [
            column for column in feature_frame.select_dtypes(include=np.number).columns
            if column not in ("window_start", "window_end")
        ]
        train, validation, test = split_data(
            feature_frame, feature_cols, "restimulus", ["rerepetition"],
            test_size=.2, validation_size=.2, seed=11
        )
        result = run_experiment(
            train, validation, test, feature_cols, "restimulus",
            knn_k=3, pnn_sigma=.7, auto_tune=False, seed=11
        )
        self.assertEqual(set(result["test_metrics"]), {"KNN", "PNN"})
        self.assertEqual(len(result["predictions"]), len(test))

        from reporting import build_thesis_reports
        payload = {
            "generated_at": "2026-12-05T00:00:00+00:00",
            "dataset": {
                "name": "S2_E2_A1.mat", "kind": "NinaPro MAT",
                "sha256": "synthetic-test-fixture", "raw_samples": len(raw),
                "feature_rows": len(feature_frame), "channels": channel_names,
                "classes": ["1", "2", "3"], "is_synthetic": False,
            },
            "preprocessing": {
                "sampling_rate_hz": 200.0, "window_samples": 20,
                "overlap_percent": 0, "bandpass_hz": None, "notch_hz": None,
            },
            "split": {
                "strategy": "repetition-independent",
                "train": len(train), "validation": len(validation), "test": len(test),
            },
            "features": feature_cols,
            "seed": 11,
            "parameters": result["parameters"],
            "validation_metrics": result["validation_metrics"],
            "test_metrics": result["test_metrics"],
            "per_class": result["per_class"],
            "software_versions": {"python": "test"},
        }
        docx_bytes, pdf_bytes = build_thesis_reports(payload, [])
        self.assertTrue(docx_bytes.startswith(b"PK"))
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_report_requires_final_test_results(self):
        with self.assertRaises(ValueError):
            build_thesis_reports({"test_metrics": {}}, [])

    def test_bilingual_thesis_report_exports_docx_and_pdf(self):
        payload = {
            "title_en": "sEMG report",
            "title_ar": "تقرير sEMG",
            "generated_at": "2026-12-05T00:00:00+00:00",
            "dataset": {
                "name": "measured-data.csv",
                "kind": "Custom raw EMG CSV",
                "sha256": "abc123",
                "raw_samples": 1000,
                "feature_rows": 100,
                "channels": ["ch_01"],
                "classes": ["open", "close"],
                "is_synthetic": False,
            },
            "preprocessing": {
                "sampling_rate_hz": 1000,
                "bandpass_hz": [20, 450],
                "notch_hz": 50,
                "window_samples": 200,
                "overlap_percent": 50,
            },
            "split": {"strategy": "subject-independent", "train": 60, "validation": 20, "test": 20},
            "features": ["ch_01_MAV", "ch_01_RMS"],
            "seed": 17,
            "parameters": {"knn_k": 5, "pnn_sigma": .7, "pnn_prior": "متساوية"},
            "validation_metrics": {
                "KNN": {"Accuracy": .79, "Macro-F1": .77, "Balanced accuracy": .79},
                "PNN": {"Accuracy": .74, "Macro-F1": .73, "Balanced accuracy": .74},
            },
            "test_metrics": {
                "KNN": {"Accuracy": .8, "Macro-F1": .78, "Balanced accuracy": .8},
                "PNN": {"Accuracy": .75, "Macro-F1": .74, "Balanced accuracy": .75},
            },
            "per_class": {},
            "software_versions": {"python": "3.11"},
        }
        docx_bytes, pdf_bytes = build_thesis_reports(payload, [])
        self.assertTrue(docx_bytes.startswith(b"PK"))
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(docx_bytes), 1000)
        self.assertGreater(len(pdf_bytes), 1000)


    def test_cross_subject_loso_keeps_held_out_person_disjoint(self):
        rng = np.random.default_rng(2026)
        rows = []
        centers = {
            "Resting": np.array([0.0, 0.0, 0.2]),
            "Fist": np.array([2.5, 1.8, 2.2]),
            "Flexion": np.array([-2.2, 2.4, 1.4]),
        }
        for subject in ("P1", "P2"):
            subject_shift = 0.15 if subject == "P2" else 0.0
            for gesture, center in centers.items():
                for recording in range(1, 5):
                    recording_id = f"{subject}_{gesture}_R{recording:02d}"
                    for _ in range(8):
                        values = center + subject_shift + rng.normal(0, 0.12, 3)
                        rows.append({
                            "subject_id": subject,
                            "recording_id": recording_id,
                            "gesture_label": gesture,
                            "f1": values[0],
                            "f2": values[1],
                            "f3": values[2],
                        })
        frame = pd.DataFrame(rows)
        result = run_cross_subject_evaluation(
            frame, ["f1", "f2", "f3"], "gesture_label",
            "subject_id", ["recording_id"], validation_size=.2,
            auto_tune=False, knn_k=3, pnn_sigma=.5, seed=31,
        )
        self.assertEqual(result["protocol"], "Leave-One-Subject-Out (LOSO)")
        self.assertEqual(result["subjects"], ["P1", "P2"])
        self.assertEqual(len(result["folds"]), 2)
        for fold in result["folds"]:
            self.assertNotIn(fold["held_out_subject"], fold["training_subjects"])
            self.assertEqual(set(fold["classes"]), {"Resting", "Fist", "Flexion"})
            self.assertGreater(fold["train_windows"], 0)
            self.assertGreater(fold["validation_windows"], 0)
            self.assertGreater(fold["test_windows"], 0)
        self.assertEqual(len(result["predictions"]), len(frame))
        self.assertEqual(set(result["subject_metrics"]["model"]), {"KNN", "PNN"})

    def test_cross_subject_rejects_participant_missing_a_class(self):
        frame = pd.DataFrame({
            "subject_id": ["P1", "P1", "P2", "P2"],
            "recording_id": ["a", "b", "c", "d"],
            "label": ["rest", "fist", "rest", "rest"],
            "f1": [0.0, 1.0, 0.1, 0.2],
        })
        with self.assertRaisesRegex(ValueError, "لا يحتوي جميع الفئات"):
            run_cross_subject_evaluation(
                frame, ["f1"], "label", "subject_id", ["recording_id"]
            )


    def test_cross_subject_loso_supports_two_recordings_per_class(self):
        rng = np.random.default_rng(2027)
        rows = []
        centers = {
            "Resting": np.array([0.0, 0.0, 0.2]),
            "Fist": np.array([2.0, 1.5, 2.2]),
        }
        for subject in ("P1", "P2"):
            for gesture, center in centers.items():
                for recording in range(1, 3):
                    recording_id = f"{subject}_{gesture}_R{recording:02d}"
                    for _ in range(6):
                        values = center + rng.normal(0, 0.1, 3)
                        rows.append({
                            "subject_id": subject,
                            "recording_id": recording_id,
                            "gesture_label": gesture,
                            "f1": values[0],
                            "f2": values[1],
                            "f3": values[2],
                        })
        frame = pd.DataFrame(rows)
        result = run_cross_subject_evaluation(
            frame, ["f1", "f2", "f3"], "gesture_label",
            "subject_id", ["recording_id"], validation_size=.2,
            auto_tune=False, knn_k=3, pnn_sigma=.5, seed=41,
        )
        self.assertEqual(len(result["folds"]), 2)
        for fold in result["folds"]:
            self.assertEqual(fold["validation_folds"], 2)
            self.assertAlmostEqual(fold["validation_fraction"], 0.5)
            self.assertGreater(fold["train_windows"], 0)
            self.assertGreater(fold["validation_windows"], 0)


    def test_cross_subject_loso_supports_one_recording_per_class_with_manual_params(self):
        rng = np.random.default_rng(2028)
        rows = []
        centers = {
            "Resting": np.array([0.0, 0.0, 0.2]),
            "Fist": np.array([2.0, 1.5, 2.2]),
        }
        for subject in ("P1", "P2"):
            for gesture, center in centers.items():
                recording_id = f"{subject}_{gesture}_R01"
                for _ in range(20):
                    values = center + rng.normal(0, 0.12, 3)
                    rows.append({
                        "subject_id": subject,
                        "recording_id": recording_id,
                        "gesture_label": gesture,
                        "f1": values[0],
                        "f2": values[1],
                        "f3": values[2],
                    })
        frame = pd.DataFrame(rows)
        result = run_cross_subject_evaluation(
            frame, ["f1", "f2", "f3"], "gesture_label",
            "subject_id", ["recording_id"], validation_size=.2,
            auto_tune=False, knn_k=3, pnn_sigma=.5, seed=51,
        )
        self.assertEqual(len(result["folds"]), 2)
        for fold in result["folds"]:
            self.assertEqual(fold["validation_windows"], 0)
            self.assertEqual(fold["validation_folds"], 0)
            self.assertEqual(fold["validation_strategy"], "manual parameters; no validation split")
            self.assertEqual(fold["train_windows"], 40)
            self.assertEqual(set(fold["test_metrics"]), {"KNN", "PNN"})
        self.assertEqual(len(result["predictions"]), len(frame))

        with self.assertRaisesRegex(ValueError, "اختر «قيم يدوية»"):
            run_cross_subject_evaluation(
                frame, ["f1", "f2", "f3"], "gesture_label",
                "subject_id", ["recording_id"], validation_size=.2,
                auto_tune=True, seed=51,
            )


    def _make_zip(self, members):
        import zipfile
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, payload in members.items():
                archive.writestr(name, payload)
        return buffer.getvalue()

    def test_parse_recording_filename_supports_wrist_flexion(self):
        parsed = parse_recording_filename(
            "P2_G3_Fist_With_Wrist_Flexion_R16.csv"
        )
        self.assertEqual(parsed["subject_id"], "P2")
        self.assertEqual(parsed["gesture_code"], "G3")
        self.assertEqual(parsed["gesture_label"], "Fist With Wrist Flexion")
        self.assertEqual(parsed["recording_id"], "R16")

    def test_zip_reader_merges_csv_and_infers_metadata_without_losing_recordings(self):
        csv1 = (
            "Time (ms),Channel 1,Channel 2,Channel 3\n"
            "1,0.1,0.2,0.3\n"
            "2,0.2,0.3,0.4\n"
            "3,0.3,0.4,0.5\n"
        )
        csv2 = (
            "Time (ms),Channel 1,Channel 2,Channel 3\n"
            "1,1.1,1.2,1.3\n"
            "2,1.2,1.3,1.4\n"
            "3,1.3,1.4,1.5\n"
        )
        zip_bytes = self._make_zip({
            "P1_G1_Resting_R01.csv": csv1,
            "P2_G2_Fist_R16.csv": csv2,
            "__MACOSX/._P1_G1_Resting_R01.csv": "metadata",
            ".DS_Store": "metadata",
        })
        frame, audit, manifest = read_csv_zip_archive(zip_bytes)
        self.assertEqual(len(frame), 6)
        self.assertEqual(set(frame["subject_id"]), {"P1", "P2"})
        self.assertEqual(set(frame["gesture_label"]), {"Resting", "Fist"})
        self.assertEqual(set(frame["recording_id"]), {"R01", "R16"})
        self.assertEqual(frame.groupby("archive_member").size().to_dict(), {
            "P1_G1_Resting_R01.csv": 3,
            "P2_G2_Fist_R16.csv": 3,
        })
        self.assertEqual(manifest["csv_files"], 2)
        self.assertEqual(len(audit), 2)
        self.assertIn("فواصل زمنية/عينات غير منتظمة", audit.columns)

    def test_zip_reader_rejects_mismatched_csv_schemas(self):
        zip_bytes = self._make_zip({
            "P1_G1_Resting_R01.csv": "Time (ms),Channel 1\n1,0.1\n2,0.2\n",
            "P1_G2_Fist_R02.csv": "Time (ms),Channel 2\n1,0.1\n2,0.2\n",
        })
        with self.assertRaisesRegex(ValueError, "بنية الأعمدة غير متطابقة"):
            read_csv_zip_archive(zip_bytes)

    def test_zip_reader_rejects_path_traversal(self):
        zip_bytes = self._make_zip({
            "../outside.csv": "Time (ms),Channel 1\n1,0.1\n2,0.2\n",
        })
        with self.assertRaisesRegex(ValueError, "مسار ملف غير آمن"):
            read_csv_zip_archive(zip_bytes)

    def test_zip_reader_detects_filename_metadata_conflict(self):
        zip_bytes = self._make_zip({
            "P1_G1_Resting_R01.csv": (
                "gesture_label,Time (ms),Channel 1\n"
                "Fist,1,0.1\nFist,2,0.2\n"
            ),
        })
        with self.assertRaisesRegex(ValueError, "لا تتطابق مع اسم الملف"):
            read_csv_zip_archive(zip_bytes)

    def test_cleaning_creates_copy_and_reports_changes(self):
        original = pd.DataFrame({
            "subject_id": ["P1", "P1", "P1", "P1"],
            "recording_id": ["R01"] * 4,
            "gesture_label": ["Resting"] * 4,
            "sample_index": [0, 1, 1, 3],
            "ch1": ["0.1", "bad", "bad", "inf"],
            "ch2": [0.2, 0.3, 0.3, 0.4],
        })
        cleaned, audit = clean_raw_emg_dataframe(
            original,
            "gesture_label",
            ["ch1", "ch2"],
            boundary_cols=["subject_id", "recording_id"],
            remove_exact_duplicates=True,
            remove_invalid_rows=True,
        )
        self.assertEqual(len(original), 4)
        self.assertEqual(original.loc[1, "ch1"], "bad")
        self.assertEqual(audit["rows_before"], 4)
        self.assertEqual(audit["rows_removed_exact_duplicates"], 1)
        self.assertGreaterEqual(audit["rows_removed_for_missing_critical_fields"], 1)
        self.assertFalse(audit["imputation_performed"])
        self.assertFalse(audit["original_frame_modified"])
        self.assertTrue(pd.api.types.is_numeric_dtype(cleaned["ch1"]))


if __name__ == "__main__":
    unittest.main()
