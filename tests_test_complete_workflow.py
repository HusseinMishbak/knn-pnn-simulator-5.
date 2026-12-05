import unittest

import numpy as np
import pandas as pd

from complete_workflow import run_complete_experiment


def make_grouped_emg(subjects=3, recordings_per_class=1, samples=600, sampling_rate=1000):
    rng = np.random.default_rng(20261205)
    time = np.arange(samples, dtype=float) / sampling_rate
    rows = []
    gestures = {
        "Resting": (32.0, 0.25),
        "Fist": (115.0, 1.10),
    }
    for subject_index in range(subjects):
        subject_id = f"S{subject_index + 1}"
        for gesture, (frequency, amplitude) in gestures.items():
            for recording_index in range(recordings_per_class):
                recording_id = f"{subject_id}_{gesture}_R{recording_index + 1}"
                phase = subject_index * 0.17 + recording_index * 0.09
                signal = amplitude * np.sin(2 * np.pi * frequency * time + phase)
                frame = pd.DataFrame({
                    "gesture_label": gesture,
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "source_file": recording_id + ".mat",
                    "repetition": recording_index + 1,
                    "sample_index": np.arange(samples),
                    "ch_01": signal + rng.normal(0, 0.008, samples),
                    "ch_02": 0.7 * amplitude * np.cos(2 * np.pi * frequency * time + phase)
                               + rng.normal(0, 0.008, samples),
                    "ch_03": 0.4 * amplitude * np.sin(2 * np.pi * (frequency + 8) * time)
                               + rng.normal(0, 0.008, samples),
                })
                rows.append(frame)
    return pd.concat(rows, ignore_index=True)


class CompleteWorkflowTests(unittest.TestCase):
    def test_runs_end_to_end_with_subject_independent_holdout(self):
        raw = make_grouped_emg()
        result = run_complete_experiment(
            raw_frame=raw,
            label_column="gesture_label",
            channel_columns=["ch_01", "ch_02", "ch_03"],
            boundary_columns=["subject_id", "recording_id", "source_file", "repetition"],
            group_candidates=["subject_id", "recording_id", "source_file"],
            dataset_info={"name": "synthetic unit-test fixture", "kind": "test fixture"},
            sampling_rate_hz=1000,
            seed=23,
            selected_features=["MAV", "RMS", "WL", "STD", "MAD"],
            test_size=0.20,
            validation_size=0.20,
        )

        self.assertEqual(result["experiment_design"]["status"], "ready")
        self.assertEqual(result["experiment_design"]["strategy"], "group")
        self.assertEqual(result["split_groups"], ["subject_id"])
        self.assertEqual(set(result["experiment"]["classes"]), {"Resting", "Fist"})
        self.assertGreater(len(result["features"]), 0)
        self.assertEqual(set(result["split_counts"]), {"train", "validation", "test"})
        self.assertEqual(
            result["preprocessing"]["bandpass_hz"],
            [20.0, 450.0],
        )
        self.assertTrue(result["preprocessing"]["filtering_enabled"])
        self.assertNotIn("subject_id", result["model_feature_columns"])
        self.assertNotIn("repetition", result["model_feature_columns"])
        self.assertNotIn("recording_id", result["model_feature_columns"])

        train_subjects = set(result["train"]["subject_id"])
        validation_subjects = set(result["validation"]["subject_id"])
        test_subjects = set(result["test"]["subject_id"])
        self.assertFalse(train_subjects & validation_subjects)
        self.assertFalse(train_subjects & test_subjects)
        self.assertFalse(validation_subjects & test_subjects)

        for partition in (result["train"], result["validation"], result["test"]):
            self.assertEqual(set(partition["gesture_label"]), {"Resting", "Fist"})

    def test_uses_row_stratification_only_when_no_group_identifiers_exist(self):
        raw = make_grouped_emg(subjects=1, recordings_per_class=1)
        raw = raw.drop(columns=["subject_id", "recording_id", "source_file", "repetition"])
        result = run_complete_experiment(
            raw_frame=raw,
            label_column="gesture_label",
            channel_columns=["ch_01"],
            boundary_columns=[],
            group_candidates=[],
            sampling_rate_hz=None,
        )
        self.assertEqual(result["experiment_design"]["strategy"], "stratified_rows")
        self.assertEqual(result["split_groups"], [])
        self.assertTrue(
            any("احتمال تسرب" in note for note in [result["split_strategy"]])
        )
        self.assertIsNone(result["preprocessing"]["bandpass_hz"])
        self.assertTrue(
            any("لم يطبق Band-pass" in note for note in result["processing_notes"])
        )

    def test_blocks_grouped_dataset_with_too_few_independent_recordings(self):
        raw = make_grouped_emg(subjects=1, recordings_per_class=2, samples=400)
        with self.assertRaisesRegex(ValueError, "ثلاث مجموعات مستقلة"):
            run_complete_experiment(
                raw_frame=raw,
                label_column="gesture_label",
                channel_columns=["ch_01", "ch_02"],
                boundary_columns=["recording_id", "source_file"],
                group_candidates=["recording_id", "source_file"],
                sampling_rate_hz=1000,
            )

    def test_rejects_single_class_dataset(self):
        raw = make_grouped_emg(subjects=3, recordings_per_class=1)
        raw = raw.loc[raw["gesture_label"] == "Resting"].copy()
        with self.assertRaisesRegex(ValueError, "فئتين حقيقيتين"):
            run_complete_experiment(
                raw_frame=raw,
                label_column="gesture_label",
                channel_columns=["ch_01"],
                boundary_columns=["subject_id", "recording_id"],
                group_candidates=["subject_id", "recording_id"],
                sampling_rate_hz=1000,
            )

    def test_uses_requested_split_proportions_and_manual_model_parameters(self):
        raw = make_grouped_emg(subjects=3, recordings_per_class=1)
        result = run_complete_experiment(
            raw_frame=raw,
            label_column="gesture_label",
            channel_columns=["ch_01", "ch_02"],
            boundary_columns=["subject_id", "recording_id"],
            group_candidates=["subject_id", "recording_id"],
            sampling_rate_hz=1000,
            test_size=0.25,
            validation_size=0.15,
            auto_tune=False,
            knn_k=3,
            pnn_sigma=0.5,
            pnn_prior="حسب تكرار الفئة",
        )
        self.assertAlmostEqual(result["experiment_design"]["test_size"], 0.25)
        self.assertAlmostEqual(result["experiment_design"]["validation_size"], 0.15)
        self.assertEqual(result["experiment"]["parameters"]["knn_k"], 3)
        self.assertEqual(result["experiment"]["parameters"]["pnn_sigma"], 0.5)
        self.assertEqual(result["experiment"]["parameters"]["pnn_prior"], "حسب تكرار الفئة")
        self.assertFalse(result["experiment"]["parameters"]["auto_tune"])


if __name__ == "__main__":
    unittest.main()
