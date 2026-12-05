import unittest

import numpy as np
import pandas as pd

from complete_workflow import run_complete_experiment


class CompleteExperimentWorkflowTests(unittest.TestCase):
    def make_raw(self, subjects=3, recordings_per_class=1, samples=400):
        rows = []
        rng = np.random.default_rng(20261205)
        for subject_index in range(subjects):
            subject = f"S{subject_index + 1}"
            subject_shift = subject_index * 0.02
            for label_index, label in enumerate(("Resting", "Fist")):
                for recording in range(recordings_per_class):
                    recording_id = f"{subject}_{label}_R{recording + 1}"
                    time = np.arange(samples) / 1000.0
                    frequency = 25.0 + label_index * 30.0
                    amplitude = 0.2 if label_index == 0 else 1.4
                    signal_a = (
                        amplitude * np.sin(2 * np.pi * frequency * time)
                        + subject_shift
                        + rng.normal(0, 0.025, samples)
                    )
                    signal_b = (
                        amplitude * np.cos(2 * np.pi * (frequency + 5) * time)
                        + rng.normal(0, 0.025, samples)
                    )
                    for sample in range(samples):
                        rows.append({
                            "subject_id": subject,
                            "recording_id": recording_id,
                            "gesture_label": label,
                            "sample_index": sample,
                            "ch_01": signal_a[sample],
                            "ch_02": signal_b[sample],
                        })
        return pd.DataFrame(rows)

    def test_runs_end_to_end_and_keeps_subjects_disjoint(self):
        raw = self.make_raw()
        result = run_complete_experiment(
            raw,
            "gesture_label",
            ["ch_01", "ch_02"],
            boundary_columns=["subject_id", "recording_id"],
            group_candidates=["subject_id", "recording_id"],
            dataset_info={"name": "synthetic fixture", "kind": "test fixture"},
            sampling_rate_hz=1000.0,
        )
        self.assertEqual(result["experiment_design"]["strategy"], "group")
        self.assertEqual(result["split_groups"], ["subject_id"])
        self.assertEqual(result["preprocessing"]["bandpass_hz"], [20.0, 450.0])
        self.assertIsNone(result["preprocessing"]["notch_hz"])
        self.assertEqual(result["preprocessing"]["window_samples"], 200)
        self.assertEqual(result["preprocessing"]["overlap_percent"], 50)
        self.assertGreater(len(result["features"]), 0)
        self.assertEqual(set(result["experiment"]["test_metrics"]), {"KNN", "PNN"})
        self.assertEqual(
            set(result["train"]["subject_id"]).intersection(result["validation"]["subject_id"]),
            set(),
        )
        self.assertEqual(
            set(result["train"]["subject_id"]).intersection(result["test"]["subject_id"]),
            set(),
        )
        self.assertEqual(
            set(result["validation"]["subject_id"]).intersection(result["test"]["subject_id"]),
            set(),
        )
        self.assertEqual(
            set(result["dataset"]["classes"]),
            {"Resting", "Fist"},
        )
        self.assertEqual(
            set(result["split_class_counts"]["test"]),
            {"Resting", "Fist"},
        )

    def test_blocks_grouped_data_with_too_few_independent_recordings(self):
        raw = self.make_raw(subjects=1, recordings_per_class=1)
        with self.assertRaisesRegex(ValueError, "تعذر إعداد تقسيم مستقل صالح"):
            run_complete_experiment(
                raw,
                "gesture_label",
                ["ch_01", "ch_02"],
                boundary_columns=["recording_id"],
                group_candidates=["recording_id"],
                sampling_rate_hz=1000.0,
            )

    def test_blocks_single_class_dataset(self):
        raw = self.make_raw()
        raw = raw.loc[raw["gesture_label"] == "Resting"].copy()
        with self.assertRaisesRegex(ValueError, "فئتين حقيقيتين"):
            run_complete_experiment(
                raw,
                "gesture_label",
                ["ch_01", "ch_02"],
                boundary_columns=["subject_id", "recording_id"],
                group_candidates=["subject_id", "recording_id"],
                sampling_rate_hz=1000.0,
            )

    def test_unknown_sampling_rate_does_not_apply_filters_or_invent_seconds(self):
        raw = self.make_raw()
        result = run_complete_experiment(
            raw,
            "gesture_label",
            ["ch_01", "ch_02"],
            boundary_columns=["subject_id", "recording_id"],
            group_candidates=["subject_id", "recording_id"],
            sampling_rate_hz=None,
        )
        self.assertIsNone(result["preprocessing"]["sampling_rate_hz"])
        self.assertIsNone(result["preprocessing"]["bandpass_hz"])
        self.assertIsNone(result["preprocessing"]["window_duration_ms"])
        self.assertTrue(any("تردد أخذ العينات غير متوفر" in note for note in result["processing_notes"]))


if __name__ == "__main__":
    unittest.main()
