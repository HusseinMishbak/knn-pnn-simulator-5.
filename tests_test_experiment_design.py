import unittest

import pandas as pd

from experiment_design import recommend_experiment_design


class AutomaticExperimentDesignTests(unittest.TestCase):
    def make_frame(self, subjects=3, recordings_per_class=2, windows=8):
        rows = []
        for subject_index in range(subjects):
            subject = f"S{subject_index + 1}"
            for label in ("Resting", "Fist"):
                for recording in range(recordings_per_class):
                    recording_id = f"{subject}_{label}_R{recording + 1}"
                    for window in range(windows):
                        rows.append({
                            "subject_id": subject,
                            "recording_id": recording_id,
                            "gesture_label": label,
                            "f1": float(window),
                            "f2": float(window + subject_index),
                        })
        return pd.DataFrame(rows)

    def test_prefers_subject_independent_split_when_all_classes_cover_three_subjects(self):
        frame = self.make_frame(subjects=3, recordings_per_class=2)
        result = recommend_experiment_design(
            frame, "gesture_label",
            group_candidates=["recording_id", "subject_id"],
            seed=17,
        )
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["strategy"], "group")
        self.assertEqual(result["split_groups"], ["subject_id"])
        self.assertEqual(result["min_groups_per_class"], 3)
        self.assertEqual(result["test_size"], 0.20)
        self.assertEqual(result["validation_size"], 0.20)
        self.assertEqual(result["seed"], 17)

    def test_subject_split_takes_priority_over_feasible_recording_split(self):
        frame = self.make_frame(subjects=3, recordings_per_class=2)
        result = recommend_experiment_design(
            frame, "gesture_label",
            group_candidates=["recording_id", "subject_id"],
            preferred_groups=["recording_id"],
        )
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["split_groups"], ["subject_id"])

    def test_accepts_recording_split_when_classes_span_three_recordings(self):
        frame = self.make_frame(subjects=1, recordings_per_class=3)
        result = recommend_experiment_design(
            frame, "gesture_label",
            group_candidates=["recording_id"],
        )
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["strategy"], "group")
        self.assertEqual(result["split_groups"], ["recording_id"])
        self.assertEqual(result["min_groups_per_class"], 3)

    def test_blocks_automatic_group_split_when_each_class_exists_in_one_file(self):
        frame = pd.DataFrame({
            "source_file": ["rest.mat"] * 20 + ["fist.mat"] * 20,
            "gesture_label": ["Resting"] * 20 + ["Fist"] * 20,
            "f1": list(range(40)),
        })
        result = recommend_experiment_design(
            frame, "gesture_label",
            group_candidates=["source_file"],
        )
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["strategy"], "unavailable")
        self.assertEqual(result["min_groups_per_class"], 1)

    def test_warns_when_only_row_level_stratification_is_available(self):
        frame = pd.DataFrame({
            "gesture_label": ["Resting"] * 30 + ["Fist"] * 30,
            "f1": list(range(60)),
        })
        result = recommend_experiment_design(frame, "gesture_label")
        self.assertEqual(result["status"], "ready_with_warning")
        self.assertEqual(result["strategy"], "stratified_rows")
        self.assertEqual(result["split_groups"], [])

    def test_blocks_one_class_dataset(self):
        frame = pd.DataFrame({
            "gesture_label": ["Resting"] * 40,
            "f1": list(range(40)),
        })
        result = recommend_experiment_design(frame, "gesture_label")
        self.assertEqual(result["status"], "blocked")
        self.assertIn("فئتين", result["message"])


if __name__ == "__main__":
    unittest.main()
