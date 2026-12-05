import io
import unittest

import numpy as np
from scipy.io import savemat

from data_io import (
    load_mat_variables,
    detect_paired_gesture_channel_matrices,
    build_paired_gesture_mat_frame,
)


class PairedGestureMatImportTests(unittest.TestCase):
    def make_variables(self):
        variables = {}
        rng = np.random.default_rng(42)
        for gesture_index, gesture in enumerate(("cyl", "hook", "lat")):
            variables[f"{gesture}_ch1"] = rng.normal(
                loc=gesture_index, scale=0.1, size=(3, 64)
            )
            variables[f"{gesture}_ch2"] = rng.normal(
                loc=gesture_index + 0.1, scale=0.1, size=(3, 64)
            )
        return variables

    def test_detects_paired_gesture_matrices(self):
        info = detect_paired_gesture_channel_matrices(self.make_variables())
        self.assertEqual(info["gesture_codes"], ["cyl", "hook", "lat"])
        self.assertEqual(info["shape"], (3, 64))
        self.assertEqual(info["repetitions_per_gesture"], 3)
        self.assertEqual(info["samples_per_repetition"], 64)

    def test_builds_sample_level_gesture_labels_and_recording_boundaries(self):
        frame, channels, info = build_paired_gesture_mat_frame(
            self.make_variables(), "participant_01", "participant_01.mat"
        )
        self.assertEqual(channels, ["ch_01", "ch_02"])
        self.assertEqual(len(frame), 3 * 3 * 64)
        self.assertEqual(frame["gesture_label"].nunique(), 3)
        self.assertEqual(frame["recording_id"].nunique(), 9)
        self.assertEqual(frame["subject_id"].nunique(), 1)
        self.assertEqual(frame.groupby("recording_id")["sample_index"].count().unique().tolist(), [64])
        self.assertEqual(info["sampling_rate_hz"], None)
        self.assertEqual(
            frame.groupby("gesture_code")["recording_id"].nunique().to_dict(),
            {"cyl": 3, "hook": 3, "lat": 3},
        )

    def test_round_trip_mat_file_uses_variable_prefix_as_label(self):
        buffer = io.BytesIO()
        savemat(buffer, self.make_variables())
        variables = load_mat_variables(buffer.getvalue())
        frame, _, _ = build_paired_gesture_mat_frame(
            variables, "female_1", "female_1.mat"
        )
        labels = frame.groupby("gesture_code")["gesture_label"].first().to_dict()
        self.assertEqual(labels, {
            "cyl": "Cylindrical",
            "hook": "Hook",
            "lat": "Lateral",
        })

    def test_incomplete_channel_pair_is_rejected(self):
        variables = self.make_variables()
        del variables["hook_ch2"]
        with self.assertRaisesRegex(ValueError, "تفتقد أزواج القنوات"):
            detect_paired_gesture_channel_matrices(variables)

    def test_mismatched_matrix_dimensions_are_rejected(self):
        variables = self.make_variables()
        variables["hook_ch2"] = np.ones((3, 63))
        with self.assertRaisesRegex(ValueError, "أبعاد مصفوفات الحركات"):
            detect_paired_gesture_channel_matrices(variables)

    def test_nonfinite_values_are_rejected(self):
        variables = self.make_variables()
        variables["cyl_ch1"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "قيم"):
            detect_paired_gesture_channel_matrices(variables)

    def test_general_mat_without_paired_gesture_variables_is_not_misclassified(self):
        variables = {
            "emg": np.ones((300, 2)),
            "stimulus": np.ones((300, 1)),
        }
        self.assertIsNone(detect_paired_gesture_channel_matrices(variables))


if __name__ == "__main__":
    unittest.main()
