import unittest

import numpy as np

from scipy.io import savemat

from data_io import load_mat_variables, aligned_vector_variables
from gesture_labels import infer_recording_gesture


class AutomaticGestureLabelTests(unittest.TestCase):
    def test_explicit_gesture_in_filename_overrides_non_gesture_tokens(self):
        label, source = infer_recording_gesture("P1_G1_Resting_R01.mat", "emg")
        self.assertEqual(label, "Resting")
        self.assertEqual(source, "اسم الملف")

    def test_known_signal_variable_name_can_identify_grasp_type(self):
        label, source = infer_recording_gesture("male_day_1.mat", "cyl_ch1")
        self.assertEqual(label, "Cylindrical grasp")
        self.assertEqual(source, "اسم متغير الإشارة")

    def test_demographic_and_day_tokens_are_not_mistaken_for_gestures(self):
        label, source = infer_recording_gesture("male_day_1.mat", "emg")
        self.assertIsNone(label)
        self.assertEqual(source, "غير محدد")

    def test_explicit_gesture_code_is_preserved_without_guessing_semantics(self):
        label, source = infer_recording_gesture("P2_Gesture_4_R02.mat", "emg")
        self.assertEqual(label, "Gesture G4")
        self.assertEqual(source, "اسم الملف")

    def test_conflicting_gesture_tokens_in_filename_are_not_guessed(self):
        label, source = infer_recording_gesture("fist_resting_recording.mat", "emg")
        self.assertIsNone(label)
        self.assertEqual(source, "غير محدد")

    def test_scalar_gesture_metadata_in_mat_is_used(self):
        label, source = infer_recording_gesture(
            "male_day_1.mat", "emg", {"gesture_name": np.array(["Pinch"])}
        )
        self.assertEqual(label, "Pinch")
        self.assertEqual(source, "متغير فئة مفرد داخل MAT")

    def test_numeric_gesture_id_in_mat_is_preserved_as_a_code(self):
        label, source = infer_recording_gesture(
            "male_day_1.mat", "emg", {"gesture_id": np.array([[3]])}
        )
        self.assertEqual(label, "Gesture 3")
        self.assertEqual(source, "متغير فئة مفرد داخل MAT")

    def test_mat_string_vector_is_detectable_as_sample_level_label(self):
        buffer = __import__("io").BytesIO()
        labels = np.array(["Resting"] * 10 + ["Fist"] * 10, dtype="U12")
        savemat(buffer, {
            "emg": np.ones((20, 4)),
            "gesture_label": labels.reshape(-1, 1),
        })
        variables = load_mat_variables(buffer.getvalue())
        self.assertIn("gesture_label", aligned_vector_variables(variables, 20))


if __name__ == "__main__":
    unittest.main()
