import unittest
import numpy as np
import pandas as pd
from core import synthetic_data, pnn_predict, extract_features, split_data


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

    def test_group_split_no_subject_overlap(self):
        df = synthetic_data(600, 3, .7, 9)
        tr, va, te = split_data(df, ["MAV_demo", "RMS_demo", "WL_demo"], "label",
                                ["subject_id"], .2, .2, 9)
        self.assertFalse(set(tr.subject_id) & set(va.subject_id))
        self.assertFalse(set(tr.subject_id) & set(te.subject_id))
        self.assertFalse(set(va.subject_id) & set(te.subject_id))
        self.assertEqual(set(tr.label), set(va.label))
        self.assertEqual(set(tr.label), set(te.label))

    def test_row_split_retains_all_rows(self):
        df = synthetic_data(300, 3, .8, 4)
        tr, va, te = split_data(df, ["MAV_demo", "RMS_demo", "WL_demo"], "label",
                                test_size=.2, validation_size=.2, seed=4)
        self.assertEqual(len(tr)+len(va)+len(te), len(df))


if __name__ == "__main__":
    unittest.main()
