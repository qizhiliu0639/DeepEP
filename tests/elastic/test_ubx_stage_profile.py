import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "ubx_stage_profile", Path(__file__).parents[2] / "deep_ep/utils/ubx_stage_profile.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class StageProfileTest(unittest.TestCase):
    def test_absent_and_nested_phases(self):
        records = [[[0, 0, 0, 0] for _ in range(12)] for _ in range(2)]
        records[0][8] = [1, 100, 1000, 1100]
        records[0][4] = [1, 30, 1020, 1050]
        records[1][7] = [2, 80, 10, 150]
        rows = MODULE.decode_stage_profile(records)
        self.assertFalse(rows[0]["valid"])
        self.assertIsNone(rows[0]["cycles"])
        self.assertEqual(rows[8]["cycles"], 100)
        self.assertEqual(rows[19]["cycles"], 80)
        self.assertNotIn("microseconds", rows[8])
        self.assertEqual(MODULE.decode_stage_profile(records, frequency_hz=1e9)[8]["microseconds"], .1)

    def test_bad_shape_and_frequency(self):
        with self.assertRaises(ValueError):
            MODULE.decode_stage_profile([[]])
        with self.assertRaises(ValueError):
            MODULE.decode_stage_profile([], frequency_hz=0)


if __name__ == "__main__":
    unittest.main()
