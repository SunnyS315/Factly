"""Unit tests for MMM-TREND audit helpers."""
import tempfile
import unittest
from pathlib import Path

from scripts.audit_mmm_trend import canonical_id, clean_id, find_matches


class TestImageIdHelpers(unittest.TestCase):
    def test_clean_id_handles_missing_values(self):
        self.assertIsNone(clean_id(None))
        self.assertIsNone(clean_id(""))
        self.assertIsNone(clean_id("  "))
        self.assertIsNone(clean_id(float("nan")))

    def test_clean_id_normalises_numeric_and_windows_path_values(self):
        self.assertEqual(clean_id(125.0), "125")
        self.assertEqual(clean_id(r"C:\download\images\photo_01.jpg"), "photo_01.jpg")

    def test_canonical_id_ignores_extension_and_case(self):
        self.assertEqual(canonical_id("Photo_01.JPG"), "photo_01")

    def test_find_matches_deduplicates_filename_and_stem_index_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "photo_01.jpg"
            image.write_bytes(b"test-image-placeholder")
            index = {
                "photo_01.jpg": [image],
                "photo_01": [image],
            }
            self.assertEqual(find_matches("photo_01", index), [image])


if __name__ == "__main__":
    unittest.main()
