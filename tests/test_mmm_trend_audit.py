"""Unit tests for MMM-TREND audit helpers."""
import tempfile
import unittest
from pathlib import Path

from scripts.audit_mmm_trend import (
    canonical_id,
    clean_id,
    find_matches,
    select_record_image,
)


def build_index(paths):
    from collections import defaultdict
    index = defaultdict(list)
    for path in paths:
        index[path.name.casefold()].append(path)
        index[path.stem.casefold()].append(path)
    return index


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

    def test_find_matches_prefers_exact_filename_over_same_stem_other_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            jpg = Path(tmp) / "photo_01.jpg"
            png = Path(tmp) / "photo_01.png"
            jpg.write_bytes(b"jpg")
            png.write_bytes(b"png")
            index = build_index([jpg, png])
            self.assertEqual(find_matches("photo_01.jpg", index), [jpg])

    def test_find_matches_reports_stem_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "photo_01.jpg"
            image.write_bytes(b"jpg")
            index = build_index([image])
            self.assertEqual(find_matches("photo_01", index), [image])

    def test_select_record_image_uses_official_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.jpg"
            blip = Path(tmp) / "blip.jpg"
            candidate = Path(tmp) / "candidate.jpg"
            for path in (clip, blip, candidate):
                path.write_bytes(b"image")
            row = {
                "Best Match Image (CLIP)": "clip.jpg",
                "Best Match Image (BLIP)": "blip.jpg",
                "Image 1 ID": "candidate.jpg",
            }
            selected = select_record_image(row, build_index([clip, blip, candidate]))
            self.assertEqual(selected["source_column"], "Best Match Image (CLIP)")
            self.assertEqual(selected["image_path"], str(clip.resolve()))
            self.assertFalse(selected["ambiguous"])

    def test_select_record_image_falls_back_to_blip_then_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            blip = Path(tmp) / "blip.jpg"
            candidate = Path(tmp) / "candidate.jpg"
            blip.write_bytes(b"image")
            candidate.write_bytes(b"image")
            index = build_index([blip, candidate])
            row = {
                "Best Match Image (CLIP)": "missing-clip.jpg",
                "Best Match Image (BLIP)": "blip.jpg",
                "Image 1 ID": "candidate.jpg",
            }
            selected = select_record_image(row, index)
            self.assertEqual(selected["source_column"], "Best Match Image (BLIP)")
            row["Best Match Image (BLIP)"] = "missing-blip.jpg"
            selected = select_record_image(row, index)
            self.assertEqual(selected["source_column"], "Image 1 ID")


    def test_end_to_end_audit_writes_record_manifest_and_coverage(self):
        import json
        from unittest.mock import patch

        import pandas as pd
        from PIL import Image

        from scripts.audit_mmm_trend import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "complete_dataset_v1.2.xlsx"
            image_dir = root / "images"
            output_dir = root / "reports"
            image_dir.mkdir()

            for name in ("clip.jpg", "blip.jpg", "candidate.jpg"):
                Image.new("RGB", (8, 8), color=(20, 40, 60)).save(image_dir / name)

            rows = [
                {
                    "File": "record_1.txt", "Title": "First claim", "Language": "English",
                    "Authenticity": "Real", "dates": "01/01/2024",
                    "Best Match Image (CLIP)": "clip.jpg", "Best Match Image (BLIP)": "blip.jpg",
                    "Image 1 ID": "candidate.jpg",
                },
                {
                    "File": "record_2.txt", "Title": "Second claim", "Language": "Bengali",
                    "Authenticity": "Fake", "dates": "02/01/2024",
                    "Best Match Image (CLIP)": "missing_clip.jpg", "Best Match Image (BLIP)": "blip.jpg",
                    "Image 1 ID": "candidate.jpg",
                },
                {
                    "File": "record_3.txt", "Title": "Third claim", "Language": "Hindi",
                    "Authenticity": "Real", "dates": "03/01/2024",
                    "Best Match Image (CLIP)": "missing_clip.jpg", "Best Match Image (BLIP)": "missing_blip.jpg",
                    "Image 1 ID": "candidate.jpg",
                },
                {
                    "File": "record_4.txt", "Title": "Fourth claim", "Language": "Hindi",
                    "Authenticity": "Fake", "dates": "04/01/2024",
                },
            ]
            frame = pd.DataFrame(rows)
            for column in [f"Image {i} ID" for i in range(1, 11)]:
                if column not in frame:
                    frame[column] = None
            with pd.ExcelWriter(metadata, engine="openpyxl") as writer:
                frame.to_excel(writer, sheet_name="Complete-Dataset", index=False)

            argv = [
                "audit_mmm_trend.py", "--metadata", str(metadata),
                "--images-dir", str(image_dir), "--output-dir", str(output_dir),
                "--verify-images",
            ]
            with patch("sys.argv", argv):
                self.assertEqual(main(), 0)

            report = json.loads((output_dir / "mmm_trend_audit.json").read_text(encoding="utf-8"))
            manifest = pd.read_csv(output_dir / "mmm_trend_selected_image_manifest.csv", keep_default_na=False)

            self.assertEqual(report["records"], 4)
            self.assertEqual(report["images"]["selected_image_records"], 3)
            self.assertAlmostEqual(report["images"]["selected_image_coverage_rate"], 0.75)
            self.assertEqual(report["image_integrity"]["corrupt_count"], 0)
            self.assertEqual(report["images"]["selection_source_counts"]["Best Match Image (CLIP)"], 1)
            self.assertEqual(report["images"]["selection_source_counts"]["Best Match Image (BLIP)"], 1)
            self.assertEqual(report["images"]["selection_source_counts"]["Image 1 ID"], 1)
            self.assertEqual(manifest.loc[0, "selected_image_id"], "clip.jpg")
            self.assertEqual(manifest.loc[1, "selected_image_id"], "blip.jpg")
            self.assertEqual(manifest.loc[2, "selected_image_id"], "candidate.jpg")
            self.assertEqual(manifest.loc[3, "selected_image_id"], "")


    def test_ambiguous_stem_is_not_silently_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            jpg = Path(tmp) / "photo_01.jpg"
            png = Path(tmp) / "photo_01.png"
            jpg.write_bytes(b"jpg")
            png.write_bytes(b"png")
            selected = select_record_image(
                {"Best Match Image (CLIP)": "photo_01"},
                build_index([jpg, png]),
            )
            self.assertTrue(selected["ambiguous"])
            self.assertIsNone(selected["image_path"])


if __name__ == "__main__":
    unittest.main()
