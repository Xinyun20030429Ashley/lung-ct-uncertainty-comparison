import csv
import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_clean_splits.py"
SPEC = importlib.util.spec_from_file_location("build_clean_splits", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class CleanSplitTests(unittest.TestCase):
    def test_infer_base_id_matches_dataset_conventions(self):
        self.assertEqual(MODULE.infer_base_id("000115 (4).png"), "000115")
        self.assertEqual(MODULE.infer_base_id("7 - Copy (2) - Copy.png"), "7")
        self.assertEqual(MODULE.infer_base_id("003828_02_01_174.png"), "003828_02_01")
        self.assertEqual(MODULE.infer_base_id("ad12.png"), "ad12")

    def test_end_to_end_deduplicates_and_materializes_disjoint_groups(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "source"
            output_dir = root / "clean"
            for class_index, class_name in enumerate(MODULE.CLASS_NAMES):
                for split in MODULE.SPLIT_NAMES:
                    (data_dir / split / class_name).mkdir(parents=True, exist_ok=True)

                # Nine independent filename groups per class.
                for group_index in range(9):
                    split = MODULE.SPLIT_NAMES[group_index % 3]
                    image = Image.new(
                        "RGB",
                        (20, 20),
                        color=(class_index * 40 + group_index, group_index * 10, 30),
                    )
                    image.save(data_dir / split / class_name / "scan{:02d}.png".format(group_index))

                # A distinct image sharing scan00's base ID across another split.
                Image.new("RGB", (20, 20), color=(200, class_index, 100)).save(
                    data_dir / "valid" / class_name / "scan00 (2).png"
                )

                # A byte-identical image under a different filename and split.
                shared = data_dir / "train" / class_name / "shared1.png"
                Image.new("RGB", (20, 20), color=(20, 220, class_index)).save(shared)
                shutil.copyfile(shared, data_dir / "test" / class_name / "other99.png")

            MODULE.main(
                [
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(output_dir),
                    "--seeds",
                    "1",
                    "2",
                    "--near-hamming-threshold",
                    "-1",
                ]
            )

            with (output_dir / "manifest.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2 * 4 * 12)

            for seed in ("1", "2"):
                seed_rows = [row for row in rows if row["seed"] == seed]
                exact_splits = {}
                scan_splits = {}
                for row in seed_rows:
                    if row["exact_duplicate_group"]:
                        exact_splits.setdefault(row["exact_duplicate_group"], set()).add(
                            row["new_split"]
                        )
                    scan_splits.setdefault(row["inferred_group_key"], set()).add(row["new_split"])
                self.assertTrue(all(len(splits) == 1 for splits in exact_splits.values()))
                self.assertTrue(all(len(splits) == 1 for splits in scan_splits.values()))

                links = list((output_dir / "seed_{}".format(seed)).glob("*/*/*"))
                self.assertEqual(len(links), 4 * 11)
                self.assertTrue(all(link.is_symlink() and link.exists() for link in links))


if __name__ == "__main__":
    unittest.main()
