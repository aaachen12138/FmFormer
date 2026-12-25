"""Run with python -m unittest discover -s code -v (no torch or real videos)."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fmformer_splits import (apply_custom_split, furnace_rows, read_splits,
                             resolve_split_dir, split_config_fields,
                             validate_splits)
from make_day_split import generate


NAMES = ["SaveToAvi-4-19-21_40_52-6002.mat", "SaveToAvi-4-20-1_13_52-6002.mat",
         "SaveToAvi-5-10-21_30_52-6001.mat"]


class DaySplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "pixel-level"
        self.out = Path(tmp.name) / "splits" / "day_test_4-20"
        for sub in ("videos", "timestamps", "currents"):
            (self.data / sub).mkdir(parents=True)
        for name in NAMES:
            self.video(name)
        self.params = dict(data=self.data, train_days=["04-19", "5-10"],
                           test_days=["04-20"], out=self.out)

    def video(self, name, n=180):
        (self.data / "videos" / name).touch()
        csv_name = Path(name).with_suffix(".csv")
        (self.data / "timestamps" / csv_name).write_bytes(
            b"\xef\xbb\xbftime\n" + b"12:00:00\n" * n)
        (self.data / "currents" / csv_name).write_bytes(
            b"time,a,b,c\n" + b"12:00:00,1,2,3\n" * 2)

    def generate(self, **kwargs):
        return generate(**{**self.params, **kwargs})

    def dataset(self):
        return SimpleNamespace(prefix=self.data, fmf_files={"videos": NAMES},
                               frame_split=[[1], [2], [3]], lens=[1, 1, 1],
                               videos=[range(180)] * 3, labels=[range(180)] * 3,
                               video_times=[range(180)] * 3, num_frames=10, sampling_rate=18)

    def test_design_counts_and_hashes(self):
        original = {}
        for mode, starts, ends in [
                ("train", [0, 0, 0], [20826, 73437, 120658]),
                ("test", [20826, 73437, 120658], [31826, 89937, 148158])]:
            path = self.data / f"{mode}.json"
            original[path] = json.dumps({k: list(range(i, j))
                                         for k, i, j in zip(NAMES, starts, ends)}).encode()
            path.write_bytes(original[path])
        for name, n in zip(NAMES, (31826, 89937, 148158)):
            self.video(name, n)
        self.generate()
        meta = json.loads((self.out / "split_meta.json").read_bytes())
        here = Path(__file__).resolve().parent
        expected = next(
            p for p in (here / "data" / "day_test_4-20.expected.json",
                        here.parent / "data" / "day_test_4-20.expected.json")
            if p.is_file()
        )
        for key, value in json.loads(expected.read_bytes()).items():
            self.assertEqual(meta[key], value)
        a, b, hashes = read_splits(self.out, NAMES)
        self.assertEqual(list(map(len, a)), [31826, 0, 148158])
        self.assertEqual(b, [[], list(range(89937)), []])
        for mode in ("train", "test"):
            key = f"{mode}_sha256"
            self.assertEqual(hashes[key], meta[key])
            self.assertEqual(meta[key], hashlib.sha256((self.out / f"{mode}.json").read_bytes()).hexdigest())
        for path, raw in original.items():
            self.assertEqual(path.read_bytes(), raw)

    def test_command_line(self):
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("make_day_split.py")),
               "--data", str(self.data), "--train-days", "4-19", "05-10",
               "--test-days", "4-20", "--out", str(self.out)]
        result = subprocess.run(cmd, capture_output=True, check=True)
        self.assertIn(b"train=360, test=180", result.stdout)
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
        subprocess.run(cmd + ["--force"], capture_output=True, check=True)
        train, test, _ = read_splits(self.out, [NAMES[1], NAMES[0], NAMES[2]])
        self.assertEqual(test[0], list(range(180)))
        self.assertEqual(train[0], [])

    def test_dates_and_unassigned(self):
        for days in [["4-20"], ["04-19", "12-1"], ["4-19"], [], ["13-12"]]:
            with self.subTest(days=days), self.assertRaises(ValueError):
                self.generate(train_days=days)
        self.assertFalse(self.out.exists())
        self.generate(train_days=["4-19"], allow_unassigned=True)
        a, b, _ = read_splits(self.out, NAMES)
        self.assertEqual((a[2], b[2]), ([], []))

    def test_same_day_and_bad_filename(self):
        self.video("SaveToAvi-04-20-1_13_52-9000.mat")
        self.assertEqual(self.generate()["total_test"], 360)
        self.video("SaveToAvi-4-20-copy.mat")
        with self.assertRaises(ValueError):
            self.generate(force=True)

    def test_output_protection(self):
        with self.assertRaises(ValueError):
            self.generate(out=self.data / "videos" / "..", force=True)
        self.generate()
        with self.assertRaises(FileExistsError):
            self.generate()
        (self.out / "train.json").write_bytes(b"{}")
        self.generate(force=True)
        read_splits(self.out, NAMES)

    def test_bad_csv_before_writing(self):
        self.generate()
        before = {p: p.read_bytes() for p in self.out.iterdir()}
        path = self.data / "timestamps" / Path(NAMES[1]).with_suffix(".csv")
        for content in [b"time\n", b"wrong\n12:00:00\n", b"time\n\n", b"time\n13:00:00\n"]:
            path.write_bytes(content)
            with self.assertRaises(ValueError):
                self.generate(force=True)
        self.assertEqual(before, {p: p.read_bytes() for p in self.out.iterdir()})

    def test_current_pair_first_timestamp(self):
        path = self.data / "currents" / Path(NAMES[0]).with_suffix(".csv")
        for raw in [b"time\n12:00:00\n", b"time\n11:00:00\n12:00:00\n"]:
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                self.generate()

    def test_invalid_original_splits(self):
        train = self.data / "train.json"
        test = self.data / "test.json"
        test.write_text(json.dumps(dict.fromkeys(NAMES, [179])))
        with self.assertRaises(FileNotFoundError):
            self.generate()
        for invalid in [[True], [0.0], [0, 0], [179], [-1], [180], [1]]:
            train.write_text(json.dumps(dict.fromkeys(NAMES, invalid)))
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.generate()
        for raw in ['{}', '{"a": [], "a": []}']:
            train.write_text(raw)
            with self.assertRaises(ValueError):
                self.generate()
        self.assertFalse(self.out.exists())

    def test_threshold_on_each_side(self):
        for key in ("train_threshold", "test_threshold"):
            for n, part in [(179, list(range(179))), (181, [0] + list(range(2, 181)))]:
                sides = ([[0], []], [[], part])
                if key == "train_threshold":
                    sides = sides[::-1]
                with self.assertRaisesRegex(ValueError, "早期帧"):
                    validate_splits(NAMES[:2], [1, n], *sides, **{key: 179})
                validate_splits(NAMES[:2], [1, n], *sides)

    def test_default_and_missing_explicit_root(self):
        ds = self.dataset()
        self.assertEqual(apply_custom_split(ds, None, None, repo_train=True, repo_test=False), {})
        self.assertEqual(ds.lens, [1, 1, 1])
        self.generate()
        with self.assertRaises(FileNotFoundError):
            resolve_split_dir(self.out, self.data)
        with self.assertRaises(ValueError):
            validate_splits(NAMES, [180]*3, [[1], [], []], [[], [2], []],
                            require_exact_counts=(214921, 55000))
        with self.assertRaises(ValueError):
            validate_splits(NAMES, [180]*3, [[1], [], []], [[], [], []])

    def test_native_datasets_and_metadata(self):
        self.generate()
        train = self.dataset()
        test = copy.copy(train)
        config = apply_custom_split(train, test, self.out, repo_train=True, repo_test=True)
        self.assertEqual(set(config), {"split_dir", "train_sha256", "test_sha256"})
        self.assertEqual(train.lens, [180, 0, 180])
        self.assertEqual(test.lens, [0, 180, 0])
        self.assertIs(train.videos, test.videos)
        self.assertEqual(apply_custom_split(None, test, self.out, repo_train=False, repo_test=True),
                         config)
        with (self.out / "test.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            read_splits(self.out, NAMES)

    def test_furnace_rows(self):
        rows = list(range(5))
        self.assertEqual(list(furnace_rows(NAMES, [0, 5, 0], rows)), [(NAMES[1], rows)])
        self.assertEqual(list(furnace_rows(NAMES, [2, 0, 3], rows)),
                         [(NAMES[0], [0, 1]), (NAMES[2], [2, 3, 4])])
        with self.assertRaises(ValueError):
            list(furnace_rows(NAMES, [0, 5, 0], rows[:-1]))

    def test_split_config_fields_default_and_custom(self):
        root, extra = split_config_fields(self.data, None)
        self.assertEqual(root, self.data)
        self.assertEqual(extra, {})
        self.generate()
        root, extra = split_config_fields(self.data, self.out)
        self.assertEqual(root, self.out.resolve())
        self.assertEqual(set(extra), {"split_dir", "train_sha256", "test_sha256"})
        self.assertEqual(extra["split_dir"], str(self.out.resolve()))
        with (self.out / "test.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            split_config_fields(self.data, self.out)
        with self.assertRaises(FileNotFoundError):
            split_config_fields(self.data, self.data / "missing_split")


if __name__ == "__main__":
    unittest.main()
