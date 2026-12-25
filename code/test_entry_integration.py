"""Integration tests for --split-dir support in train_fmformer, train_joint, and compare_fmformer.

Runs with stdlib unittest even on machines without torch/numpy by stubbing missing ML modules.
"""

import argparse
import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from make_day_split import generate

NAMES = [
    "SaveToAvi-4-19-21_40_52-6002.mat",
    "SaveToAvi-4-20-1_13_52-6002.mat",
    "SaveToAvi-5-10-21_30_52-6001.mat",
]


def _ensure_ml_stubs():
    """Install minimal torch/numpy stubs only if unavailable in the local environment."""
    try:
        import numpy  # noqa: F401
    except ImportError:
        np_mod = types.ModuleType("numpy")

        def _bincount(vals, minlength=0):
            size = max(minlength, (max(vals) + 1) if len(vals) else 0)
            out = [0] * size
            for v in vals:
                out[int(v)] += 1
            return out

        class _FakeArray(list):
            def __getitem__(self, item):
                res = super().__getitem__(item)
                return _FakeArray(res) if isinstance(item, slice) else res

            @property
            def ndim(self):
                return 2 if self and isinstance(self[0], (list, tuple)) else 1

            @property
            def T(self):
                return [_FakeArray(col) for col in zip(*self)]

            def __mul__(self, other):
                if isinstance(other, int):
                    return _FakeArray([x * other for x in self])
                return _FakeArray([a * b for a, b in zip(self, other)])

            def __rmul__(self, other):
                return self.__mul__(other)

            def __add__(self, other):
                return _FakeArray([a + b for a, b in zip(self, other)])

            def __eq__(self, other):
                return _FakeArray([a == b for a, b in zip(self, other)])

            def __and__(self, other):
                return _FakeArray([bool(a) and bool(b) for a, b in zip(self, other)])

            def __invert__(self):
                return _FakeArray([not bool(a) for a in self])

            def sum(self):
                return sum(self)

            def all(self):
                return all(self)

        np_mod.ndarray = _FakeArray
        np_mod.array = lambda xs, dtype=None: _FakeArray(xs)
        np_mod.bincount = _bincount
        np_mod.isin = lambda arr, allowed: _FakeArray([x in allowed for x in arr])
        np_mod.int64 = int
        np_mod.int32 = int
        np_mod.float32 = float
        sys.modules["numpy"] = np_mod

    try:
        import torch  # noqa: F401
    except ImportError:
        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")
        fn_mod = types.ModuleType("torch.nn.functional")
        utils_mod = types.ModuleType("torch.utils")
        data_mod = types.ModuleType("torch.utils.data")

        class _Module:
            pass

        class _Dataset:
            pass

        class _DataLoader:
            pass

        nn_mod.Module = _Module
        nn_mod.functional = fn_mod
        data_mod.Dataset = _Dataset
        data_mod.DataLoader = _DataLoader
        utils_mod.data = data_mod
        torch_mod.nn = nn_mod
        torch_mod.utils = utils_mod
        torch_mod.no_grad = lambda: (lambda f: f)
        torch_mod.__version__ = "2.7.1+stub"
        sys.modules["torch"] = torch_mod
        sys.modules["torch.nn"] = nn_mod
        sys.modules["torch.nn.functional"] = fn_mod
        sys.modules["torch.utils"] = utils_mod
        sys.modules["torch.utils.data"] = data_mod


_ensure_ml_stubs()


class _FakeViCuDataset:
    """Minimal stand-in for FMF.datasets.ViCuDataset that reads train/test JSONs like upstream."""

    def __init__(self, mode, prefix, num_frames=10, sampling_rate=18,
                 current_seconds=120, task="classification"):
        self.mode = mode
        self.prefix = prefix
        self.num_frames = num_frames
        self.sampling_rate = sampling_rate
        self.current_seconds = current_seconds
        self.task = task
        self.fmf_files = self.get_fmf_files(prefix)
        self.frame_split = self.get_frame_split(mode, prefix, self.fmf_files)
        n_frames = [
            len((Path(prefix) / "timestamps" / Path(f).with_suffix(".csv")).read_text(encoding="utf-8-sig").splitlines()) - 1
            for f in self.fmf_files["videos"]
        ]
        self.videos = [list(range(n)) for n in n_frames]
        self.labels = [_FakeMask(n) for n in n_frames]
        self.video_times = [["12:00:00"] * n for n in n_frames]
        self.lens = [len(fi) for fi in self.frame_split]

    def __len__(self):
        return sum(self.lens)

    @staticmethod
    def get_fmf_files(prefix):
        names = sorted(p.stem for p in Path(prefix, "videos").glob("*.mat"))
        return {
            k: [n + ext for n in names]
            for k, ext in (("videos", ".mat"), ("currents", ".csv"), ("timestamps", ".csv"))
        }

    @staticmethod
    def get_frame_split(mode, prefix, fmf_files):
        data = json.loads((Path(prefix) / f"{mode}.json").read_text(encoding="utf-8"))
        return [data[fur] for fur in fmf_files["videos"]]


class _FakeMask:
    def __init__(self, n):
        self.shape = (n, 64, 64)

    def __len__(self):
        return self.shape[0]


def _install_fake_fmf():
    fmf = types.ModuleType("FMF")
    ds_pkg = types.ModuleType("FMF.datasets")
    vicu_mod = types.ModuleType("FMF.datasets.ViCuDataset")
    vicu_mod.ViCuDataset = _FakeViCuDataset
    ds_pkg.ViCuDataset = vicu_mod
    fmf.datasets = ds_pkg
    saved = {k: sys.modules.get(k) for k in ("FMF", "FMF.datasets", "FMF.datasets.ViCuDataset")}
    sys.modules["FMF"] = fmf
    sys.modules["FMF.datasets"] = ds_pkg
    sys.modules["FMF.datasets.ViCuDataset"] = vicu_mod
    return saved


def _restore_modules(saved):
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


class TrainFmformerSplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "pixel-level"
        self.split = self.root / "splits" / "day_test_4-20"
        for sub in ("videos", "timestamps", "currents"):
            (self.data / sub).mkdir(parents=True)
        for name in NAMES:
            (self.data / "videos" / name).touch()
            csv_name = Path(name).with_suffix(".csv")
            (self.data / "timestamps" / csv_name).write_text("time\n" + "12:00:00\n" * 180, encoding="utf-8")
            (self.data / "currents" / csv_name).write_text("time,a,b,c\n" + "12:00:00,1,2,3\n" * 2, encoding="utf-8")
        # Default split: each furnace split 120 train / 60 test
        (self.data / "train.json").write_text(json.dumps({n: list(range(0, 120)) for n in NAMES}), encoding="utf-8")
        (self.data / "test.json").write_text(json.dumps({n: list(range(120, 180)) for n in NAMES}), encoding="utf-8")
        generate(self.data, ["4-19", "5-10"], ["4-20"], self.split)
        self._saved = _install_fake_fmf()
        self.addCleanup(_restore_modules, self._saved)

    def test_cls_default_config_matches_legacy_keys(self):
        import train_fmformer

        args = argparse.Namespace(seed=42, batch_size=16, official_test=False, split_dir=None, out=None)
        cfg = train_fmformer.build_config(self.data, args, {})
        legacy_keys = {"data", "seed", "batch_size", "effective_batch", "lr",
                       "weight_decay", "sampling_rate", "official_test"}
        self.assertEqual(set(cfg.keys()), legacy_keys)
        self.assertEqual(train_fmformer.resolve_out_dir(None, None, default_root=self.root),
                         (self.root / "runs/base_cls").resolve())

    def test_cls_custom_split_config_and_isolated_out(self):
        import train_fmformer
        from fmformer_splits import split_config_fields

        split_root, extra = split_config_fields(self.data, self.split)
        args = argparse.Namespace(seed=42, batch_size=16, official_test=False, split_dir=self.split, out=None)
        cfg = train_fmformer.build_config(self.data, args, extra)
        self.assertEqual(cfg["split_dir"], str(self.split.resolve()))
        self.assertIn("train_sha256", cfg)
        self.assertIn("test_sha256", cfg)
        self.assertEqual(train_fmformer.resolve_out_dir(None, split_root, default_root=self.root),
                         (self.root / "runs/base_cls_day_test_4-20").resolve())

    def test_cls_datasets_custom_split_and_official_test_check(self):
        import train_fmformer
        from fmformer_splits import split_config_fields

        _, extra = split_config_fields(self.data, self.split)
        train, test = train_fmformer.datasets(self.data, False, split_dir=self.split, expected_split_extra=extra)
        self.assertEqual(train.lens, [180, 0, 180])
        self.assertEqual(test.lens, [0, 180, 0])
        self.assertTrue(train.keep_target)
        self.assertTrue(test.keep_target)
        # Tampered expected_split_extra must raise
        bad_extra = dict(extra, test_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "划分"):
            train_fmformer.datasets(self.data, False, split_dir=self.split, expected_split_extra=bad_extra)
        # Sparse custom split with early frame (<179) allowed in fixed mode, rejected in official_test mode
        sparse = self.root / "splits" / "sparse"
        sparse.mkdir(parents=True)
        (sparse / "train.json").write_text(json.dumps({NAMES[0]: list(range(180)), NAMES[1]: [], NAMES[2]: []}), encoding="utf-8")
        (sparse / "test.json").write_text(json.dumps({NAMES[0]: [], NAMES[1]: [0, 179], NAMES[2]: []}), encoding="utf-8")
        train_fmformer.datasets(self.data, False, split_dir=sparse)
        with self.assertRaisesRegex(ValueError, "早期帧"):
            train_fmformer.datasets(self.data, True, split_dir=sparse)


class _FakeRows(list):
    """Minimal list-backed rows supporting slicing and .sum(0).tolist() like torch.Tensor."""

    def __getitem__(self, item):
        res = super().__getitem__(item)
        return _FakeRows(res) if isinstance(item, slice) else res

    def sum(self, axis=0):
        assert axis == 0
        # Each row is [[tn, fp, fn, tp], [bg, false_fg, missed_fg, fg]]
        cls_sum = [sum(r[0][i] for r in self) for i in range(4)]
        pix_sum = [sum(r[1][i] for r in self) for i in range(4)]

        class _Pair:
            def tolist(self):
                return [cls_sum, pix_sum]

        return _Pair()


class TrainJointSplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "pixel-level"
        self.split = self.root / "splits" / "day_test_4-20"
        for sub in ("videos", "timestamps", "currents"):
            (self.data / sub).mkdir(parents=True)
        for name in NAMES:
            (self.data / "videos" / name).touch()
            csv_name = Path(name).with_suffix(".csv")
            (self.data / "timestamps" / csv_name).write_text("time\n" + "12:00:00\n" * 180, encoding="utf-8")
            (self.data / "currents" / csv_name).write_text("time,a,b,c\n" + "12:00:00,1,2,3\n" * 2, encoding="utf-8")
        (self.data / "train.json").write_text(json.dumps({n: list(range(0, 120)) for n in NAMES}), encoding="utf-8")
        (self.data / "test.json").write_text(json.dumps({n: list(range(120, 180)) for n in NAMES}), encoding="utf-8")
        generate(self.data, ["4-19", "5-10"], ["4-20"], self.split)
        self._saved = _install_fake_fmf()
        self.addCleanup(_restore_modules, self._saved)

    def test_joint_default_config_matches_runs_joint_a01(self):
        import train_joint

        expected_keys = {
            "data", "seed", "epochs", "batch_size", "alpha", "lr", "weight_decay",
            "decay_after", "gamma", "frames", "sampling_rate", "current_seconds",
            "torch", "train_sha256", "test_sha256",
        }
        args = argparse.Namespace(seed=42, epochs=30, batch_size=64, alpha=0.1,
                                  split_dir=None, out=None, resume=False)
        cfg = train_joint.build_config(self.data, args, self.data, {}, "2.7.1+cu128")
        self.assertEqual(set(cfg.keys()), expected_keys)
        self.assertNotIn("split_dir", cfg)
        real_cfg_path = Path(__file__).resolve().parent / "runs" / "joint_a01" / "config.json"
        if real_cfg_path.is_file():
            legacy = json.loads(real_cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(set(cfg.keys()), set(legacy.keys()))
            for k in expected_keys:
                self.assertIs(type(cfg[k]), type(legacy[k]), k)
        alpha, out = train_joint.run_settings(args, root=self.root)
        self.assertEqual(alpha, 0.1)
        self.assertEqual(out, (self.root / "runs/joint_a01").resolve())

    def test_joint_custom_split_out_isolation_and_resume_matrix(self):
        import train_joint
        from fmformer_splits import split_config_fields

        # Put an existing default last.pt in runs/joint_a01 to ensure custom resume never picks it
        old_dir = self.root / "runs" / "joint_a01"
        old_dir.mkdir(parents=True)
        (old_dir / "last.pt").write_bytes(b"old")

        args_custom = argparse.Namespace(seed=42, epochs=30, batch_size=64, alpha=0.1,
                                         split_dir=self.split, out=None, resume=True)
        _, out_custom = train_joint.run_settings(args_custom, root=self.root)
        self.assertEqual(out_custom, (self.root / "runs/joint_a01_day_test_4-20").resolve())

        args_default = argparse.Namespace(seed=42, epochs=30, batch_size=64, alpha=0.1,
                                          split_dir=None, out=None, resume=False)
        cfg_default = train_joint.build_config(self.data, args_default, self.data, {}, "2.7.1")
        split_root, extra = split_config_fields(self.data, self.split)
        cfg_custom = train_joint.build_config(self.data, args_custom, split_root, extra, "2.7.1")
        cfg_custom_same = train_joint.build_config(self.data, args_custom, split_root, extra, "2.7.1")

        # 6-case resume matrix
        self.assertEqual(cfg_default, train_joint.build_config(self.data, args_default, self.data, {}, "2.7.1"))
        self.assertNotEqual(cfg_default, cfg_custom)
        self.assertEqual(cfg_custom, cfg_custom_same)
        # Moved split directory path -> mismatch
        moved = self.root / "splits" / "moved_day_test_4-20"
        generate(self.data, ["4-19", "5-10"], ["4-20"], moved)
        moved_root, moved_extra = split_config_fields(self.data, moved)
        self.assertNotEqual(cfg_custom, train_joint.build_config(self.data, args_custom, moved_root, moved_extra, "2.7.1"))
        # Modified JSON hash -> mismatch
        changed_extra = dict(extra, test_sha256="f" * 64)
        self.assertNotEqual(cfg_custom, train_joint.build_config(self.data, args_custom, split_root, changed_extra, "2.7.1"))

    def test_joint_custom_split_resume_non_default_alpha(self):
        import train_joint

        # Unrelated unfinished runs that must NEVER be picked for self.split:
        # 1) default split run in runs/joint_a01
        default_run = self.root / "runs" / "joint_a01"
        default_run.mkdir(parents=True)
        (default_run / "last.pt").write_bytes(b"default")
        (default_run / "config.json").write_text(json.dumps({"alpha": 0.1}), encoding="utf-8")

        # 2) different split directory run
        other_split = self.root / "splits" / "other_split"
        generate(self.data, ["4-19", "4-20"], ["5-10"], other_split)
        other_run = self.root / "runs" / "joint_alpha_0.5_other_split"
        other_run.mkdir(parents=True)
        (other_run / "last.pt").write_bytes(b"other")
        (other_run / "config.json").write_text(
            json.dumps({"alpha": 0.5, "split_dir": str(other_split.resolve())}), encoding="utf-8"
        )

        # Case A: single unfinished non-default alpha=1.0 run for self.split
        run_a10 = self.root / "runs" / "joint_base_day_test_4-20"
        run_a10.mkdir(parents=True)
        (run_a10 / "last.pt").write_bytes(b"a10")
        (run_a10 / "config.json").write_text(
            json.dumps({"alpha": 1.0, "split_dir": str(self.split.resolve())}), encoding="utf-8"
        )
        args = argparse.Namespace(alpha=None, out=None, split_dir=self.split, resume=True)
        alpha, out = train_joint.run_settings(args, root=self.root)
        self.assertEqual(alpha, 1.0)
        self.assertEqual(out, run_a10.resolve())

        # Case B: second unfinished run (alpha=0.5) for the same split_dir -> ambiguous, must raise
        run_a05 = self.root / "runs" / "joint_alpha_0.5_day_test_4-20"
        run_a05.mkdir(parents=True)
        (run_a05 / "last.pt").write_bytes(b"a05")
        (run_a05 / "config.json").write_text(
            json.dumps({"alpha": 0.5, "split_dir": str(self.split.resolve())}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "--out"):
            train_joint.run_settings(args, root=self.root)

        # Case C: explicit --alpha disambiguates to matching custom-split directory
        args_a05 = argparse.Namespace(alpha=0.5, out=None, split_dir=self.split, resume=True)
        alpha, out = train_joint.run_settings(args_a05, root=self.root)
        self.assertEqual(alpha, 0.5)
        self.assertEqual(out, run_a05.resolve())

        # Case D: once run_a10 finishes evaluation, only run_a05 remains pending -> auto-selected
        (run_a10 / "test.json").write_text("{}", encoding="utf-8")
        (run_a10 / "test_repo.json").write_text("{}", encoding="utf-8")
        alpha, out = train_joint.run_settings(args, root=self.root)
        self.assertEqual(alpha, 0.5)
        self.assertEqual(out, run_a05.resolve())

    def test_joint_make_splits_applies_before_fixed_frames_and_keeps_native_repo(self):
        import train_joint
        from fmformer_splits import split_config_fields

        _, extra = split_config_fields(self.data, self.split)
        train_fixed, test_fixed, repo = train_joint.make_splits(
            self.data, split_dir=self.split, expected_split_extra=extra
        )
        self.assertEqual(train_fixed.lens, [180, 0, 180])
        self.assertEqual(test_fixed.lens, [0, 180, 0])
        self.assertEqual(repo.lens, [0, 180, 0])
        self.assertIs(type(repo), _FakeViCuDataset)
        # Default mode must still reject counts != (214921, 55000)
        with self.assertRaisesRegex(ValueError, "214921"):
            train_joint.make_splits(self.data, split_dir=None)

    def test_joint_aggregate_by_furnace_skips_zero_and_matches_global(self):
        import train_joint

        rows = _FakeRows([
            [[1, 0, 0, 0], [4096, 0, 0, 0]],
            [[0, 1, 0, 0], [4000, 96, 0, 0]],
            [[0, 0, 1, 0], [4000, 0, 96, 0]],
            [[0, 0, 0, 1], [3996, 0, 0, 100]],
            [[0, 0, 0, 1], [3996, 0, 0, 100]],
        ])
        by_fur = train_joint.aggregate_by_furnace(NAMES, [0, 5, 0], rows)
        self.assertEqual(list(by_fur.keys()), [NAMES[1]])
        global_scores = train_joint.scores(*rows.sum(0).tolist())
        self.assertEqual(by_fur[NAMES[1]], global_scores)
        with self.assertRaises(ValueError):
            train_joint.aggregate_by_furnace(NAMES, [0, 4, 0], rows)


class CompareFmformerSplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "pixel-level"
        self.split = self.root / "splits" / "day_test_4-20"
        for sub in ("videos", "timestamps", "currents"):
            (self.data / sub).mkdir(parents=True)
        for name in NAMES:
            (self.data / "videos" / name).touch()
            csv_name = Path(name).with_suffix(".csv")
            (self.data / "timestamps" / csv_name).write_text("time\n" + "12:00:00\n" * 180, encoding="utf-8")
            (self.data / "currents" / csv_name).write_text("time,a,b,c\n" + "12:00:00,1,2,3\n" * 2, encoding="utf-8")
        (self.data / "train.json").write_text(json.dumps({n: list(range(0, 120)) for n in NAMES}), encoding="utf-8")
        (self.data / "test.json").write_text(json.dumps({n: list(range(120, 180)) for n in NAMES}), encoding="utf-8")
        generate(self.data, ["4-19", "5-10"], ["4-20"], self.split)
        self._saved = _install_fake_fmf()
        self.addCleanup(_restore_modules, self._saved)
        # Provide build_dataset on FMF.datasets for repo protocol test
        sys.modules["FMF.datasets"].build_dataset = lambda name, cfg, split: _FakeViCuDataset(
            split, str(self.data), num_frames=10, sampling_rate=18, current_seconds=120, task="classification"
        )

    def test_compare_audit_split_real_default_and_custom(self):
        import compare_fmformer

        # Synthetic custom split always runs (works in clean GitHub checkout too)
        syn_info = compare_fmformer.audit_split(self.data, split_dir=self.split)
        self.assertEqual(syn_info["n"], 180)
        self.assertEqual(syn_info["n_train"], 360)
        self.assertEqual(syn_info["early"], 179)
        self.assertEqual(syn_info["split_dir"], str(self.split.resolve()))
        with self.assertRaises(FileNotFoundError):
            compare_fmformer.audit_split(self.data, split_dir=self.root / "nonexistent")
        with self.assertRaisesRegex(ValueError, "214921"):
            compare_fmformer.audit_split(self.data, split_dir=None)

        # When local FMFBenchmarkV2 and generated day_test_4-20 exist, also verify real counts
        repo_root = Path(__file__).resolve().parent
        real_data = repo_root / "FMFBenchmarkV2" / "FMFBenchmarkV2" / "pixel-level"
        real_split = repo_root / "splits" / "day_test_4-20"
        if real_data.is_dir() and real_split.is_dir():
            default_info = compare_fmformer.audit_split(real_data)
            self.assertEqual(default_info["n"], 55000)
            self.assertNotIn("split_dir", default_info)
            self.assertEqual(default_info["train_sha256"],
                             "4365766fad14bd9b5a260f1eb598ee3f723ded534afdac190041668f9401f3d8")

            custom_info = compare_fmformer.audit_split(real_data, split_dir=real_split)
            self.assertEqual(custom_info["n"], 89937)
            self.assertEqual(custom_info["n_train"], 179984)
            self.assertEqual(custom_info["early"], 179)
            self.assertEqual(custom_info["split_dir"], str(real_split.resolve()))

    def test_compare_audit_split_rejects_sparse_early_frame_before_eval(self):
        import compare_fmformer

        sparse = self.root / "splits" / "sparse_early"
        sparse.mkdir(parents=True)
        (sparse / "train.json").write_text(
            json.dumps({NAMES[0]: list(range(180)), NAMES[1]: [], NAMES[2]: []}), encoding="utf-8"
        )
        (sparse / "test.json").write_text(
            json.dumps({NAMES[0]: [], NAMES[1]: [0, 179], NAMES[2]: []}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "早期帧"):
            compare_fmformer.audit_split(self.data, split_dir=sparse)

    def test_compare_summarize_by_video_skips_zero_furnaces(self):
        import numpy as np
        import compare_fmformer

        arr = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1]])
        by_vid = compare_fmformer.summarize_by_video(NAMES, [0, 4, 0], arr)
        self.assertEqual(list(by_vid.keys()), [NAMES[1]])
        self.assertEqual(by_vid[NAMES[1]], compare_fmformer.summarize(*arr.T))
        with self.assertRaises(ValueError):
            compare_fmformer.summarize_by_video(NAMES, [0, 3, 0], arr)

    def test_compare_load_eval_dataset_both_protocols_consistent(self):
        import compare_fmformer

        split_info = compare_fmformer.audit_split(self.data, split_dir=self.split)
        cfg = types.SimpleNamespace(
            TEST=types.SimpleNamespace(DATASET="fmf_vicu", BATCH_SIZE=64),
            DATA_LOADER=types.SimpleNamespace(NUM_WORKERS=2),
        )
        ds_fixed, b1, w1 = compare_fmformer.load_eval_dataset(
            "fixed", self.data, cfg, split_dir=self.split, expected_split=split_info
        )
        ds_repo, b2, w2 = compare_fmformer.load_eval_dataset(
            "repo", self.data, cfg, split_dir=self.split, expected_split=split_info
        )
        self.assertEqual((b1, w1), (16, 0))
        self.assertEqual((b2, w2), (64, 2))
        self.assertEqual(ds_fixed.lens, [0, 180, 0])
        self.assertEqual(ds_repo.lens, [0, 180, 0])
        # Tampered expected_split hash must fail
        bad_info = dict(split_info, test_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "划分"):
            compare_fmformer.load_eval_dataset(
                "repo", self.data, cfg, split_dir=self.split, expected_split=bad_info
            )

    def test_compare_default_scratch_matches_train_fmformer_out(self):
        import compare_fmformer
        import train_fmformer

        # Default mode (no --split-dir, no --scratch) -> runs/base_cls/final.pth
        self.assertEqual(
            compare_fmformer.resolve_scratch_path(None, None, default_root=self.root),
            (self.root / "runs/base_cls/final.pth").resolve(),
        )
        # Custom --split-dir without --scratch -> matches train_fmformer custom output dir
        expected_custom = train_fmformer.resolve_out_dir(None, self.split.resolve(), default_root=self.root) / "final.pth"
        self.assertEqual(
            compare_fmformer.resolve_scratch_path(None, self.split.resolve(), default_root=self.root),
            expected_custom,
        )
        # Explicit --scratch always wins
        explicit = self.root / "custom_weights.pth"
        self.assertEqual(
            compare_fmformer.resolve_scratch_path(explicit, self.split.resolve(), default_root=self.root),
            explicit.resolve(),
        )


if __name__ == "__main__":
    unittest.main()
