"""Pure Python split I/O and validation shared by the generator and FMF entry points."""

import hashlib
import json
from pathlib import Path


def resolve_split_dir(data_dir, split_dir=None):
    root = Path(data_dir) if split_dir is None else Path(split_dir).expanduser().resolve()
    for filename in ("train.json", "test.json"):
        if not (root / filename).is_file():
            raise FileNotFoundError(f"缺少划分文件 {root / filename}")
    return root


def _verify_split_meta(root, hashes):
    meta_path = Path(root) / "split_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        if not isinstance(meta, dict) or any(meta.get(k) != v for k, v in hashes.items()):
            raise ValueError(f"{meta_path} 与划分文件的 SHA256 不一致")


def split_config_fields(data_dir, split_dir=None):
    """Fast-fail pre-load check for CLI/resume config; returns (root, extra_config_dict)."""
    if split_dir is None:
        return Path(data_dir), {}
    root = resolve_split_dir(data_dir, split_dir)
    hashes = {
        f"{mode}_sha256": hashlib.sha256((root / f"{mode}.json").read_bytes()).hexdigest()
        for mode in ("train", "test")
    }
    _verify_split_meta(root, hashes)
    return root, {"split_dir": str(root), **hashes}


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"JSON 键重复: {key}")
        obj[key] = value
    return obj


def read_splits(root, names):
    """Return train/test lists in dataset order, with hashes of the bytes parsed."""
    root = Path(root)
    keys = set(names)
    if len(keys) != len(names):
        raise ValueError("数据集炉次文件名重复")
    hashes = {}
    splits = []
    for mode in ("train", "test"):
        path = root / f"{mode}.json"
        raw = path.read_bytes()
        hashes[f"{mode}_sha256"] = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_keys)
        if not isinstance(data, dict) or set(data) != keys:
            raise ValueError(f"{path} 炉次键与视频文件不一致")
        for name, ids in data.items():
            if not isinstance(ids, list) or any(type(i) is not int for i in ids):
                raise ValueError(f"{path} 中 {name} 必须为纯整数列表")
        splits.append([data[name] for name in names])

    _verify_split_meta(root, hashes)
    return splits[0], splits[1], hashes


def validate_splits(names, lengths, train, test, *, require_exact_counts=None,
                    train_threshold=None, test_threshold=None, complete=False):
    """Thresholds are only for custom splits using ViCuDataset random substitution."""
    if not (len(names) == len(lengths) == len(train) == len(test)):
        raise ValueError("炉次、视频长度与划分列表数量不一致")
    for name, n, a, b in zip(names, lengths, train, test):
        ids = a + b
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name} 存在重复索引或训练测试交集")
        if ids and (min(ids) < 0 or max(ids) >= n):
            raise ValueError(f"{name} 索引越界，视频长度为 {n}")
        # Unique, bounded indices of cardinality n cover range(n).
        if complete and len(ids) != n:
            raise ValueError(f"{name} 划分不完整: train={len(a)}, test={len(b)}, N={n}")
        for mode, part, threshold in (("train", a, train_threshold),
                                      ("test", b, test_threshold)):
            if threshold is not None and part and min(part) < threshold:
                if n <= threshold or part != list(range(n)):
                    raise ValueError(f"{name} {mode} 含早期帧，随机替换要求完整 range(N) 且 N > {threshold}")
    counts = sum(map(len, train)), sum(map(len, test))
    if not all(counts):
        raise ValueError("全局训练集或测试集为空")
    if require_exact_counts is not None and counts != require_exact_counts:
        raise ValueError(f"样本数 {counts} 与预期 {require_exact_counts} 不一致")
    return counts


def apply_custom_split(train, test, split_dir, *, repo_train, repo_test):
    """Apply to native datasets before wrapping fixed frames. Leave defaults untouched.

    Pass None for an unused dataset (e.g. test-only comparison). The caller
    controls mode and augmentation. Return only the extra checkpoint fields.
    """
    if split_dir is None:
        return {}
    ds = train if train is not None else test
    names = ds.fmf_files["videos"]
    root = resolve_split_dir(ds.prefix, split_dir)
    a, b, hashes = read_splits(root, names)
    lengths = list(map(len, ds.videos))
    for target in (train, test):
        if target is None:
            continue
        if (target.fmf_files["videos"] != names or list(map(len, target.videos)) != lengths
                or list(map(len, target.labels)) != lengths
                or list(map(len, target.video_times)) != lengths):
            raise ValueError("训练/测试炉次顺序、视频、标签或时间戳长度不一致")

    def threshold(target, enabled):
        if target is not None and enabled:
            return target.num_frames * target.sampling_rate - 1
        return None

    validate_splits(names, lengths, a, b,
                    train_threshold=threshold(train, repo_train),
                    test_threshold=threshold(test, repo_test))
    for target, part in ((train, a), (test, b)):
        if target is not None:
            target.frame_split = part
            target.lens = list(map(len, part))
    return {"split_dir": str(root), **hashes}


def furnace_rows(names, lengths, rows):
    """Yield nonempty, ordered per-video slices of a tensor or array."""
    if len(names) != len(lengths) or len(rows) != sum(lengths):
        raise ValueError("评估行数或炉次数与划分不一致")
    start = 0
    for name, size in zip(names, lengths):
        if size:
            yield name, rows[start:start + size]
        start += size
