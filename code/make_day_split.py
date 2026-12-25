"""Generate FMF whole-day JSON splits without loading video data."""

import argparse
import csv
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from fmformer_splits import read_splits, validate_splits

DAY = r"([0-9]{1,2})-([0-9]{1,2})"
VIDEO = re.compile(rf"SaveToAvi-{DAY}-[0-9]+_[0-9]+_[0-9]+-[0-9]+\.mat")
OUTPUTS = ("train.json", "test.json", "split_meta.json")


def normalize_day(value):
    match = re.fullmatch(DAY, value)
    if not match:
        raise ValueError(f"日期格式应为 M-D: {value}")
    month, day = map(int, match.groups())
    date(2000, month, day)  # No year in FMF names. Allow February 29.
    return f"{month}-{day}"


def frame_count(data, name):
    csv_name = Path(name).with_suffix(".csv").name
    current = data / "currents" / csv_name
    times = set()
    with current.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if not next(rows, None):
            raise ValueError(f"{current} 缺少表头")
        for first in rows:
            second = next(rows, None)
            if not first or not first[0].strip() or not second:
                raise ValueError(f"{current} 第 {rows.line_num} 行附近电流记录不成对或为空")
            # ViCuDataset.get_currents indexes each pair by the first row.
            times.add(first[0])

    path = data / "timestamps" / csv_name
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != ["time"]:
            raise ValueError(f"{path} 表头必须为 time")
        count = 0
        for row in rows:
            if len(row) != 1 or not row[0].strip():
                raise ValueError(f"{path} 第 {rows.line_num} 行时间戳无效")
            if row[0] not in times:
                raise ValueError(f"{path} 第 {rows.line_num} 行缺少对应电流: {row[0]}")
            count += 1
    if not count:
        raise ValueError(f"{path} 无有效帧")
    return count


def write_split(out, train, test, meta):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".day-split-") as tmp:
        stage = Path(tmp)
        for mode, indices in (("train", train), ("test", test)):
            raw = (json.dumps(indices, separators=(",", ":")) + "\n").encode()
            (stage / f"{mode}.json").write_bytes(raw)
            meta[f"{mode}_sha256"] = hashlib.sha256(raw).hexdigest()
        (stage / "split_meta.json").write_bytes(
            (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode()
        )
        # Publish metadata last. Readers check both hashes to detect mixed versions.
        for name in OUTPUTS:
            (stage / name).replace(out / name)


def generate(data, train_days, test_days, out, *, allow_unassigned=False, force=False):
    data = Path(data).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    if out == data:
        raise ValueError("禁止覆盖原始数据目录")
    for name in OUTPUTS:
        dest = out / name
        if dest.is_symlink() or (dest.exists() and (not force or not dest.is_file())):
            raise FileExistsError(f"拒绝覆盖 {dest}，普通输出文件可用 --force 覆盖")

    train_days = list(dict.fromkeys(map(normalize_day, train_days)))
    test_days = list(dict.fromkeys(map(normalize_day, test_days)))
    if not train_days or not test_days or set(train_days).intersection(test_days):
        raise ValueError("训练和测试日期必须非空且互斥")
    days = {}
    for path in sorted((data / "videos").glob("*.mat")):
        match = VIDEO.fullmatch(path.name)
        if not path.is_file() or not match:
            raise ValueError(f"无法识别视频文件 {path}")
        days[path.name] = normalize_day("-".join(match.groups()))
    requested = set(train_days + test_days)
    missing = requested - set(days.values())
    if missing:
        raise ValueError(f"{data / 'videos'} 中未找到日期 {sorted(missing)}")
    unused = set(days.values()) - requested
    if unused and not allow_unassigned:
        raise ValueError(f"存在未分配日期 {sorted(unused)}，可加 --allow-unassigned")

    names = list(days)
    lengths = [frame_count(data, name) for name in names]
    if any((data / f"{mode}.json").exists() for mode in ("train", "test")):
        a, b, _ = read_splits(data, names)
        validate_splits(names, lengths, a, b, complete=True)

    train, test, stats = {}, {}, {}
    for name, n in zip(names, lengths):
        day = days[name]
        train[name] = list(range(n)) if day in train_days else []
        test[name] = list(range(n)) if day in test_days else []
        stats[name] = dict(day=day, total_frames=n, train_frames=len(train[name]),
                           test_frames=len(test[name]))
    meta = dict(source_data=str(data), train_days=train_days, test_days=test_days,
                total_train=sum(map(len, train.values())), total_test=sum(map(len, test.values())),
                by_furnace=stats)
    write_split(out, train, test, meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="pixel-level 目录")
    parser.add_argument("--train-days", required=True, nargs="+", metavar="M-D")
    parser.add_argument("--test-days", required=True, nargs="+", metavar="M-D")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-unassigned", action="store_true", help="允许未选炉次两侧均为空")
    parser.add_argument("--force", action="store_true", help="替换已有划分，不覆盖原始数据")
    args = parser.parse_args()
    try:
        meta = generate(**vars(args))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"{args.out}: train={meta['total_train']}, test={meta['total_test']}")


if __name__ == "__main__":
    main()
