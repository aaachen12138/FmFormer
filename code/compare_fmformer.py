"""在服务器 FmFormer 根目录运行 python -u compare_fmformer.py。只评估，不改权重。"""
import argparse
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from fmformer_splits import (apply_custom_split, furnace_rows, read_splits,
                             resolve_split_dir, split_config_fields,
                             validate_splits)

ROOT = Path(__file__).resolve().parent
KEYS = ("ACC", "F1", "FDR", "MDR")
MODELS = ("released", "scratch")
REFERENCE = {
    "url": "https://arxiv.org/pdf/2406.09016",
    "VIII_ID1_classification_only": {"ACC": 0.9795},
    "III_joint": {"ACC": 0.9837, "F1": 0.9847, "FDR": 0.0217, "MDR": 0.0117, "mIoU": 0.8409},
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, pred):
    tn, fp, fn, tp = map(int, np.bincount(2 * y + pred, minlength=4))
    return dict(n=len(y), TN=tn, FP=fp, FN=fn, TP=tp,
                ACC=(tn+tp)/len(y), F1=2*tp/max(1, 2*tp+fp+fn),
                FDR=fp/max(1, tn+fp), MDR=fn/max(1, tp+fn))


def summarize(y, released, scratch):
    if not (len(y) == len(scratch) == len(released) > 0):
        raise ValueError("两组预测与标签的数量必须一致")
    if any(a.ndim != 1 or not np.isin(a, [0, 1]).all() for a in (y, released, scratch)):
        raise ValueError("标签和预测必须是一维二分类数组")
    a, b = released == y, scratch == y
    return dict(released=metrics(y, released), scratch=metrics(y, scratch),
                both_correct=int((a & b).sum()), both_wrong=int((~a & ~b).sum()),
                only_released_correct=int((a & ~b).sum()),
                only_scratch_correct=int((~a & b).sum()))


def audit_split(path, split_dir=None):
    custom_split = split_dir is not None
    split_root = resolve_split_dir(path, split_dir)
    videos_dir = Path(path) / "videos"
    if videos_dir.is_dir():
        names = sorted(p.name for p in videos_dir.glob("*.mat"))
    else:
        names = sorted(json.loads((split_root / "train.json").read_text(encoding="utf-8")).keys())
    train_lists, test_lists, hashes = read_splits(split_root, names)
    ts_dir = Path(path) / "timestamps"
    ts_files = [ts_dir / Path(n).with_suffix(".csv").name for n in names]
    if all(p.is_file() for p in ts_files):
        lengths = [len(p.read_text(encoding="utf-8-sig").splitlines()) - 1 for p in ts_files]
        n_train, n_test = validate_splits(
            names, lengths, train_lists, test_lists,
            require_exact_counts=(None if custom_split else (214921, 55000)),
            test_threshold=(179 if custom_split else None),
        )
    else:
        for k, a, b in zip(names, train_lists, test_lists):
            if len(set(a + b)) != len(a) + len(b):
                raise ValueError(f"{k} 目标帧交叉或重复")
            if custom_split and b and min(b) < 179 and (len(b) <= 179 or b != list(range(len(b)))):
                raise ValueError(f"{k} test 含早期帧，随机替换要求完整 range(N) 且 N > 179")
        n_train = sum(map(len, train_lists))
        n_test = sum(map(len, test_lists))
        if not n_train or not n_test:
            raise ValueError("训练集或测试集为空")
        if not custom_split and (n_test != 55000 or n_train != 214921):
            raise ValueError("划分与首次实验不一致，请检查 FMFBenchmarkV2")
    info = dict(n=n_test, n_train=n_train,
                early=sum(i < 179 for ids in test_lists for i in ids), **hashes)
    if custom_split:
        info["split_dir"] = str(split_root)
    return info


def summarize_by_video(files, lens, arr):
    return {filename: summarize(*part.T) for filename, part in furnace_rows(files, lens, arr)}


def load_eval_dataset(protocol, data, cfg, *, split_dir=None, expected_split=None):
    from FMF.datasets import build_dataset
    import train_fmformer

    expected_extra = None
    if split_dir is not None and expected_split is not None:
        expected_extra = {k: expected_split[k] for k in ("split_dir", "train_sha256", "test_sha256")}
    if protocol == "repo":
        # 公开代码在历史不足时随机替换目标帧，固定 worker 的随机种子。
        ds = build_dataset(name=cfg.TEST.DATASET, cfg=cfg, split="test")
        if split_dir is not None:
            actual_extra = apply_custom_split(None, ds, split_dir, repo_train=False, repo_test=True)
            if expected_extra is not None and actual_extra != expected_extra:
                raise ValueError("repo 评估加载的自定义划分文件与审核结果不一致")
        batch, workers = cfg.TEST.BATCH_SIZE, cfg.DATA_LOADER.NUM_WORKERS
    else:
        # 使用首次训练的评估逻辑，严格保留 test.json 目标帧。
        _, ds = train_fmformer.datasets(data, official_test=False, split_dir=split_dir,
                                        expected_split_extra=expected_extra)
        batch, workers = 16, 0
    expected_n = expected_split["n"] if expected_split is not None else 55000
    if len(ds) != expected_n or ds.mode != "test":
        raise ValueError(f"测试集大小或模式不正确: len={len(ds)}, expected={expected_n}, mode={ds.mode}")
    return ds, batch, workers


def evaluate(protocol, data, cfg, models, seed, *, split_dir=None, expected_split=None):
    import torch
    from torch.utils.data import DataLoader
    from FMF.utils.metrics import ClassificationMetric

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ds, batch, workers = load_eval_dataset(
        protocol, data, cfg, split_dir=split_dir, expected_split=expected_split
    )
    loader = DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=True,
                        shuffle=False, generator=torch.Generator().manual_seed(seed))
    print(f"{protocol}  batch={batch}  workers={workers}  N={len(ds)}", flush=True)
    records = []
    with torch.inference_mode():
        for step, (video, current, y) in enumerate(loader, 1):
            # 只读取一次，确保两套权重拿到完全相同的随机样本、输入和标签。
            video, current = video.cuda(non_blocking=True), current.cuda(non_blocking=True)
            logits = torch.stack([models[name](video, current) for name in MODELS], dim=1)
            if not torch.isfinite(logits).all():
                raise ValueError(f"{protocol} 第 {step} 批输出包含非有限数值")
            records.append(torch.cat([y.long().reshape(-1, 1), logits.argmax(2).cpu()], dim=1).numpy())
            if step % 500 == 0:
                print(f"  {step}/{len(loader)}", flush=True)
    arr = np.concatenate(records)
    if len(arr) != len(ds):
        raise ValueError("未评估全部样本")
    summary = summarize(*arr.T)
    summary.update(batch=batch, workers=workers, files=ds.fmf_files["videos"])
    # 保留作者实现中的微小分母修正，同时记录标准混淆矩阵公式所得的值。
    for i, name in enumerate(MODELS, 1):
        m = ClassificationMetric(numClass=2)
        m.addBatch(arr[:, i], arr[:, 0])
        values = (m.Accuracy(), m.F1Score(), m.FalsePositiveRate(), m.FalseNegativeRate())
        summary[name]["repo_metrics"] = dict(zip(KEYS, map(float, values)))
        shown = summary[name]["repo_metrics"] if protocol == "repo" else summary[name]
        print(f"{protocol:6} {name:9}", "  ".join(f"{k}={shown[k]:.4%}" for k in KEYS),
              f" FP={summary[name]['FP']} FN={summary[name]['FN']}", flush=True)
    # 只按各炉次的实际顺序分组；repo 的早期帧可能已被换掉，不冒充原始帧编号。
    summary["by_video"] = summarize_by_video(ds.fmf_files["videos"], ds.lens, arr)
    return summary


def resolve_scratch_path(scratch_arg, split_root=None, *, default_root=ROOT):
    if scratch_arg is not None:
        return Path(scratch_arg).expanduser().resolve()
    import train_fmformer
    return train_fmformer.resolve_out_dir(None, split_root, default_root=default_root) / "final.pth"


def main():
    import torch
    import train_fmformer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--split-dir", type=Path, default=None, help="自定义划分目录，含 train.json 与 test.json")
    parser.add_argument("--repo", type=Path, default=ROOT / "FMF-Benchmark-207e6e22")
    parser.add_argument("--scratch", type=Path, default=None, help="默认使用 train_fmformer.py 对应输出目录下的 final.pth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("请在服务器的 CUDA 环境运行")
    data = train_fmformer.find_data(args.data)
    try:
        split_root, _ = split_config_fields(data, args.split_dir)
        split_info = audit_split(data, args.split_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    repo = args.repo.resolve()
    cfgfile = repo / "configs/CfgForViCu_Cls.yaml"
    scratch_path = resolve_scratch_path(args.scratch, split_root if args.split_dir is not None else None)
    weights = {"released": repo / "state_dict_vicu_cls.pth", "scratch": scratch_path}
    for file in [cfgfile, repo / "FMF/models/VitForViCu.py", *weights.values()]:
        if not file.is_file():
            parser.error(f"缺少文件 {file}")
    sys.path.insert(0, str(repo))
    from FMF.models import build_model
    from FMF.utils.parser import load_config
    cfg = load_config(argparse.Namespace(cfg_file=str(cfgfile), opts=[
        "DATA.PATH_TO_DATA_DIR", str(data), "DATA.SAMPLING_RATE", "18"]))
    if (cfg.TASK, cfg.MODEL.MODEL_NAME, cfg.DATA.NUM_FRAMES, cfg.DATA.CURRENT_SECONDS,
            cfg.MODEL.ADDITIONAL_TOKENS) != ("classification", "vit_for_vicu", 10, 120, True):
        raise ValueError("配置不匹配，请检查 CfgForViCu_Cls.yaml")
    result = dict(reference=REFERENCE, seed=args.seed, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), data=str(data), repo=str(repo),
                  split=split_info, weights={}, config_sha256=sha256(cfgfile),
                  sampling_rate=cfg.DATA.SAMPLING_RATE)
    models = {}
    for name, path in weights.items():
        result["weights"][name] = dict(path=str(path), sha256=sha256(path))
        model = build_model(cfg)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        models[name] = model.eval().cuda()
        print(name, path, flush=True)
    if result["weights"]["released"]["sha256"] == result["weights"]["scratch"]["sha256"]:
        raise ValueError("两份权重文件相同，无法对照")
    output = ROOT / "runs" / "compare" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print("Results:", output, flush=True)
    for protocol in ("fixed", "repo"):
        result[protocol] = evaluate(protocol, data, cfg, models, args.seed,
                                    split_dir=args.split_dir, expected_split=split_info)
        (output / f"{protocol}.json").write_text(
            json.dumps(result[protocol], indent=2, ensure_ascii=False), encoding="utf-8")
    old = weights["scratch"].with_name("test.json")
    if old.is_file():
        previous = json.loads(old.read_text(encoding="utf-8"))["metrics"]
        same = all(result["fixed"]["scratch"][k] == previous[k] for k in ("TN","FP","FN","TP"))
        result["same_confusion_as_previous_run"] = same
        print("Matches training run test counts:", same)
    for protocol in ("fixed", "repo"):
        r = result[protocol]
        print(f"{protocol} scratch minus Table VIII ID 1: {(r['scratch']['ACC']-0.9795)*100:+.4f} pp")
        print(f"{protocol} released minus scratch: {(r['released']['ACC']-r['scratch']['ACC'])*100:+.4f} pp")
    file = output / "comparison.json"
    file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved", file)


if __name__ == "__main__":
    main()
