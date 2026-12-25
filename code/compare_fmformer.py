"""在服务器 FmFormer 根目录运行 python -u compare_fmformer.py。只评估，不改权重。"""
import argparse
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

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


def audit_split(path):
    train, test = [json.loads((path / f"{s}.json").read_text(encoding="utf-8"))
                   for s in ("train", "test")]
    if set(train) != set(test):
        raise ValueError("训练集和测试集的炉次名不一致")
    for k, ids in test.items():
        if set(ids).intersection(train[k]) or len(ids) != len(set(ids)):
            raise ValueError(f"{k} 目标帧交叉或测试帧重复")
    n = sum(map(len, test.values()))
    if n != 55000 or sum(map(len, train.values())) != 214921:
        raise ValueError("划分与首次实验不一致，请检查 FMFBenchmarkV2")
    return dict(n=n, early=sum(i < 179 for ids in test.values() for i in ids),
                train_sha256=sha256(path / "train.json"), test_sha256=sha256(path / "test.json"))


def evaluate(protocol, data, cfg, models, seed):
    import torch
    from torch.utils.data import DataLoader
    from FMF.datasets import build_dataset
    from FMF.utils.metrics import ClassificationMetric
    import train_fmformer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if protocol == "repo":
        # 公开代码在历史不足时随机替换目标帧，固定 worker 的随机种子。
        ds = build_dataset(name=cfg.TEST.DATASET, cfg=cfg, split="test")
        batch, workers = cfg.TEST.BATCH_SIZE, cfg.DATA_LOADER.NUM_WORKERS
    else:
        # 使用首次训练的评估逻辑，严格保留 test.json 目标帧。
        _, ds = train_fmformer.datasets(data, official_test=False)
        batch, workers = 16, 0
    if len(ds) != 55000 or ds.mode != "test":
        raise ValueError("测试集大小或模式不正确")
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
    start = 0
    summary["by_video"] = {}
    for filename, n in zip(ds.fmf_files["videos"], ds.lens):
        summary["by_video"][filename] = summarize(*arr[start:start+n].T)
        start += n
    return summary


def main():
    import torch
    import train_fmformer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--repo", type=Path, default=ROOT / "FMF-Benchmark-207e6e22")
    parser.add_argument("--scratch", type=Path, default=ROOT / "runs/base_cls/final.pth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("请在服务器的 CUDA 环境运行")
    data = train_fmformer.find_data(args.data)
    repo = args.repo.resolve()
    cfgfile = repo / "configs/CfgForViCu_Cls.yaml"
    weights = {"released": repo / "state_dict_vicu_cls.pth", "scratch": args.scratch.resolve()}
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
                  split=audit_split(data), weights={}, config_sha256=sha256(cfgfile),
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
        result[protocol] = evaluate(protocol, data, cfg, models, args.seed)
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
