"""FmFormer-B：共享双模态编码器，联合训练分类和像素分割。服务器运行。

python -u train_joint.py --check
python -u train_joint.py
python -u train_joint.py --resume
"""
import argparse
import copy
import hashlib
import json
import math
import random
from statistics import median
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import train_fmformer as base
from fmformer_splits import (apply_custom_split, furnace_rows,
                             split_config_fields, validate_splits)

ROOT = Path(__file__).resolve().parent
PAPER = dict(ACC=0.9837, F1=0.9847, FDR=0.0217, MDR=0.0117, mIoU=0.8409)
DEFAULT_ALPHA = 0.1  # 本次复现实验的假设，论文未列出具体数值


class JointHead(nn.Module):
    """官方 ViTForViCu.forward 已把两个模态送入 self.head(x1, x2)。"""

    def __init__(self, classifier):
        super().__init__()
        from FMF.models.VitForViCu import SegmentationHead
        self.cls = classifier
        # 主尺度 5×8×8=320 个 token，第二尺度 5×4×4=80 个。
        # 官方分割头内部自行移除视频 CLS，输出目标帧的两类像素 logits。
        self.seg = SegmentationHead(dim=96, t=5, h=8, w=8, num_classes=2,
                                    hidden_dims=[128, 64, 32], additional=True)

    def forward(self, video_tokens, current_tokens):
        return self.cls(video_tokens, current_tokens), self.seg(video_tokens)


def build_joint():
    model = base.build_model()  # 与分类基线同样初始化，不读取 final.pth 或作者权重
    model.head = JointHead(model.head)
    return model


def classification_state(model):
    """还原公开分类模型的键名，供 compare_fmformer.py 单独加载分类路径。"""
    return {k.replace("head.cls.", "head.", 1): v for k, v in model.state_dict().items()
            if not k.startswith("head.seg.")}


class FixedFrames(Dataset):
    """按文件名排序并保留 JSON 目标帧；数据不足时只补历史，不换标签。"""

    def __init__(self, ds):
        self.ds = ds
        names = ds.fmf_files["videos"]
        self.order = sorted(range(len(names)), key=names.__getitem__)
        self.files = [names[i] for i in self.order]
        self.lens = [ds.lens[i] for i in self.order]
        self.offsets = [0]
        for length in ds.lens:
            self.offsets.append(self.offsets[-1] + length)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ds = self.ds
        for vid in self.order:
            if idx < ds.lens[vid]:
                break
            idx -= ds.lens[vid]
        else:
            raise IndexError(idx)
        frame = ds.frame_split[vid][idx]
        if frame >= ds.num_frames * ds.sampling_rate - 1:
            # 官方 segmentation 路径会同步翻转视频和掩膜。
            return ds[self.offsets[vid] + idx]
        frames = frame - np.arange(ds.num_frames - 1, -1, -1) * ds.sampling_rate
        clip = ds.videos[vid][np.maximum(frames, 0)].transpose(1, 0, 2, 3).astype(np.float32)
        mask = ds.labels[vid][frame].astype(np.int64)
        times = ds.cur_times[vid]
        end = times.index(ds.video_times[vid][frame]) + 1
        stamps = times[max(0, end - ds.current_seconds):end]
        current = np.asarray([ds.currents[vid][t] for t in stamps], dtype=np.float32).reshape(-1, 3)
        n = 2 * ds.current_seconds
        if len(current) < n:
            current = current[np.linspace(0, len(current)-1, n).astype(np.int32)]
        if ds.mode == "train":
            clip, mask = ds.Flip(clip, mask)
        return clip, current, mask


def make_splits(path, split_dir=None, *, expected_split_extra=None):
    from FMF.datasets.ViCuDataset import ViCuDataset
    print("Loading videos, currents and masks:", path, flush=True)
    train = ViCuDataset("train", str(path), num_frames=10, sampling_rate=18,
                        current_seconds=120, task="segmentation")
    test = copy.copy(train)  # 两个 split 共用只读视频和掩膜，避免重复加载
    test.mode = "test"
    test.keep_target = False
    test.frame_split = train.get_frame_split("test", str(path), train.fmf_files)
    test.lens = list(map(len, test.frame_split))
    if split_dir is not None:
        actual_extra = apply_custom_split(train, test, split_dir,
                                          repo_train=False, repo_test=True)
        if expected_split_extra is not None and actual_extra != expected_split_extra:
            raise ValueError("加载数据集期间自定义划分文件发生变化，请重新启动")
    else:
        validate_splits(train.fmf_files["videos"], list(map(len, train.videos)),
                        train.frame_split, test.frame_split,
                        require_exact_counts=(214921, 55000))
    for i, name in enumerate(train.fmf_files["videos"]):
        a, b = train.frame_split[i], test.frame_split[i]
        if train.labels[i].shape != (len(train.videos[i]), 64, 64):
            raise ValueError(f"{name}: 掩膜形状不匹配 {train.labels[i].shape}")
        print(name, "train", len(a), "test", len(b))
    return FixedFrames(train), FixedFrames(test), test


def joint_loss(model, batch, alpha):
    video, current, mask = [x.cuda(non_blocking=True) for x in batch]
    mask = mask.long()
    # Eq. (13)，二值掩膜中像素数 > 0.5 即为异常；只在空间轴上归约。
    label = (mask.sum(dim=(1, 2)) > 0.5).long()
    cls, seg = model(video, current)
    if cls.shape != (len(mask), 2) or seg.shape != (len(mask), 2, 64, 64):
        raise ValueError(f"输出形状异常 cls={cls.shape}, seg={seg.shape}")
    # 像素损失对 B×H×W 取均值；分类损失对 B 取均值。
    pix_ce = F.cross_entropy(seg, mask)
    cls_ce = F.cross_entropy(cls, label)
    loss = pix_ce + alpha * cls_ce
    return loss, pix_ce, cls_ce, cls, seg, label, mask


def counts(logits, target, per_sample=False):
    """GPU 上累加 TN、FP、FN、TP；二分类相等时与 argmax 一样取类别 0。"""
    pred = logits[:, 1] > logits[:, 0]
    pos = target.bool()
    if per_sample:
        pred, pos = pred.reshape(len(target), -1), pos.reshape(len(target), -1)
    axis = 1 if per_sample else None
    tp = (pred & pos).sum(dim=axis)
    fp = pred.sum(dim=axis) - tp
    fn = pos.sum(dim=axis) - tp
    n = pos.shape[1] if per_sample else pos.numel()
    return torch.stack((n - tp - fp - fn, fp, fn, tp), dim=-1)


def scores(cls_cm, pix_cm):
    tn, fp, fn, tp = map(int, cls_cm)
    bg, false_fg, missed_fg, fg = map(int, pix_cm)
    err = false_fg + missed_fg
    bg_iou, fg_iou = bg / max(1, bg + err), fg / max(1, fg + err)
    n = tn + fp + fn + tp
    if not n or sum(pix_cm) != n * 64 * 64:
        raise ValueError("分类样本数与像素总数不匹配")
    return dict(n=n, TN=tn, FP=fp, FN=fn, TP=tp, ACC=(tn + tp) / n,
                F1=2 * tp / max(1, 2 * tp + fp + fn), FDR=fp / max(1, tn + fp),
                MDR=fn / max(1, tp + fn), mIoU=(bg_iou + fg_iou) / 2,
                IoU_background=bg_iou, IoU_anomaly=fg_iou,
                true_fg_rate=(fg + missed_fg) / (n * 64 * 64),
                pred_fg_rate=(fg + false_fg) / (n * 64 * 64),
                fg_recall=fg / max(1, fg + missed_fg),
                pixel_counts=dict(TN=bg, FP=false_fg, FN=missed_fg, TP=fg))


def gradient_stats(pixel_norm, cls_norm, dot, alpha):
    """梯度范数之比与方向。分母为 0 时记为 null，不人为加入极小数。"""
    if not all(map(math.isfinite, (pixel_norm, cls_norm, dot))):
        raise FloatingPointError("梯度诊断发现非有限值")
    ratio = cls_norm / pixel_norm if pixel_norm else None
    cosine = None
    if pixel_norm and cls_norm:
        cosine = max(-1.0, min(1.0, dot / (pixel_norm * cls_norm)))
    return dict(pixel_norm=pixel_norm, cls_norm=cls_norm, raw_ratio=ratio,
                weighted_ratio=alpha * ratio if ratio is not None else None,
                cosine=cosine)


def probe_gradients(model, pix, cls, alpha, step, mask, check):
    # 同一次前向、更新前的同一组参数。autograd.grad 不向 .grad 累加，
    # 后续仍只用联合损失做一次 backward 和一次 optimizer.step。
    layers = model.transformer.layers
    probes = dict(video_embed=model.to_patch_embedding1[2].weight,
                  video_first=layers[0][0].stream1.to_qkv.weight,
                  video_last=layers[-1][0].stream1.to_qkv.weight)
    params = tuple(probes.values())
    gp = torch.autograd.grad(pix, params, retain_graph=True)
    gc = torch.autograd.grad(cls, params, retain_graph=True)
    stats = {}
    for name, p, c in zip(probes, gp, gc):
        norms = (p.norm(), c.norm(), torch.dot(p.flatten(), c.flatten()))
        stats[name] = gradient_stats(*torch.stack(norms).tolist(), alpha)
    if check and stats["video_embed"]["cosine"] is None:
        raise RuntimeError("共享视频输入层有一项梯度为零")
    record = dict(batch=step, true_fg_rate=mask.float().mean().item(), layers=stats)
    print(f"  grad batch={step} alpha={alpha:g} true_fg={record['true_fg_rate']:.4%}")
    for name, values in stats.items():
        print("   ", name, " ".join(f"{k}={v:.5g}" if v is not None else f"{k}=NA"
                                    for k, v in values.items()), flush=True)
    return record


def gradient_summary(records):
    summary = {}
    for name in records[0]["layers"]:
        vals = [r["layers"][name] for r in records]
        ratios = [v["weighted_ratio"] for v in vals if v["weighted_ratio"] is not None]
        cosines = [v["cosine"] for v in vals if v["cosine"] is not None]
        summary[name] = dict(weighted_ratio_median=median(ratios) if ratios else None,
                             cosine_median=median(cosines) if cosines else None,
                             valid_ratios=len(ratios), valid_cosines=len(cosines),
                             negative_cosines=sum(c < 0 for c in cosines))
    return summary


@torch.no_grad()
def check_export(model, batch):
    # 用训练批次中的两个样本检查导出的分类权重，无需读取测试集样本。
    model.eval()
    classifier = base.build_model()
    classifier.load_state_dict(classification_state(model), strict=True)
    classifier.cuda().eval()
    video, current = (x[:2].cuda() for x in batch[:2])
    expected, _ = model(video, current)
    torch.testing.assert_close(classifier(video, current), expected)
    print("classification export matches joint logits")


def aggregate_by_furnace(files, lens, rows):
    return {name: scores(*part.sum(0).tolist()) for name, part in furnace_rows(files, lens, rows)}


def one_epoch(model, loader, alpha, optimizer=None, check=False):
    training = optimizer is not None
    model.train(training)
    start = time.perf_counter()
    losses = torch.zeros(3, device="cuda", dtype=torch.float64)
    matrices = torch.zeros(2, 4, device="cuda", dtype=torch.long)
    records = []
    probes = []
    # 默认每轮 3359 个 batch。覆盖起步阶段以及全轮，不取末尾的 9 样本短批。
    probe_steps = {1, 10, 50, 100, 500, 1000, 2000, 3000}
    seen = 0
    if check:
        watched = dict(video=model.to_patch_embedding1[2].weight,
                       current=model.to_patch_embedding2[1].weight,
                       cls_video=model.head.cls.mlp_head1[1].weight,
                       cls_current=model.head.cls.mlp_head2[1].weight,
                       segmentation=model.head.seg.decode_out.weight)
        before = {k: p.detach().clone() for k, p in watched.items()}
    with torch.set_grad_enabled(training):
        for i, batch in enumerate(loader, 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss, pix_ce, cls_ce, cls, seg, label, mask = joint_loss(model, batch, alpha)
            if check:
                print("logits", tuple(cls.shape), tuple(seg.shape), "positive samples",
                      label.sum().item(), "positive pixels", mask.sum().item())
            if training:
                if i in probe_steps:
                    probes.append(probe_gradients(model, pix_ce, cls_ce, alpha, i, mask, check))
                loss.backward()
                if check:
                    for name, param in watched.items():
                        if param.grad is None or not (param.grad.abs().max().item() > 0):
                            raise RuntimeError(f"未收到有效梯度: {name}")
                nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                seen += len(label)
                losses += torch.stack((loss, pix_ce, cls_ce)).double() * len(label)
                if training:
                    matrices[0] += counts(cls, label)
                    matrices[1] += counts(seg, mask)
                else:
                    # 测试按文件连续读取，保留逐样本计数，便于定位各炉次的漏报。
                    records.append(torch.stack((counts(cls, label, True),
                                                counts(seg, mask, True)), dim=1))
            if i % 500 == 0 or i == 1:
                a, b, c = (losses / seen).tolist()
                running = scores(*matrices.tolist()) if training else None
                fg = (f" IoU_anomaly={running['IoU_anomaly']:.4f}"
                      f" true_fg={running['true_fg_rate']:.4%}"
                      f" pred_fg={running['pred_fg_rate']:.4%}") if training else ""
                print(f"  batch {i}/{len(loader)} loss={a:.6f} pix={b:.6f}"
                      f" cls={c:.6f} alpha*cls={alpha*c:.6f}{fg}", flush=True)
            if check:
                for name, param in watched.items():
                    delta = (param.detach() - before[name]).abs().max().item()
                    if not math.isfinite(delta) or delta <= 0:
                        raise RuntimeError(f"参数更新异常: {name}")
                    print(f"  {name} max update={delta:.6g}")
                check_export(model, batch)
                break
    if not check and seen != len(loader.dataset):
        raise RuntimeError("未遍历全部样本")
    mean, pix, cls = (losses / seen).tolist()
    if not math.isfinite(mean):
        raise FloatingPointError("出现非有限损失")
    breakdown = {}
    if not training:
        ds = loader.dataset
        files = ds.files if isinstance(ds, FixedFrames) else ds.fmf_files["videos"]
        rows = torch.cat(records).cpu()
        matrices = rows.sum(0)
        breakdown = aggregate_by_furnace(files, ds.lens, rows)
    result = dict(loss=mean, pixel_loss=pix, cls_loss=cls, **scores(*matrices.tolist()),
                  seconds=round(time.perf_counter()-start, 2))
    if breakdown:
        result["by_furnace"] = breakdown
    if probes:
        result["gradient_summary"] = gradient_summary(probes)
        result["gradient_samples"] = probes
    return result


def repo_scores(result):
    """使用作者的指标函数，保留其分母中的微小修正项。"""
    from FMF.utils.metrics import ClassificationMetric, SegmentationMetric
    cls, seg = ClassificationMetric(2), SegmentationMetric(2)
    for meter, values in ((cls, result), (seg, result["pixel_counts"])):
        meter.confusionMatrix[:] = [[values["TN"], values["FP"]],
                                    [values["FN"], values["TP"]]]
    return dict(ACC=float(cls.Accuracy()), F1=float(cls.F1Score()),
                FDR=float(cls.FalsePositiveRate()), MDR=float(cls.FalseNegativeRate()),
                mIoU=float(seg.meanIntersectionOverUnion()))


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)


def write_json(path, obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def evaluate(model, ds, protocol, config, dest):
    seed = 42  # 对齐 compare_fmformer.py 的评估种子，与训练种子独立
    set_seed(seed)
    batch, workers = (16, 0) if protocol == "fixed" else (64, 2)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                        pin_memory=True, generator=torch.Generator().manual_seed(seed))
    print(f"test {protocol} batch={batch} workers={workers} N={len(ds)}", flush=True)
    metrics = one_epoch(model, loader, config["alpha"])
    if protocol == "repo":
        metrics["standard_metrics"] = {k: metrics[k] for k in PAPER}
        metrics.update(repo_scores(metrics))
    delta = {key: 100 * (metrics[key] - value) for key, value in PAPER.items()}
    write_json(dest, dict(epoch=config["epochs"], config=config, protocol=protocol,
                          test_seed=seed, test_batch=batch, workers=workers, metrics=metrics,
                          table_III=PAPER, difference_pp=delta))
    print(protocol, " ".join(f"{k}={metrics[k]:.4%}" for k in PAPER),
          f"FP={metrics['FP']} FN={metrics['FN']}", flush=True)
    print("difference vs Table III (percentage points)", delta, flush=True)


def run_settings(args, root=ROOT):
    """不同权重分目录。续训沿用原配置，兼容先前 alpha=1 的断点。"""
    alpha = args.alpha
    out = args.out
    split_dir = getattr(args, "split_dir", None)
    split_resolved = Path(split_dir).expanduser().resolve() if split_dir is not None else None
    if args.resume and out is None and alpha is None:
        if split_resolved is None:
            candidates = [root / "runs" / name for name in ("joint_a01", "joint_base")]
        else:
            runs_dir = root / "runs"
            split_str = str(split_resolved)
            suffix = f"_{split_resolved.name}"
            candidates = []
            if runs_dir.is_dir():
                for p in sorted(runs_dir.iterdir()):
                    if not p.is_dir():
                        continue
                    cfg_path = p / "config.json"
                    if cfg_path.is_file():
                        try:
                            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        if isinstance(cfg_data, dict) and cfg_data.get("split_dir") == split_str and "alpha" in cfg_data:
                            candidates.append(p)
                    elif p.name.startswith("joint_") and p.name.endswith(suffix):
                        candidates.append(p)
        pending = [p for p in candidates if (p / "last.pt").is_file()
                   and not all((p / f).is_file() for f in ("test.json", "test_repo.json"))]
        if len(pending) > 1:
            raise ValueError("有两份及以上未完成的实验，请用 --out 指定要恢复的目录")
        if pending:
            out = pending[0]
    if alpha is None and args.resume and out is not None:
        cfg = out.expanduser() / "config.json"
        if cfg.is_file():
            alpha = json.loads(cfg.read_text(encoding="utf-8"))["alpha"]
    if alpha is None:
        alpha = DEFAULT_ALPHA
    if out is None:
        name = {0.1: "joint_a01", 1.0: "joint_base"}.get(alpha, f"joint_alpha_{alpha}")
        if split_resolved is not None:
            name = f"{name}_{split_resolved.name}"
        out = root / "runs" / name
    return alpha, out.expanduser().resolve()


def build_config(data, args, split_root, split_extra, torch_version):
    train_sha = split_extra["train_sha256"] if split_extra else hashlib.sha256(
        (Path(split_root) / "train.json").read_bytes()).hexdigest()
    test_sha = split_extra["test_sha256"] if split_extra else hashlib.sha256(
        (Path(split_root) / "test.json").read_bytes()).hexdigest()
    config = dict(data=str(data), seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                  alpha=args.alpha, lr=5e-4, weight_decay=0.01, decay_after=20, gamma=0.1,
                  frames=10, sampling_rate=18, current_seconds=120, torch=torch_version,
                  train_sha256=train_sha, test_sha256=test_sha)
    if split_extra:
        config["split_dir"] = split_extra["split_dir"]
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--split-dir", type=Path, default=None, help="自定义划分目录，含 train.json 与 test.json")
    parser.add_argument("--out", type=Path, help="默认按 alpha 分目录保存实验（自定义划分自动带目录后缀）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--alpha", type=float, help="分类损失系数，新训练默认 0.1，原对照 1.0")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="检查一个训练批次，不保存")
    modes.add_argument("--resume", action="store_true", help="从指定输出目录的 last.pt 恢复")
    args = parser.parse_args()
    try:
        args.alpha, out = run_settings(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.epochs < 1 or args.batch_size < 1 or not (0 < args.alpha < math.inf):
        parser.error("epochs、batch-size、alpha 必须为正且有限")
    if not torch.cuda.is_available():
        parser.error("需要 CUDA，请在服务器上激活 chenhy-torch 环境")
    last = out / "last.pt"
    if args.resume:
        if not last.is_file():
            parser.error(f"未找到 {last}，没有可恢复的完整轮次")
        if all((out / n).is_file() for n in ("test.json", "test_repo.json")):
            parser.error("两次评估均已完成，无需续训")
    elif not args.check and out.exists() and any(out.iterdir()):
        parser.error(f"{out} 非空。续训使用 --resume，新实验使用另一个 --out")
    data = base.find_data(args.data)
    try:
        split_root, split_extra = split_config_fields(data, args.split_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    config = build_config(data, args, split_root, split_extra, str(torch.__version__))
    set_seed(args.seed)
    model = build_joint().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[config["decay_after"]], gamma=config["gamma"])
    print("GPU", torch.cuda.get_device_name(), "parameters", sum(p.numel() for p in model.parameters()))
    print("loss = pixel_CE + alpha * classification_CE", config, flush=True)
    start, history = 0, []
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if config != state["config"]:
            parser.error("参数、环境或数据划分与断点不一致，请核对 config.json")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, history = state["epoch"], state["history"]
        del state
        print("Resume after epoch", start, flush=True)
    else:
        print("Random initialization, no pretrained weights", flush=True)

    train, fixed, repo = make_splits(
        data, split_dir=args.split_dir,
        expected_split_extra=(split_extra if args.split_dir is not None else None),
    )
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        pin_memory=True, num_workers=0)
    if args.check:
        set_seed(args.seed + 1)
        row = one_epoch(model, loader, args.alpha, optimizer, check=True)
        print("one update", row)
        print("metric API check", repo_scores(row))
        print("peak allocated MiB", round(torch.cuda.max_memory_allocated() / 2**20))
        print("CHECK OK - no weights saved", flush=True)
        return

    out.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        # 独占创建，防止两个新进程同时写入同一个实验目录。
        with (out / "config.json").open("x", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    print("Saving to", out, flush=True)
    write_json(out / "history.json", history)
    for epoch in range(start + 1, args.epochs + 1):
        set_seed(args.seed + epoch)
        lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch}/{args.epochs} lr={lr:.6g}", flush=True)
        row = one_epoch(model, loader, args.alpha, optimizer)
        history.append(dict(epoch=epoch, lr=lr, **row))
        print("train", {k: v for k, v in history[-1].items() if k != "gradient_samples"},
              flush=True)
        scheduler.step()
        base.save_checkpoint(dict(epoch=epoch, config=config, model=model.state_dict(),
                                  optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                  history=history), last)
        write_json(out / "history.json", history)
        if epoch % 5 == 0 and epoch < args.epochs:
            base.save_checkpoint(model.state_dict(), out / f"epoch_{epoch:02d}.pth")

    # 只在最后一轮结束后测试，避免用测试集选权重。评估意外中断可用 --resume 补齐。
    base.save_checkpoint(model.state_dict(), out / "final.pth")
    base.save_checkpoint(classification_state(model), out / "classification.pth")
    for ds, protocol, name in ((fixed, "fixed", "test.json"), (repo, "repo", "test_repo.json")):
        if not (out / name).is_file():
            evaluate(model, ds, protocol, config, out / name)
    print("JOINT DONE", out, flush=True)


if __name__ == "__main__":
    main()
