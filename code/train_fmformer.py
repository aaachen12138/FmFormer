"""FmFormer-B 双模态二分类。默认随机初始化，仅 --resume 读取本次训练断点。"""
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from fmformer_splits import apply_custom_split, split_config_fields, validate_splits

ROOT = Path(__file__).resolve().parent


def locate_fmf(root):
    """Python 搜索路径中需要的是 FMF 包的上一级目录。"""
    candidates = (
        root / "FMF-Benchmark-207e6e22",
        root,
        root / "FmFormer-official-207e6e22" / "FMF-Benchmark-207e6e22",
    )
    for parent in candidates:
        package = parent / "FMF"
        model_file = package / "models/VitForViCu.py"
        if not model_file.is_file() or not (package / "datasets/ViCuDataset.py").is_file():
            continue
        # 某些解压副本中第一路注意力被误改成了元组，不能用来训练。
        code = "".join(model_file.read_text(encoding="utf-8").split())
        if "self.stream1=(dim,heads,dim_head,dropout)" in code:
            print(f"跳过 {model_file}，self.stream1 缺少 Attention")
            continue
        return parent
    raise FileNotFoundError(f"在 {root} 下找不到可用的 FMF 源码，请检查两份官方目录或恢复 FMF/。")


def build_model():
    source = locate_fmf(ROOT)
    sys.path.insert(0, str(source))
    print("FMF source:", source / "FMF", flush=True)
    from FMF.models.VitForViCu import ViTForViCu

    return ViTForViCu(
        image_size=64, image_patch_size=8, frames=10, frame_patch_size=2,
        current_patches=240, current_patch_dim=3, num_classes=2,
        dim=96, depth=6, heads=3, dim_head=32, mlp_dim=384, pool="cls",
        additional=True, task="classification",
    )


def one_epoch(model, loader, device, optimizer=None, accumulate=1, limit=None):
    training = optimizer is not None
    model.train(training)
    if training:
        optimizer.zero_grad(set_to_none=True)
    steps = min(len(loader), limit) if limit else len(loader)
    total_loss = torch.zeros((), device=device)
    counts = torch.zeros(4, device=device, dtype=torch.long)
    seen = group_size = 0
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for i, (video, current, y) in enumerate(loader, 1):
            video = video.to(device, non_blocking=True)
            current = current.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).long().reshape(-1)
            logits = model(video, current)
            loss = F.cross_entropy(logits, y, reduction="sum")
            if training:
                loss.backward()
                group_size += len(y)
                if i % accumulate == 0 or i == steps:
                    # 最后一组可能不足 64 条，按实际样本数平均梯度。
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.div_(group_size)
                    # 只检测非有限梯度，不限制梯度大小。
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    group_size = 0
            seen += len(y)
            total_loss += loss.detach()
            idx = y * 2 + logits.detach().argmax(1)
            counts.scatter_add_(0, idx, torch.ones_like(idx))
            if i % 500 == 0:
                print(f"  batch {i}/{steps}  loss={total_loss.item()/seen:.5f}", flush=True)
            if i == steps:
                break
    tn, fp, fn, tp = counts.tolist()
    return dict(n=seen, loss=total_loss.item()/seen, ACC=(tn+tp)/seen,
                F1=2*tp/max(1, 2*tp+fp+fn), FDR=fp/max(1, tn+fp), MDR=fn/max(1, tp+fn),
                TN=tn, FP=fp, FN=fn, TP=tp, seconds=round(time.perf_counter()-start, 2))


def check_update(model, loader, device, optimizer, accumulate):
    # 检查两个输入分支均有更新。此模式不写权重，也不接着做正式训练。
    params = [model.to_patch_embedding1[2].weight, model.to_patch_embedding2[1].weight]
    before = [p.detach().clone() for p in params]
    metrics = one_epoch(model, loader, device, optimizer, accumulate, limit=accumulate)
    delta = [(p.detach()-old).abs().max().item() for p, old in zip(params, before)]
    if not all(np.isfinite(d) and d > 0 for d in delta):
        raise RuntimeError(f"视频或电流分支更新异常 {delta}")
    print("one update", metrics, "max |delta| (video, current)", delta)
    if device.type == "cuda":
        print("peak allocated MiB", round(torch.cuda.max_memory_allocated()/2**20))


def find_data(root):
    base = root.expanduser().resolve()
    candidates = [base, base / "pixel-level", base / "FMFBenchmarkV2/pixel-level",
                  base / "FMFBenchmarkV2/FMFBenchmarkV2/pixel-level"]
    for path in candidates:
        if all((path / f).exists() for f in ("train.json", "test.json", "videos", "currents", "timestamps")):
            return path
    raise FileNotFoundError(f"{base} 下未找到数据。请用 --data 指向含 train.json 的 pixel-level 目录")


def datasets(path, official_test, split_dir=None, *, expected_split_extra=None):
    from FMF.datasets.ViCuDataset import ViCuDataset

    class OrderedDataset(ViCuDataset):
        @staticmethod
        def get_fmf_files(prefix):
            names = sorted(p.stem for p in Path(prefix, "videos").glob("*.mat"))
            return {k: [n + ext for n in names] for k, ext in
                    (("videos", ".mat"), ("currents", ".csv"), ("timestamps", ".csv"))}

        def __getitem__(self, item):
            # 官方读取器会随机替换较早的目标帧。只对这些样本单独处理，
            # 因而无需修改服务器的 ViCuDataset.py，也无需它支持 keep_target。
            if not self.keep_target:
                return super().__getitem__(item)
            offset = item
            for vid, size in enumerate(self.lens):
                if offset < size:
                    frame = self.frame_split[vid][offset]
                    break
                offset -= size
            else:
                raise IndexError(item)
            if frame >= self.num_frames * self.sampling_rate - 1:
                return super().__getitem__(item)

            indices = frame - np.arange(self.num_frames - 1, -1, -1) * self.sampling_rate
            clip = self.videos[vid][np.maximum(indices, 0)].transpose(1, 0, 2, 3).astype(np.float32)
            label = np.int64(self.labels[vid][frame])
            times = self.cur_times[vid]
            end = times.index(self.video_times[vid][frame]) + 1
            history = times[max(0, end - self.current_seconds):end]
            current = np.asarray([self.currents[vid][t] for t in history], dtype=np.float32).reshape(-1, 3)
            count = 2 * self.current_seconds
            if len(current) < count:
                current = current[np.linspace(0, len(current) - 1, count).astype(np.int32)]
            if self.mode == "train":
                clip, label = self.Flip(clip, label)
            return clip, current, label

    print("Loading", path, flush=True)
    train = OrderedDataset("train", str(path), num_frames=10, sampling_rate=18,
                           current_seconds=120, task="classification")
    train.keep_target = True
    # 测试集共享原始视频、电流和时间戳，使用独立的测试索引并关闭增强。
    test = copy.copy(train)
    test.mode = "test"
    test.keep_target = not official_test
    test.frame_split = train.get_frame_split("test", str(path), train.fmf_files)
    test.lens = [len(ids) for ids in test.frame_split]
    if split_dir is not None:
        actual_extra = apply_custom_split(train, test, split_dir,
                                          repo_train=False, repo_test=bool(official_test))
        if expected_split_extra is not None and actual_extra != expected_split_extra:
            raise ValueError("加载数据集期间自定义划分文件发生变化，请重新启动")
    else:
        validate_splits(train.fmf_files["videos"], list(map(len, train.videos)),
                        train.frame_split, test.frame_split)
    for name, a, b in zip(train.fmf_files["videos"], train.frame_split, test.frame_split):
        print(name, "train", len(a), "test", len(b), flush=True)
    print("total train", len(train), "test", len(test), flush=True)
    return train, test


def resolve_out_dir(out_arg, split_root=None, *, default_root=ROOT):
    if out_arg is not None:
        return Path(out_arg).expanduser().resolve()
    name = "base_cls" if split_root is None else f"base_cls_{Path(split_root).name}"
    return (Path(default_root) / "runs" / name).resolve()


def build_config(data, args, split_extra):
    config = dict(data=str(data), seed=args.seed, batch_size=args.batch_size,
                  effective_batch=64, lr=5e-4, weight_decay=0.01, sampling_rate=18,
                  official_test=args.official_test)
    if split_extra:
        config.update(split_extra)
    return config


def save_checkpoint(obj, dest):
    temp = dest.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--split-dir", type=Path, default=None, help="自定义划分目录，含 train.json 与 test.json")
    parser.add_argument("--out", type=Path, default=None, help="默认输出到 runs/base_cls（自定义划分自动带目录后缀）")
    parser.add_argument("--batch-size", type=int, default=16, help="单次前向样本数，自动累积到 64")
    parser.add_argument("--epochs", type=int, default=30, help="总轮数，含已经完成的轮次")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--official-test", action="store_true", help="测试时沿用官方的早期帧随机替换")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="从输出目录的 last.pt 继续")
    mode.add_argument("--check", action="store_true", help="仅用真实训练样本更新一次，不保存")
    args = parser.parse_args()
    if args.batch_size < 1 or 64 % args.batch_size or args.epochs < 1:
        parser.error("batch-size 必须为 64 的正因数，epochs 必须为正整数")
    if not torch.cuda.is_available():
        parser.error("未检测到 CUDA，请在服务器 GPU 环境运行")
    device = torch.device("cuda")
    print("PyTorch", torch.__version__, "GPU", torch.cuda.get_device_name(0))
    data = find_data(args.data)
    try:
        split_root, split_extra = split_config_fields(data, args.split_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    out = resolve_out_dir(args.out, split_root if args.split_dir is not None else None)
    last = out / "last.pt"
    if args.resume and not last.is_file():
        parser.error(f"未找到断点 {last}")
    if not args.resume and not args.check and out.exists() and any(out.iterdir()):
        parser.error("输出目录非空，请改用新的 --out 或用 --resume 继续训练")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20], gamma=0.1)
    accumulate = 64 // args.batch_size
    config = build_config(data, args, split_extra)
    print("parameters", sum(p.numel() for p in model.parameters()), config, flush=True)
    start, history = 0, []
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            parser.error("配置与断点不符，请使用原来的路径、批量、随机种子和测试模式")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, history = state["epoch"], state["history"]
        if start > args.epochs:
            parser.error("指定的总轮数小于断点已完成轮数")
        print("Resume after epoch", start)
    else:
        print("Random initialization, no pretrained weights")

    train, test = datasets(data, args.official_test, split_dir=args.split_dir,
                           expected_split_extra=(split_extra if args.split_dir is not None else None))
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=0)
    if args.check:
        check_update(model, loader, device, optimizer, accumulate)
        return
    out.mkdir(parents=True, exist_ok=True)
    print("Saving to", out, flush=True)
    for epoch in range(start + 1, args.epochs + 1):
        # 每轮重新设置打乱和翻转的种子，中断后可从下一轮继续。
        random.seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch}/{args.epochs} lr={lr:.6g}", flush=True)
        row = one_epoch(model, loader, device, optimizer, accumulate)
        history.append(dict(epoch=epoch, lr=lr, **row))
        print("train", history[-1], flush=True)
        scheduler.step()
        save_checkpoint(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), config=config, history=history), last)
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    save_checkpoint(model.state_dict(), out / "final.pth")
    random.seed(0)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=0)
    metrics = one_epoch(model, test_loader, device)
    print("test", metrics)
    (out / "test.json").write_text(json.dumps(dict(epoch=args.epochs, config=config, metrics=metrics),
                                              indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
