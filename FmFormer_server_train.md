# FmFormer 按天划分正式训练与评估执行手册（GPU5880 · 终版）

- **服务器目录**：`/data/chenhy/pytorch-learning/FmFormer`
- **运行环境**：`conda activate chenhy-torch`（PyTorch `2.7.1+cu128`，GPU `RTX 5880 Ada 48GB`）
- **数据划分**：`splits/day_test_4-20`（训练集 `4-19` + `5-10` 共 **179,984** 帧，测试集 `4-20` 共 **89,937** 帧；原 `FMFBenchmarkV2/pixel-level/{train,test}.json` 与 `FMF/` 保持不变）
- **硬性约定**：
  1. **不修改已验证通过的代码与超参数**；
  2. **严格串行执行**（单进程跑完一组并通过自动完整性门禁后，再启动下一组）；
  3. **任一步骤失败立即中止队列**，完整保留日志与断点，绝不覆盖历史实验目录（`runs/base_cls`、`runs/joint_a01`、`runs/joint_a10`）。

---

## 1. 确认后的实验方案

### 1.1 执行顺序、超参与输出目录

所有超参严格对齐历史原划分实验，仅将划分切换为 `--split-dir splits/day_test_4-20`：

| 顺序 | 实验步骤 | 入口脚本与关键参数 | 固定超参（与历史实验一致） | 输出目录 | 日志文件 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1a** | 纯分类 Baseline 训练 | `train_fmformer.py`（`--batch-size 16`，自动 ×4 累积至等效 batch 64） | `seed=42`, `epochs=30`, `AdamW(lr=5e-4, wd=0.01)`, `MultiStepLR(milestone=20, gamma=0.1)`, `frames=10`, `sampling_rate=18`, `current_seconds=120`, 随机初始化 | `runs/base_cls_day_test_4-20` | `logs/cls_day_4-20.log` |
| **1b** | 纯分类双协议评估 | `compare_fmformer.py --scratch runs/base_cls_day_test_4-20/final.pth --seed 42` | 同一 `splits/day_test_4-20`；补齐 `repo` 协议结果并核对 `fixed` 混淆矩阵一致 | `runs/compare/<时间戳>/` | `logs/cls_day_4-20.log` |
| **2** | 联合训练 `α=0.1` | `train_joint.py --alpha 0.1`（`--batch-size 64`） | 同上（每轮 2,813 batch，末批 16 样本；`loss = pix_CE + 0.1 * cls_CE`） | `runs/joint_a01_day_test_4-20` | `logs/joint_a01_day_4-20.log` |
| **3** | 联合训练 `α=1.0` | `train_joint.py --alpha 1.0`（`--batch-size 64`） | 同上（每轮 2,813 batch，末批 16 样本；`loss = pix_CE + 1.0 * cls_CE`） | `runs/joint_a10_day_test_4-20` | `logs/joint_a10_day_4-20.log` |

### 1.2 评估协议与重点关注指标

- **主对比口径**：**`fixed` 协议**在 `4-20` 全部 **89,937** 帧上的表现（逐帧无随机替换）；同时完整保留 **`repo` 协议**结果（89,937 位置 / 89,758 不同帧）。
- **重点评判指标（避免仅凭 ACC 误判）**：
  - 4-20 炉次正常帧占比高（历史 4-20 测试切片中异常占比仅约 4.16%，全部预测正常 ACC 也可高达 ~95.8%），因此**严禁仅凭 `ACC` 判断模型优劣**；
  - 跨天泛化对比优先关注：
    - **异常召回率（`Recall = 1 - MDR = TP / (TP + FN)`）↑** 与 **漏报率（`MDR`）↓**
    - **分类 `F1` ↑** 与 **误报率（`FDR`）↓**（配合原始 `TN / FP / FN / TP` 计数）
    - **像素级 `IoU_anomaly` ↑**、`fg_recall` ↑ 与 `mIoU` ↑（联合训练组，观察分割头是否退化为全背景预测）
- **关于 `released` 公开权重**：`compare_fmformer.py` 中的 `released` 权重曾在含 4-20 的官方划分上训练，**仅用于流程一致性校验，不纳入跨天泛化性能对比**。

### 1.3 历史基线参考（原同炉次划分 `fixed`）

| 历史基线 | 范围 | ACC ↑ | F1 ↑ | Recall ↑ | MDR ↓ | FDR ↓ | mIoU ↑ | IoU_anomaly ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `runs/base_cls` | 全量 55,000 | 95.004% | 95.195% | 93.588% | 6.412% | 3.407% | — | — |
| `runs/base_cls` | 4-20 单炉次（16,500） | 94.82% | — | **0.58%** (4/686) | **99.42%** | — | — | — |
| `runs/joint_a01` | 全量 55,000 | 97.533% | 97.633% | 96.228% | 3.772% | 1.003% | 87.125% | 74.366% |
| `runs/joint_a01` | 4-20 单炉次（16,500） | 95.745% | **21.826%** | **14.286%** (98/686) | **85.714%** | 0.721% | 53.055% | **6.119%** |
| `runs/joint_a10` | 全量 55,000 | 94.516% | 94.744% | 93.460% | 6.540% | 4.299% | 84.305% | — |

---

## 2. 启动前检查（执行队列前必跑）

```bash
cd /data/chenhy/pytorch-learning/FmFormer
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate chenhy-torch

mkdir -p logs

# 1. 确认当前无训练或对照进程在运行
pgrep -af '[t]rain_fmformer.py|[t]rain_joint.py|[c]ompare_fmformer.py' || echo "NO RUNNING TRAIN PROCESS"

# 2. 确认 GPU 空闲与磁盘空间充足
nvidia-smi
df -h /data/chenhy/pytorch-learning/FmFormer

# 3. 确认三个目标输出目录不存在（防止误覆写），且按天划分校验通过
ls -d runs/base_cls_day_test_4-20 runs/joint_a01_day_test_4-20 runs/joint_a10_day_test_4-20 2>/dev/null || echo "TARGET DIRS CLEAN"
python -c "from fmformer_splits import split_config_fields; print(split_config_fields('FMFBenchmarkV2/pixel-level', 'splits/day_test_4-20'))"
```

---

## 3. 一键串行后台队列（含每组完成后自动完整性门禁）

本队列严格按 **实验 1（纯分类 + `compare_fmformer.py`）→ 门禁 1 → 实验 2（联合 `α=0.1`）→ 门禁 2 → 实验 3（联合 `α=1.0`）→ 门禁 3 & 终检** 顺序运行。任意训练、评估或门禁断言失败会因 `set -euo pipefail` 立即中止，保留已有日志与断点，不启动后续实验。

```bash
cd /data/chenhy/pytorch-learning/FmFormer
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate chenhy-torch

nohup bash -c '
set -euo pipefail

check_stage() {
  local stage="$1"
  python - "$stage" <<'\''PYEOF'\''
import hashlib, json, math, pathlib, sys

stage = sys.argv[1]
assert hashlib.sha256(pathlib.Path("FMFBenchmarkV2/pixel-level/train.json").read_bytes()).hexdigest() == "4365766fad14bd9b5a260f1eb598ee3f723ded534afdac190041668f9401f3d8"
assert hashlib.sha256(pathlib.Path("FMFBenchmarkV2/pixel-level/test.json").read_bytes()).hexdigest() == "445e784071dd4a41442e91a3a4685ba8cf310d3f3976362652effa12020c8d2b"

meta = json.loads(pathlib.Path("splits/day_test_4-20/split_meta.json").read_text(encoding="utf-8"))
tr_sha, te_sha = meta["train_sha256"], meta["test_sha256"]

def assert_all_finite(obj, ctx):
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite value in {ctx}: {obj}"
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_all_finite(item, f"{ctx}[{idx}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{ctx}.{k}")

def check_history(path):
    hist = json.loads(path.read_text(encoding="utf-8"))
    assert len(hist) == 30, f"{path}: expected 30 epochs, got {len(hist)}"
    for i, row in enumerate(hist, 1):
        ep, n = row.get("epoch"), row.get("n")
        assert ep == i, f"{path}: epoch mismatch {ep} != {i}"
        assert n == 179984, f"{path}: epoch {i} n={n} != 179984"
    assert_all_finite(hist, str(path))

if stage == "exp1":
    d = pathlib.Path("runs/base_cls_day_test_4-20")
    for f in ("final.pth", "last.pt", "history.json", "test.json"):
        assert (d / f).is_file(), f"Missing {d / f}"
    check_history(d / "history.json")
    t = json.loads((d / "test.json").read_text(encoding="utf-8"))
    assert_all_finite(t, str(d / "test.json"))
    assert t["epoch"] == 30 and t["metrics"]["n"] == 89937
    assert t["config"]["train_sha256"] == tr_sha and t["config"]["test_sha256"] == te_sha

    scratch_path = str((d / "final.pth").resolve())
    cmp_files = sorted(pathlib.Path("runs/compare").glob("*/comparison.json"))
    matched = [
        p for p in cmp_files
        if json.loads(p.read_text(encoding="utf-8")).get("weights", {}).get("scratch", {}).get("path") == scratch_path
    ]
    assert matched, f"Missing comparison.json for {scratch_path}"
    cmp_path = matched[-1]
    cmp_data = json.loads(cmp_path.read_text(encoding="utf-8"))
    assert_all_finite(cmp_data, str(cmp_path))
    assert cmp_data["split"]["n"] == 89937
    assert cmp_data["split"]["train_sha256"] == tr_sha and cmp_data["split"]["test_sha256"] == te_sha
    assert cmp_data.get("same_confusion_as_previous_run") is True
    for proto in ("fixed", "repo"):
        p_res = cmp_data[proto]
        assert p_res["scratch"]["n"] == 89937
        assert list(p_res["by_video"].keys()) == ["SaveToAvi-4-20-1_13_52-6002.mat"]
        assert p_res["by_video"]["SaveToAvi-4-20-1_13_52-6002.mat"]["scratch"]["n"] == 89937
    print(f"GATE EXP1 PASSED ({cmp_path})", flush=True)

elif stage in ("exp2", "exp3"):
    out_dir, expected_alpha = (
        ("runs/joint_a01_day_test_4-20", 0.1) if stage == "exp2" else ("runs/joint_a10_day_test_4-20", 1.0)
    )
    d = pathlib.Path(out_dir)
    for f in ("config.json", "history.json", "last.pt", "final.pth", "classification.pth",
              "epoch_05.pth", "epoch_10.pth", "epoch_15.pth", "epoch_20.pth", "epoch_25.pth",
              "test.json", "test_repo.json"):
        assert (d / f).is_file(), f"Missing {d / f}"
    check_history(d / "history.json")
    for proto_file in ("test.json", "test_repo.json"):
        res = json.loads((d / proto_file).read_text(encoding="utf-8"))
        assert_all_finite(res, str(d / proto_file))
        assert res["epoch"] == 30 and res["config"]["alpha"] == expected_alpha
        assert res["config"]["train_sha256"] == tr_sha and res["config"]["test_sha256"] == te_sha
        m = res["metrics"]
        assert m["n"] == 89937
        assert list(m["by_furnace"].keys()) == ["SaveToAvi-4-20-1_13_52-6002.mat"]
        assert m["by_furnace"]["SaveToAvi-4-20-1_13_52-6002.mat"]["n"] == 89937
    print(f"GATE {stage.upper()} PASSED ({out_dir})", flush=True)
PYEOF
}

echo "=== [1/3] START base_cls_day_test_4-20 $(date) ==="
python -u train_fmformer.py \
  --split-dir splits/day_test_4-20 \
  --out runs/base_cls_day_test_4-20 \
  --batch-size 16 --epochs 30 --seed 42 \
  >> logs/cls_day_4-20.log 2>&1
python -u compare_fmformer.py \
  --split-dir splits/day_test_4-20 \
  --scratch runs/base_cls_day_test_4-20/final.pth \
  --seed 42 \
  >> logs/cls_day_4-20.log 2>&1
check_stage exp1

echo "=== [2/3] START joint_a01_day_test_4-20 $(date) ==="
python -u train_joint.py \
  --split-dir splits/day_test_4-20 \
  --out runs/joint_a01_day_test_4-20 \
  --alpha 0.1 --batch-size 64 --epochs 30 --seed 42 \
  >> logs/joint_a01_day_4-20.log 2>&1
check_stage exp2

echo "=== [3/3] START joint_a10_day_test_4-20 $(date) ==="
python -u train_joint.py \
  --split-dir splits/day_test_4-20 \
  --out runs/joint_a10_day_test_4-20 \
  --alpha 1.0 --batch-size 64 --epochs 30 --seed 42 \
  >> logs/joint_a10_day_4-20.log 2>&1
check_stage exp3

echo "=== ALL 3 EXPERIMENTS AND GATES PASSED $(date) ==="
' >> logs/day_split_queue.log 2>&1 &
echo "QUEUE PID=$!"
```

---

## 4. 日志监控与进度查看

```bash
# 1. 查看队列与当前训练进程
pgrep -af 'day_split_queue|[t]rain_fmformer.py|[t]rain_joint.py|[c]ompare_fmformer.py'

# 2. 查看队列总控日志（阶段切换与每组 GATE PASSED 信息）
tail -f logs/day_split_queue.log

# 3. 查看各实验详细训练日志（Ctrl+C 退出查看，不影响后台进程）
tail -f logs/cls_day_4-20.log
tail -f logs/joint_a01_day_4-20.log
tail -f logs/joint_a10_day_4-20.log

# 4. 一键查看三组已完成轮次与产出文件
python -c "
import json, pathlib
for d in ('runs/base_cls_day_test_4-20', 'runs/joint_a01_day_test_4-20', 'runs/joint_a10_day_test_4-20'):
    p = pathlib.Path(d)
    hist = p / 'history.json'
    n = len(json.loads(hist.read_text())) if hist.is_file() else 0
    done = [f for f in ('final.pth', 'test.json', 'test_repo.json') if (p / f).is_file()]
    print(f'{d:32} epochs={n:2d}/30  files={done}')
"

# 5. 查看 GPU 利用率与显存
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv
```

---

## 5. 断点恢复策略与异常处理

### 5.1 中断后如何续跑（不重训已完成实验）

先确认旧进程已彻底退出（`pgrep -af` 无输出），查看 `logs/day_split_queue.log` 定位中断在第几组：

- **若已有 `last.pt`（已完成 ≥ 1 轮）**：对该组显式传入原 `--split-dir`、`--out` 和 `--resume` 续跑（未完成轮次自动重跑；满 30 轮则仅补跑未完成的评估）：
  ```bash
  # 实验 1 续训（训练完成后若尚未生成 comparison.json，再补跑 compare_fmformer.py）
  python -u train_fmformer.py --resume \
    --split-dir splits/day_test_4-20 --out runs/base_cls_day_test_4-20 \
    --batch-size 16 --epochs 30 --seed 42 >> logs/cls_day_4-20.log 2>&1

  # 实验 2 续训
  python -u train_joint.py --resume \
    --split-dir splits/day_test_4-20 --out runs/joint_a01_day_test_4-20 \
    --alpha 0.1 --batch-size 64 --epochs 30 --seed 42 >> logs/joint_a01_day_4-20.log 2>&1

  # 实验 3 续训
  python -u train_joint.py --resume \
    --split-dir splits/day_test_4-20 --out runs/joint_a10_day_test_4-20 \
    --alpha 1.0 --batch-size 64 --epochs 30 --seed 42 >> logs/joint_a10_day_4-20.log 2>&1
  ```
- **若首轮未跑完（无 `last.pt`）**：先查明日志中的报错原因，仅清理该半成品新目录（严禁触碰历史 `runs/base_cls`、`runs/joint_a01`、`runs/joint_a10`）后再从该组启动，并接续未执行的后续实验。
- **若实验 1 训练完但在 `compare_fmformer.py` 中断**：直接补跑 `compare_fmformer.py --split-dir splits/day_test_4-20 --scratch runs/base_cls_day_test_4-20/final.pth --seed 42`，再继续实验 2 和 3。

### 5.2 常见异常处理

| 异常现象 | 处理规则 |
| :--- | :--- |
| `FloatingPointError` / `non-finite` 梯度或 `NaN` | 队列自动中止；保留完整日志与 `last.pt`，**不要私自修改学习率、裁剪或超参**，记录出现轮次与步数后汇报。 |
| CUDA OOM | 检查 `nvidia-smi` 是否有其他占用；**禁止调小 `--batch-size`**（会改变 BatchNorm 统计量与更新次数），待显存释放后用 `--resume` 恢复。 |
| `配置与断点不符` | 检查 `--split-dir`、`--out`、`--alpha`、`--batch-size`、`--seed`、`--epochs` 是否与 `<out>/config.json` 一致，确认 `splits/day_test_4-20` 未被改动。 |
| 某组门禁断言失败 | 立即停止后续实验，检查对应 `history.json` / `test.json` / `comparison.json` 原始报错并汇报。 |
| `pred_fg` 长期接近 0% 且 `IoU_anomaly ≈ 0` | 属于模型跨天表现观察，记录现象并保持跑完 30 轮，不中途改代码或调参。 |

---

## 6. 最终全量验收脚本与指标汇总

全部 3 组跑完后，运行以下只读验收脚本（检查全部 30 轮样本数、递归检查所有 JSON 无 `NaN/Inf`、核验 `comparison.json` 与 `test.json`/`test_repo.json`、核验原始划分零改动，并按**异常召回率、MDR、F1、IoU_anomaly** 优先打印汇总表）：

```bash
cd /data/chenhy/pytorch-learning/FmFormer
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate chenhy-torch

python - <<'PYEOF'
import hashlib, json, math, pathlib

# 1. 原数据不可变核验
assert hashlib.sha256(pathlib.Path("FMFBenchmarkV2/pixel-level/train.json").read_bytes()).hexdigest() == "4365766fad14bd9b5a260f1eb598ee3f723ded534afdac190041668f9401f3d8"
assert hashlib.sha256(pathlib.Path("FMFBenchmarkV2/pixel-level/test.json").read_bytes()).hexdigest() == "445e784071dd4a41442e91a3a4685ba8cf310d3f3976362652effa12020c8d2b"

meta = json.loads(pathlib.Path("splits/day_test_4-20/split_meta.json").read_text(encoding="utf-8"))
tr_sha, te_sha = meta["train_sha256"], meta["test_sha256"]

def assert_all_finite(obj, ctx):
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite in {ctx}: {obj}"
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_all_finite(v, f"{ctx}[{i}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{ctx}.{k}")

def check_history(path):
    hist = json.loads(path.read_text(encoding="utf-8"))
    assert len(hist) == 30, f"{path}: {len(hist)} epochs"
    for i, row in enumerate(hist, 1):
        assert row["epoch"] == i and row["n"] == 179984, f"{path} ep={row.get('epoch')} n={row.get('n')}"
    assert_all_finite(hist, str(path))

def fmt_row(label, proto, m, seg=False):
    recall = 1.0 - m["MDR"]
    iou_a = f"{m['IoU_anomaly']:.2%}" if seg else "N/A"
    miou = f"{m['mIoU']:.2%}" if seg else "N/A"
    fg_rec = f"{m['fg_recall']:.2%}" if seg else "N/A"
    print(f"{label:28} | {proto:5} | Recall={recall:6.2%} | MDR={m['MDR']:6.2%} | F1={m['F1']:6.2%} | "
          f"FDR={m['FDR']:6.2%} | ACC={m['ACC']:6.2%} | IoU_anom={iou_a:7} | mIoU={miou:7} | fg_rec={fg_rec:7} | "
          f"TP={m['TP']} FN={m['FN']} FP={m['FP']} TN={m['TN']}")

# 2. 校验实验 1 + comparison.json
cls_dir = pathlib.Path("runs/base_cls_day_test_4-20")
for f in ("final.pth", "last.pt", "history.json", "test.json"):
    assert (cls_dir / f).is_file(), f"Missing {cls_dir / f}"
check_history(cls_dir / "history.json")
cls_test = json.loads((cls_dir / "test.json").read_text(encoding="utf-8"))
assert_all_finite(cls_test, str(cls_dir / "test.json"))
assert cls_test["epoch"] == 30 and cls_test["metrics"]["n"] == 89937
assert cls_test["config"]["train_sha256"] == tr_sha and cls_test["config"]["test_sha256"] == te_sha

scratch_path = str((cls_dir / "final.pth").resolve())
cmp_matches = [
    p for p in sorted(pathlib.Path("runs/compare").glob("*/comparison.json"))
    if json.loads(p.read_text(encoding="utf-8")).get("weights", {}).get("scratch", {}).get("path") == scratch_path
]
assert cmp_matches, f"Missing comparison.json for {scratch_path}"
cmp_path = cmp_matches[-1]
cmp_data = json.loads(cmp_path.read_text(encoding="utf-8"))
assert_all_finite(cmp_data, str(cmp_path))
assert cmp_data["split"]["n"] == 89937
assert cmp_data["split"]["train_sha256"] == tr_sha and cmp_data["split"]["test_sha256"] == te_sha
assert cmp_data.get("same_confusion_as_previous_run") is True
for proto in ("fixed", "repo"):
    assert cmp_data[proto]["scratch"]["n"] == 89937
    assert list(cmp_data[proto]["by_video"].keys()) == ["SaveToAvi-4-20-1_13_52-6002.mat"]

print("=== DAY-SPLIT 4-20 SUMMARY (Focus: Recall / MDR / F1 / IoU_anomaly) ===")
fmt_row("base_cls_day_test_4-20", "fixed", cls_test["metrics"], seg=False)
fmt_row("base_cls_day_test_4-20", "repo", cmp_data["repo"]["scratch"], seg=False)

# 3. 校验实验 2 & 3
for out_dir, alpha in (("runs/joint_a01_day_test_4-20", 0.1), ("runs/joint_a10_day_test_4-20", 1.0)):
    d = pathlib.Path(out_dir)
    for f in ("config.json", "history.json", "last.pt", "final.pth", "classification.pth",
              "epoch_05.pth", "epoch_10.pth", "epoch_15.pth", "epoch_20.pth", "epoch_25.pth",
              "test.json", "test_repo.json"):
        assert (d / f).is_file(), f"Missing {d / f}"
    check_history(d / "history.json")
    for proto, fname in (("fixed", "test.json"), ("repo", "test_repo.json")):
        res = json.loads((d / fname).read_text(encoding="utf-8"))
        assert_all_finite(res, str(d / fname))
        assert res["epoch"] == 30 and res["config"]["alpha"] == alpha
        assert res["config"]["train_sha256"] == tr_sha and res["config"]["test_sha256"] == te_sha
        m = res["metrics"]
        assert m["n"] == 89937
        assert list(m["by_furnace"].keys()) == ["SaveToAvi-4-20-1_13_52-6002.mat"]
        assert m["by_furnace"]["SaveToAvi-4-20-1_13_52-6002.mat"]["n"] == 89937
        fmt_row(pathlib.Path(out_dir).name, proto, m, seg=True)

print(f"comparison.json verified: {cmp_path}")
print("FINAL VERIFICATION PASSED (ALL 30 EPOCHS, NO NaN/Inf, ORIGINAL DATA UNTOUCHED)")
PYEOF
```

### 最终交付回报清单（请 Codex 完成后逐项回报）
- [ ] 三组实验起止时间与总耗时（核对队列全程顺序执行、无中途跳过）
- [ ] 上述最终验收脚本的完整汇总输出表（重点呈现 `Recall`、`MDR`、`F1`、`FDR`、`IoU_anomaly`、`fg_recall`、`mIoU`、`ACC` 及 `TP/FN/FP/TN`）
- [ ] `comparison.json` 路径及 `same_confusion_as_previous_run == True` 确认（注明 `released` 不作跨天泛化对比）
- [ ] 三组全部 30 轮 `n = 179,984`、无 `NaN/Inf`、原 `pixel-level/{train,test}.json` 与历史实验目录未被改动的确认结果
