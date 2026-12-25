# FmFormer 数据集按天（炉次）划分代码设计思路（v2 · 审核修订版）

- **划分目标**：`4-19` 与 `5-10` 作为训练集（共 **179,984** 帧），`4-20` 作为测试集（共 **89,937** 帧）
- **选定方案**：方案 A（v2）—— 独立生成 JSON 划分目录 + 各入口新增 `--split-dir` 参数 + 原生 `ViCuDataset` 覆写 `frame_split`/`lens`（零动态局部类、零改动 `FMF/`）
- **兼容范围**：train_fmformer.py（纯分类）、train_joint.py（联合训练）、compare_fmformer.py（权重对照）；第一版按 YAGNI 暂缓 `--link-data`
- **修订说明**：已结合 `FmFormer_day_split_review.md` 与本地源码/数据逐条核实修订

---

## 1. 现状、数据实测与约束

### 1.1 本地生效源码基线

1. FMF/datasets/ViCuDataset.py（204 行）：`train_fmformer.locate_fmf()` 跳过 `FmFormer-official-207e6e22/...` 中存在 `stream1` 缺陷的副本，实际加载根目录 `FMF/`。本地版在 L54 已含 `not getattr(self, 'keep_target', False)` 开关。
2. train_fmformer.py（268 行）
3. train_joint.py（489 行）
4. compare_fmformer.py（179 行）

### 1.2 数据规模与实测核对

已对 `FMFBenchmarkV2/FMFBenchmarkV2/pixel-level/` 全部原始文件实测核对（3 个 `timestamps/*.csv` 无 BOM、表头均为 `['time']`、空行数为 `0`；3 个 `currents/*.csv` 均存在、数据行为偶数且缺失时间戳数为 `0`；原 `train.json` 与 `test.json` 互斥且并集严格等于 `range(N)`，SHA256 与 `runs/joint_a01/config.json` 逐字一致）：

| 完整 JSON 键 | 日期标识 | 总帧数 | 原始训练 / 测试 | 按天训练目标帧 | 按天测试目标帧 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `SaveToAvi-4-19-21_40_52-6002.mat` | `4-19` | 31,826 | 20,826 / 11,000 | `0..31,825` | `[]` |
| `SaveToAvi-4-20-1_13_52-6002.mat` | `4-20` | 89,937 | 73,437 / 16,500 | `[]` | `0..89,936` |
| `SaveToAvi-5-10-21_30_52-6001.mat` | `5-10` | 148,158 | 120,658 / 27,500 | `0..148,157` | `[]` |
| **合计** | 3 炉次 | **269,921** | 214,921 / 55,000 | **179,984** | **89,937** |

> 两个 JSON 均必须保留全部 3 个 `.mat` 键名（未入选炉次为 `[]`）。官方读取器仍会加载全部 3 个炉次的原始视频、标签、电流与时间戳。

### 1.3 测试协议与实际返回帧口径

当 `num_frames=10, sampling_rate=18` 时，早期帧阈值为 `T = num_frames * sampling_rate - 1 = 179`：

- **`fixed` 协议**（`train_fmformer.py` 默认、`train_joint.py` 的 `FixedFrames`、`compare_fmformer.py` 的 `fixed`）：保留 JSON 全部目标帧，`< 179` 时向前补第 0 帧。4-20 测试集覆盖全部 **89,937 个位置 / 89,937 个不同目标帧**（`0..89,936`）。
- **`repo` / `--official-test` 协议**（`keep_target=False`）：ViCuDataset.py L54-L55 将帧号 `< 179` 的位置替换为 `random.randint(179, ln - 1)`。4-20 测试集总评估样本数仍为 **89,937**，其中 179 个早期位置被替换，实际覆盖 **89,758 个不同目标帧**（`179..89,936`）。
- **稀疏/短列表防呆**：官方替换直接将随机值当作视频帧号且上界为 `ln - 1`。因此**自定义 `--split-dir` 模式下**，凡启用官方替换路径且存在含早期帧（`< T`）的非空测试炉次，必须校验该列表为完整连续 `list(range(len(video)))` 且 `len(video) > T`（此约束仅作用于自定义模式，不拒绝旧划分）。

### 1.4 现有代码拦截点（核实清单）

1. **硬编码样本数**：`train_joint.py`（L119）与 `compare_fmformer.py`（L54、L78）写死 `(214921, 55000)`。
2. **0 样本炉次按炉次评估报错**：`train_joint.py`（L307-L308）的 `scores()` 与 `compare_fmformer.py`（L111-L113）的 `summarize()` 收到 `len == 0` 切片会抛 `ValueError`。
3. **空列表边界防呆**：`min(a + b)` 在某炉次双侧均为空时会抛异常；同时需补齐列表内去重与 `type(i) is int` 检查。
4. **多 worker `pickle` 限制**：`train_joint.py` 的 `repo` 评估使用 `num_workers=2`（L347-L348），不得在函数内定义动态局部子类（`spawn` 下无法被 pickle）。
5. **已核实排除的风险**：`FixedFrames` 与 `OrderedDataset` 均为逐段减法（无 `bisect_left` 重复边界问题）；`train_joint.py` 评估 `drop_last=False`（89,937 / 64 = 1,406 批，末批 17 行，L296 硬检查全量遍历）；`probe_steps` 为轮内计数且 `gradient_summary` 动态遍历不强取第 3,000 步；所有指标分母均有 `max(1, ...)` 或 `1e-5/1e-6` 防除零保护。

---

## 2. 总体架构（方案 A · v2）

```mermaid
flowchart LR
    RAW["原始数据目录 pixel-level/ (videos, currents, timestamps, 原JSON)"] --> GEN["make_day_split.py (纯标准库, 严审后原子写盘)"]
    GEN --> SPLIT["splits/day_test_4-20/ (train.json, test.json, split_meta.json)"]
    RAW --> BASE["原生 ViCuDataset / OrderedDataset"]
    SPLIT --> HELPER["共享工具 (resolve_split_dir / load_frame_split / validate_splits)"]
    HELPER --> BASE
    BASE --> CLS["train_fmformer.py (--split-dir)"]
    BASE --> JOINT["train_joint.py (--split-dir)"]
    BASE --> CMP["compare_fmformer.py (--split-dir)"]
```

### 核心设计原则

- **零改动 `FMF/` 且 100% 可序列化**：不创建函数内局部子类；先实例化原生 `ViCuDataset`，再通过纯函数 `load_frame_split()` 替换 `frame_split` 与 `lens`（已核实 `ViCuDataset.__init__` 除设置 `lens` 外不消费 `frame_split`）。`repo` 协议保持纯原生 `FMF.datasets.ViCuDataset` 实例，兼容 `fork` 与 `spawn`。
- **严格区分默认模式与自定义模式**：始终以原始命令行参数 `args.split_dir is not None` 判定模式，不传参数时默认逻辑、`config` 字典键/值/类型与历史 `--resume` 断点 100% 不变。
- **跨平台零软链接**：第一版暂缓 `--link-data`，仅输出标准 JSON 与 `split_meta.json`。

---

## 3. 分模块代码思路

### 3.1 模块一：独立划分生成脚本 `make_day_split.py`（纯 Python 标准库）

**命令行接口**：
```bash
python make_day_split.py \
  --data FMFBenchmarkV2/FMFBenchmarkV2/pixel-level \
  --train-days 4-19 5-10 \
  --test-days 4-20 \
  --out splits/day_test_4-20
# 可选：--allow-unassigned（允许部分日期不分配）、--force（允许覆盖已有输出）
```

**先全检、后原子写盘流程**：
1. **输出路径防护**：强制校验 `out.resolve() != data.resolve()`（禁止覆盖原始 `pixel-level/`）；未传 `--force` 时，若 `--out` 已含 `train.json`、`test.json` 或 `split_meta.json` 直接报错退出。
2. **严格文件名与日期解析**：
   - 仅扫描 `sorted(Path(data, "videos").glob("*.mat"))`；
   - 使用严格正则 `^SaveToAvi-(\d{1,2})-(\d{1,2})-\d+_\d+_\d+-\d+\.mat$` 解析月、日并归一化为 `f"{int(m)}-{int(d)}"`（兼容用户输入 `04-20` 或 `4-20`）；
   - 遇到无法识别的 `.mat` 文件（如备份副本 `SaveToAvi-4-20-copy.mat`）直接报错，防止静默误收或漏收。
3. **日期规则校验**：
   - `--train-days` 与 `--test-days` 归一化后均非空且无交集；
   - 每个传入日期必须至少命中一个炉次文件；
   - 默认要求数据目录中的全部炉次均已分配（若存在未分配炉次，除非显式传 `--allow-unassigned`，否则报错）。
4. **CSV 与原 JSON 交叉核验**（不读大 `.mat` 文件）：
   - 用 `encoding="utf-8-sig"` + `csv.reader` 读取 `timestamps/<stem>.csv`：断言首行表头为 `["time"]`、拒绝空行或空时间戳，得到有效帧数 `N`；
   - 校验同名 `currents/<stem>.csv` 存在、数据行数为偶数、且视频时间戳全部存在于电流时间戳集合中；
   - 若原始 `data/train.json` 与 `data/test.json` 存在，合并两者校验无重复、无交集且排序后严格等于 `list(range(N))`，不一致则报告文件名与计数直接报错。
5. **原子写盘与元信息哈希**：
   - 构造包含全部 `.mat` 键名的 `train.json` / `test.json`（入选为 `list(range(N))`，未入选为 `[]`），通过临时文件原子替换写入；
   - 对实际落盘后的 `train.json` 与 `test.json` 字节计算 SHA256，写入 `split_meta.json`（记录 `source_data`、`train_days`、`test_days`、`total_train`、`total_test`、`by_furnace`、`train_sha256`、`test_sha256`）。

---

### 3.2 模块二：公共划分工具函数（置于 `train_fmformer.py`，三入口共用）

全部为模块级纯函数，无局部类，避免重复实现与 `pickle` 问题：

```python
def resolve_split_dir(data_dir, split_dir=None):
    """未指定 split_dir 时返回 data_dir；显式指定但路径或 JSON 缺失直接报错，绝不静默回退。"""
    root = Path(split_dir).expanduser().resolve() if split_dir is not None else Path(data_dir)
    for name in ("train.json", "test.json"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"划分目录缺少 {root / name}")
    return root


def load_frame_split(split_root, mode, fmf_files):
    """严格校验键集合、list 类型与纯 int 元素（排除 bool），按 fmf_files 顺序返回帧索引列表。"""
    furnaces = fmf_files["videos"]
    path = Path(split_root) / f"{mode}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data.keys()) != set(furnaces):
        raise ValueError(f"{path} 炉次键集合与数据目录不一致")
    splits = []
    for fur in furnaces:
        ids = data[fur]
        if not isinstance(ids, list) or any(type(x) is not int for x in ids):
            raise ValueError(f"{path} 中 {fur} 必须为纯整数列表")
        splits.append(ids)
    return splits


def validate_splits(
    names, videos, train_splits, test_splits, *,
    require_exact_counts=None,
    check_official_replacement=False,
    early_threshold=0,
):
    """三入口共享校验：去重、无交集、范围防呆、全局非空、默认精确计数及官方替换连续性约束。"""
    for name, video, a, b in zip(names, videos, train_splits, test_splits):
        combined = a + b
        if len(set(combined)) != len(combined):
            raise ValueError(f"{name}: 训练或测试目标帧存在重复或交集")
        if combined and (min(combined) < 0 or max(combined) >= len(video)):
            raise ValueError(f"{name}: 目标帧索引越界 [0, {len(video) - 1}]")
        if check_official_replacement and b and min(b) < early_threshold:
            if len(video) <= early_threshold or b != list(range(len(video))):
                raise ValueError(
                    f"{name}: 自定义划分启用官方早期帧替换时，含早期帧的非空测试集必须为完整连续 range(N) 且 N > {early_threshold}"
                )
    n_train = sum(map(len, train_splits))
    n_test = sum(map(len, test_splits))
    if not n_train or not n_test:
        raise ValueError("训练集或测试集为空")
    if require_exact_counts is not None and (n_train, n_test) != require_exact_counts:
        raise ValueError(f"样本数 {(n_train, n_test)} 与默认实验要求 {require_exact_counts} 不一致")
```

---

### 3.3 模块三：`train_fmformer.py` 适配要点

1. **CLI 参数**：新增 `--split-dir`（`type=Path, default=None`）。
2. **`datasets(path, official_test, split_dir=None)`**：
   - `custom_split = split_dir is not None`，`split_root = resolve_split_dir(path, split_dir)`；
   - 按原逻辑构建 `OrderedDataset` 与 `test = copy.copy(train)`；当 `custom_split` 为真时，用 `load_frame_split(split_root, "train" / "test", train.fmf_files)` 替换 `train.frame_split/lens` 与 `test.frame_split/lens`；
   - 调用 `validate_splits(..., check_official_replacement=(custom_split and official_test), early_threshold=179)`。
3. **`config` 与 `--resume` 兼容**：
   - `args.split_dir is None` 时，`config` 保持原 8 键完全不变；
   - `args.split_dir is not None` 时，在 `config` 中追加 `split_dir=str(split_root)`、`train_sha256`、`test_sha256`。

---

### 3.4 模块四：`train_joint.py` 适配要点

1. **CLI 参数**：新增 `--split-dir`（`type=Path, default=None`）。
2. **`run_settings` 输出目录防混**：
   - `args.split_dir is None` 时保持原行为（默认 `runs/joint_a01` 等）；
   - `args.split_dir is not None` 且未显式指定 `--out` 时，默认目录自动带划分目录名（如 `runs/joint_a01_<split_name>`），避免误写入原有实验目录。
3. **`config` 与 `--resume` 兼容**：
   - `custom_split = args.split_dir is not None`，`split_root = base.resolve_split_dir(data, args.split_dir)`；
   - `train_sha256` / `test_sha256` 始终对 `split_root / "train.json"` 与 `split_root / "test.json"` 计算；
   - 仅当 `custom_split` 为真时向 `config` 追加 `split_dir=str(split_root)`（不传 `--split-dir` 时与历史 `runs/joint_a01/config.json` 的 15 键逐字一致）。
   - **目录迁移约定**：与现有 `config["data"]` 保持一致，`--resume` 要求路径字符串与双 JSON 哈希同时匹配；若迁移划分目录路径，不自动恢复，需显式开启新运行。
4. **`make_splits(path, split_dir=None)`**：
   - 严格接收原始 `args.split_dir`（而非已解析的 `split_root`），确保 `custom_split = split_dir is not None` 准确；
   - 实例化原生 `ViCuDataset`（`repo` 协议保持纯原生类，100% 可 pickle）；`custom_split` 为真时用 `base.load_frame_split` 替换 `train` 与 `test` 的 `frame_split` / `lens`；
   - 调用 `base.validate_splits(..., require_exact_counts=(None if custom_split else (214921, 55000)), check_official_replacement=custom_split, early_threshold=179)`。
5. **`one_epoch` 按炉次评估修复**：
   ```python
   files = ds.files if isinstance(ds, FixedFrames) else ds.fmf_files["videos"]
   rows = torch.cat(records).cpu()
   if len(files) != len(ds.lens) or len(rows) != sum(ds.lens):
       raise RuntimeError("测试集行数与炉次长度不匹配")
   matrices = rows.sum(0)
   for name, part in zip(files, rows.split(ds.lens)):
       if len(part) == 0:
           continue
       breakdown[name] = scores(*part.sum(0).tolist())
   ```
   - 保留完整 `ds.lens` 切分后再跳过空段，避免炉次错标；相同聚合公式下，全局指标与 `by_furnace["SaveToAvi-4-20-1_13_52-6002.mat"]` 严格一致。

---

### 3.5 模块五：`compare_fmformer.py` 适配要点

1. **CLI 参数**：新增 `--split-dir`（`type=Path, default=None`），显式指定但路径缺失时直接报错，不静默回退。
2. **`audit_split(split_root, *, custom_split=False)`**：
   - 默认模式保持强校验 `(214921, 55000)`；自定义模式仅校验非空、无重复、无交集，并返回 `n_train`、`n_test`、`split_dir`（自定义时）与双 JSON SHA256。
3. **`evaluate(protocol, data, cfg, models, seed, *, split_dir=None, expected_n=55000)`**：
   - `fixed` 协议：调用 `train_fmformer.datasets(data, official_test=False, split_dir=split_dir)`；
   - `repo` 协议：调用 `build_dataset(...)` 后，若 `split_dir is not None`，用 `train_fmformer.load_frame_split(split_root, "test", ds.fmf_files)` 替换 `ds.frame_split` 与 `ds.lens`（并校验连续性与早期帧约束）；
   - 将硬编码 `len(ds) != 55000` 改为 `len(ds) != expected_n`；
   - `by_video` 循环中遇到 `n == 0` 直接跳过，避免 `summarize()` 收到空数组报错。

---

## 4. 旧配置与断点恢复矩阵

| 场景 | 启动参数 | 预期行为 |
| :--- | :--- | :--- |
| 旧 `runs/joint_a01/last.pt` / `runs/base_cls/last.pt` | `--resume`（不传 `--split-dir`） | `config` 与旧断点 100% 匹配，正常恢复 |
| 旧默认断点切换到按天划分 | `--resume --split-dir splits/day_test_4-20` | `config` 键与哈希不匹配，立即拒绝且不覆写输出 |
| 按天划分断点切回默认划分 | `--resume`（漏传 `--split-dir`） | 缺少 `split_dir` 键且哈希不匹配，立即拒绝 |
| 按天划分断点同路径、同 JSON | `--resume --split-dir splits/day_test_4-20` | 路径与双哈希一致，正常恢复 |
| 按天划分断点同路径、改了任一 JSON | `--resume --split-dir splits/day_test_4-20` | SHA256 变化，立即拒绝 |
| 按天划分断点迁移目录（路径改变） | `--resume --split-dir other/path` | 按明确约定拒绝自动恢复（与 `config["data"]` 一致） |

---

## 5. 使用命令示例

```bash
# 1. 生成按天划分（纯标准库，本地 Windows / 服务器 Linux 均可直接运行）
python make_day_split.py \
  --data FMFBenchmarkV2/FMFBenchmarkV2/pixel-level \
  --train-days 4-19 5-10 \
  --test-days 4-20 \
  --out splits/day_test_4-20

# 2. 纯分类训练（先 --check 冒烟，再正式训练）
python -u train_fmformer.py \
  --split-dir splits/day_test_4-20 \
  --out runs/cls_day_test_4-20 \
  --check

python -u train_fmformer.py \
  --split-dir splits/day_test_4-20 \
  --out runs/cls_day_test_4-20

# 3. 联合训练（先 --check 冒烟，再正式训练）
python -u train_joint.py \
  --split-dir splits/day_test_4-20 \
  --out runs/joint_day_test_4-20 \
  --alpha 0.1 \
  --check

python -u train_joint.py \
  --split-dir splits/day_test_4-20 \
  --out runs/joint_day_test_4-20 \
  --alpha 0.1

# 4. 同划分权重对照（按需）
python -u compare_fmformer.py \
  --split-dir splits/day_test_4-20 \
  --scratch runs/cls_day_test_4-20/final.pth
```

---

## 6. 分阶段验证清单

### 本地 CPU 可验证（零外部依赖）
- [ ] 运行 `make_day_split.py` 生成 `splits/day_test_4-20/`：训练 `179,984` 帧（仅 `4-19`、`5-10` 非空）、测试 `89,937` 帧（仅 `4-20` 非空），3 键齐全、无重复、无交集、SHA256 与落盘文件一致。
- [ ] 防呆负例测试：`--out` 指向原目录报错；重复运行无 `--force` 报错；日期重叠/拼错/未分配报错；非法 JSON（重复索引、`bool` 元素、稀疏列表配官方替换）报错。
- [ ] 原 `pixel-level/{train,test}.json` 与 `FMF/` 目录校验和保持零变动。

### 服务器 GPU / PyTorch 环境实测（本地缺少运行条件，不以单步 `--check` 代替完整验收）
- [ ] `train_fmformer.py --split-dir ... --check` 与 `train_joint.py --split-dir ... --check` 通过单步前向与梯度更新检查。
- [ ] 完整评估验收（`fixed` 覆盖 89,937 不同目标帧；`repo` 使用 `num_workers=2` 无 pickle 错误、总评估 89,937 行且 `by_furnace` 仅含 `4-20` 并与全局指标一致）。
- [ ] 上述第 4 节断点恢复矩阵逐项实测（含真实旧 `runs/joint_a01/last.pt` 与 `runs/base_cls/last.pt`）。
