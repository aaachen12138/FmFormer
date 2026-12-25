# 按天划分实现与入口接入

当前包含 [生成器](make_day_split.py)、[共享校验与数据集适配](fmformer_splits.py)、[生成器与校验单测](test_day_split.py)、[入口集成测试](test_entry_integration.py)，以及已接入 --split-dir 的三个入口脚本（[train_fmformer.py](train_fmformer.py)、[train_joint.py](train_joint.py)、[compare_fmformer.py](compare_fmformer.py)）。[数据布局与生成命令](../data/README.md) 在 data/。从仓库根目录运行全部标准库测试（无需 PyTorch，Python 3.9+）：

`ash
python -m unittest discover -s code -v
`

## 已完成接入要点（对照 v2 设计）

1. **	rain_fmformer.py**：新增 --split-dir（默认 None）。加载 .mat 前先通过 split_config_fields() 校验目录与 SHA256 并比对旧断点 config；默认模式保留原 8 键 config 与 
uns/base_cls；自定义模式默认隔离输出到 
uns/base_cls_<split_name>，并在 datasets() 中通过 pply_custom_split(..., repo_train=False, repo_test=bool(official_test)) 替换划分与复核 TOCTOU 哈希。
2. **	rain_joint.py**：新增 --split-dir（默认 None）。默认模式保留原 15 键 config、(214921, 55000) 校验与 
uns/joint_a01 自动续训逻辑；自定义模式在 FixedFrames 构造之前通过 pply_custom_split(..., repo_train=False, repo_test=True) 更新原生 ViCuDataset（
epo 协议保持纯原生类，兼容 
um_workers=2 的 ork/spawn），默认输出目录自动追加 _<split_name> 隔离，按炉次评估改用 urnace_rows() 自动跳过 0 样本炉次。
3. **compare_fmformer.py**：新增 --split-dir（默认 None）。udit_split() 在模型加载与 ixed 评估前校验键集、边界、非空及自定义早期帧连续性约束；ixed 与 
epo 双协议共用同一划分并核对哈希一致，y_video 改用 urnace_rows() 跳过 0 样本炉次。
4. **未改动项**：FMF/ 官方包源码与原始 pixel-level/{train,test}.json 均保持原样。

## 待服务器 GPU 环境实测项目

本地标准库单测（24/24）覆盖生成器、校验、配置隔离、断点矩阵和 mock 入口逻辑；真实 PyTorch/CUDA 下的单步 --check、
um_workers=2 完整评估（ixed 与 
epo）以及真实旧断点 --resume 需在服务器 GPU 环境实测验收。
