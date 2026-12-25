# 按天划分的数据目录

[预期统计](day_test_4-20.expected.json) 源自 [v2 设计第 1.2 节](../FmFormer_day_split_design.md)。该文件只用于核对帧数，不能作为训练划分输入。真实原始数据和生成的完整索引保存在本地。

```text
data/
├── day_test_4-20.expected.json
├── pixel-level/                  原始数据，可通过 --data 指向其他位置
│   ├── videos/                   SaveToAvi-*.mat
│   ├── timestamps/               同名时间戳 CSV
│   ├── currents/                 同名电流 CSV
│   ├── train.json                既有训练索引
│   └── test.json                 既有测试索引
└── splits/day_test_4-20/         生成结果
    ├── train.json
    ├── test.json
    └── split_meta.json
```

从仓库根目录执行。原始数据在别处时，只需调整 `--data`，无需复制视频。

```bash
python code/make_day_split.py --data data/pixel-level --train-days 4-19 5-10 --test-days 4-20 --out data/splits/day_test_4-20
```

- 两侧 JSON 均以完整视频文件名为键。未入选的一侧为 `[]`。默认要求全部日期被分配。只选部分日期时可显式提供 `--allow-unassigned`。
- 生成器检查 CSV 和成对的原始 JSON，不读取视频内容。缺少两份原始 JSON 时仍能按 CSV 生成。只存在一份时会报错。原生数据集在初始化时仍可能读取原始 JSON，请保留这些文件。
- 默认拒绝覆盖输出。确认需要重新生成后可加 `--force`。同一目录请只启动一个生成进程。各文件单独原子替换，最后写入元信息，三份文件不具备整体事务性。中断后应重新生成并核对两份哈希。
- 真正训练前还需要在加载时核对视频、标签、时间戳长度。不要用模拟数据的通过结果代替真实数据验收。
