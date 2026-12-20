# dataset/ 目录约定

本目录用于存放数据，内容不入 Git（见根目录 `.gitignore`）。

```
dataset/
├── raw/      # 原始 OpenTTGames 数据（本机/Colab 下载或放入）：<name>.mp4 + <name>.zip 同名配对
└── yolo/     # 由 scripts/build_dataset.py 生成的 YOLO 数据集（不入库、可重建）
```

## raw/ 期望格式（OpenTTGames）

同名配对的视频与标注 zip（`name` 形如 `game_1`、`test_1`）：

```
dataset/raw/
├── game_1.mp4
├── game_1.zip        # 内含 ball_markup.json / events_markup.json / segmentation_masks/
├── game_2.mp4
├── game_2.zip
└── ...
```

- `ball_markup.json`：`{"<frame>": {"x": cx, "y": cy}, ...}`。注意 `(-1,-1)` 表示**该帧未标注球位置**，并非可靠的“无球”标签：核对 game_5 发现 345 个负键中 337 个距正标注 ≤3 帧（回合中间漏标，圈内仍有球）。当前建库仍把这类帧写成空标签（训练中按背景样本处理，五折口径不变）；评估时不要把其检出当作误检，校正精度用 `precision_pos = hits / (hits + wrong_localisation)`。
- 官方下载地址：`https://lab.osai.ai/datasets/openttgames/data/<name>.mp4` 与 `<name>.zip`。
- 120 fps 的标注是"事件窗口"（事件前 4 帧 ~ 后 12 帧）的连续帧，相邻帧高度冗余。

## 生成 YOLO 数据集（脚本会自动建库 + 留一视频划分）

```bash
python scripts/build_dataset.py --raw dataset/raw --out dataset/yolo \
    --frame-step 2 --jpeg-quality 92 --holdout game_5 --overwrite
```

产物：

```
dataset/yolo/
├── images/<name>_<frame:06d>.jpg        # 抽帧后的 1920x1080 原图（约 240 KB/张）
├── labels/<name>_<frame:06d>.txt        # "0 cx cy w h"（框中心=球心，30px@1080p）；(-1,-1) 帧为空标签文件
├── splits/train_<name>.txt val_<name>.txt all.txt   # 留一视频：val=<name>，train=其余全部；all=全部
├── yaml/dataset_<name>.yaml dataset_all.yaml        # 供 ultralytics 的 data yaml
└── manifest.json                        # 每个视频的帧数/fps/分辨率/正负样本/段数/事件统计 + 各折数量
```

- 抽帧规则：每个连续标注段保留首帧，段内每 `--frame-step` 帧取 1 帧；`(-1,-1)` 未标注帧也全部保留。
- 划分只能按视频（不能按帧/段随机）：同一事件窗口的相邻帧近乎相同，按帧划分会泄漏。
- `--holdout <name>` 额外写出单折（4 训 1 验）的 `splits/train.txt`（其余 4 段）、`splits/val.txt`（`<name>` 那段）、`yaml/dataset_fold.yaml`，并记入 `manifest.json["single_fold"]`；不传则只生成每段各自的 `train_<name>.txt / val_<name>.txt / dataset_<name>.yaml`。
- `dataset_all.yaml` 的 `val` 仅作监控（指向第一个视频），`final` 训练按固定 epoch（5 折 best epoch 中位数），不按验证集选模。

## 训练 / 评估（在 Colab T4 上，逐折手动选折）

见 `colab/ppv_colab.ipynb`：一次建库（下载 game_1~5 → 分卷 tar 存 Drive）→ **每次会话跑 1 折**（cell 3 的 `HOLDOUT` 下拉框选验证视频；其余 4 段 train ≈ 1.52 万张、留出 1 段 val ≈ 0.38 万张；`yolo26s`、`imgsz 960`、`batch 8`、上限 20 轮、early stop `patience 4`，T4 约 1–1.5 h）→ 留出视频评估（主指标 Recall@50px / 中心误差 / 校正精度 `precision_pos`；`fp_neg_frames` 实为未标注帧检出数，不作误检率）→ 5 折汇总（mean±std）→ 可选 `final` 全量重训 → 可选 test_1~7 验收。
本地机器不训练。
