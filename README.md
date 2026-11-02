# 🏓 Ping Pong Vision — Pattern Recognition Course Demo

This repository is a demo prepared for a **Pattern Recognition course**. It is built on top of the original project:

> **Original repository:** https://github.com/narasimhakarthik2/Ping-Pong-Vision

The original project provides a complete real-time table tennis analysis system (ball detection, table segmentation, keypoint detection, top-down view, and trail effects). This course demo focuses on one end-to-end pipeline:

1. Fine-tune a **COCO-pretrained YOLOv8n** on the public **OpenTTGames** table tennis dataset.
2. Detect the ball frame by frame on a test video.
3. Map the ball trajectory to a **top-down 2D table view**.
4. Compare predictions with ground truth and report quantitative metrics.

> This is a course demo, not the full original system. Only the ball detection model is trained here; the table segmentation and keypoint models are not retrained.

---

## 🎯 What This Demo Adds

- A modular dataset pipeline for OpenTTGames annotations:
  - read annotation zip directly
  - group consecutive frames into rally segments
  - split train/val by segment to avoid adjacent-frame leakage
  - subsample redundant frames
  - generate YOLO-format images, labels, `dataset.yaml`, and `split.json`
- Fine-tuning of `yolov8n.pt` on a single test video (`test_2`)
- A standalone demo script that:
  - detects the ball with the fine-tuned model
  - overlays predicted and ground-truth positions
  - shows pixel coordinates, confidence, and running recall
  - draws a top-down 2D trajectory and bounce/net events
  - exports a demo video and a JSON statistics file

---

## 🎬 Demo (Original Project)

### Inference
Real-time ball detection, table segmentation, and trajectory analysis with top-down tactical view.

![Inference demo](Data/inference.gif)

### Quad View Analysis
Multi-view visualization of original footage, ball tracking, table segmentation, and combined analysis.

![Quad view demo](Data/quad_gif.gif)

### Ball Trajectory Trail Effect
Glowing trail visualization of ball movement.

![Trail effect demo](Data/trial-effect.gif)

---

## 📊 Results of This Demo

### Ball detection (test_2, fine-tuned YOLOv8n)

| Metric | Value |
|---|---|
| Training images | 169 |
| Validation images | 49 |
| Epochs | 50 |
| Precision | 1.000 |
| Recall | 0.998 |
| mAP50 | 0.995 |
| mAP50-95 | 0.831 |

### Full-video trajectory evaluation

| Metric | Value |
|---|---|
| Processed frames | 3600 |
| Annotated ball frames | 773 |
| Matched (≤50 px) | 742 |
| Recall | **95.99%** |
| Mean center error | **1.16 px** |
| Median center error | 0.89 px |
| False positives on explicit negative frames | 0 |

> The validation set comes from the same video, so these numbers are optimistic and should not be read as cross-video generalization.

---

## 🚀 Course Demo Pipeline

### 1. Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

The demo was developed with Python 3.10 and CPU-only PyTorch. A CUDA build is recommended for faster training.

### 2. Data

Place the following files under `Data/` (they are not committed because of size):

```
Data/
├── test_2.mp4
└── test_2.zip
```

`test_2.zip` contains:

- `ball_markup.json` — ball center coordinates per frame
- `events_markup.json` — `bounce` / `net` events
- `segmentation_masks/` — color-coded semantic masks (red = table)

### 3. Build the YOLO Dataset

```bash
cd prepare_dataset
python build_yolo_dataset.py --frame-step 4 --val-frame-step 4
```

Output:

```
dataset/test2_yolo/
├── images/train/
├── images/val/
├── labels/train/
├── labels/val/
├── dataset.yaml
└── split.json
```

Return to the project root before training:

```bash
cd ..
```

### 4. Fine-tune YOLOv8n

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(
    data='dataset/test2_yolo/dataset.yaml',
    epochs=50,
    patience=20,
    imgsz=960,
    batch=4,
    device='cpu',          # use device=0 for CUDA
    workers=0,
    cache='ram',
    single_cls=True,
    mosaic=0.0,
    close_mosaic=0,
    scale=0.2,
    translate=0.1,
    fliplr=0.5,
    lr0=0.001,
    project='runs',
    name='test2_finetune',
)
```

The best checkpoint is saved to:

```
runs/.../test2_finetune/weights/best.pt
```

### 5. Run the Demo

```bash
python scripts/test2_demo.py
```

Outputs:

```
Data/test2_demo.mp4
Data/test2_demo_stats.json
```

The video shows:

- red box/point: YOLO prediction
- green point: ground truth
- yellow line: prediction error in pixels
- top-left panel: frame, time, GT/pred coordinates, confidence, running recall
- top-right minimap: top-down table, GT/pred trajectories, bounce/net markers

---

## 🔍 Pretrained vs Fine-tuned

| Weights | Training data | Classes | Role |
|---|---|---|---|
| `yolov8n.pt` | COCO (public dataset) | 80 classes (incl. `sports ball`) | Pretrained initialization |
| `best.pt` | OpenTTGames `test_2` | 1 class (`ball`) | Fine-tuned model used for inference |

`yolov8n.pt` is a **COCO-pretrained general detector**. It is not a table tennis model until it is fine-tuned.

---

## 📐 How the Top-down View Works

The top-down view is obtained with a **homography** (perspective transform):

1. Extract the four table corners from the red table mask in `test_2.zip`.
2. Define a table rectangle on the minimap canvas.
3. Compute a 3×3 homography:
   ```python
   H = cv2.getPerspectiveTransform(image_corners, canvas_corners)
   ```
4. Transform each ball center `(u, v)` to minimap coordinates:
   ```python
   x, y = cv2.perspectiveTransform(np.array([[[u, v]]], np.float32), H)[0][0]
   ```

**Important limitation:** this assumes the ball lies on the table plane (`Z = 0`). For an airborne ball, the transformed point is where the camera ray intersects the table plane, not the ball's true `(X, Y)` position. Bounce points are therefore more accurate than flight segments. This is a 2D approximation, not a 3D reconstruction.

---

## 🗂️ Repository Structure

```
.
├── Data/                     # demo assets and local videos (large outputs ignored)
├── ball_detection/           # original YOLO training utilities
├── config/                   # display and model settings
├── prepare_dataset/          # download, zip reader, segment split, YOLO builder
├── SAM/                      # original U-Net table segmentation
├── scripts/                  # course demo entry scripts
│   ├── test_yolo.py
│   ├── test2_demo.py
│   └── test2_demo_lib/
├── table_key_points/         # original keypoint model
├── utils/                    # original tracker and minimap utilities
├── requirements.txt
└── README.md
```

---

## 🧩 Original Project

The original Ping-Pong-Vision project includes:

- **Ball detection and tracking** with YOLOv8
- **Table segmentation** with U-Net
- **Table keypoint detection** with ResNet50
- **Top-down tactical view**
- **Quad-view visualization**
- **Glowing ball trail effect**

### Architecture

U-Net used for table segmentation in the original project:

![U-Net](Data/unet.png)

### Original Scripts

- `inference.py` — full pipeline (requires all three model weights)
- `quad_view.py` — four-panel visualization
- `ball_trail_effect.py` — glowing trail effect

The full original pipeline still requires:

```
models/best.pt
SAM/output/table_segmentation_model.pth
table_key_points/saved_models/best_model.pth
```

This demo does not train the last two.

---

## ⚠️ Limitations

- Single video and a single fixed camera; validation is from the same video.
- Only the ball detection model is trained; segmentation and keypoint models are not.
- Top-down view is a plane homography (`Z = 0`), not true 3D.
- 31 ball frames are missed in the full video, mostly fast/blurred frames.
- `Data/` and `dataset/` are ignored by Git; large videos and generated datasets are local only.

---

## 🙏 Acknowledgements

- Original project: [Ping-Pong-Vision](https://github.com/narasimhakarthik2/Ping-Pong-Vision) by Narasimha Karthik
- OpenTTGames dataset: https://lab.osai.ai/datasets/openttgames/data/
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)

## 📝 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details. The license of the original project and the OpenTTGames dataset terms still apply to their respective parts.
