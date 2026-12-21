# KeypointDetection — Anatomical Landmark Localization

![Keypoint Overview](../../demo/demo_keypoint.jpg)

This module detects anatomical landmarks in RGB images of the anterior neck to support thyroid localization and robotic ultrasound scan initialization.

The predicted sparse keypoints characterize thyroid pose and morphology, enabling stable robotic alignment and scanning trajectory adjustment.

---

## Key Features

- **Thyroid Localization via Keypoints**
  Predicts sparse anatomical keypoints that characterize thyroid pose and morphology, enabling stable robotic alignment.

- **High Inference Efficiency**
  Powered by [YOLO-Pose](https://github.com/ultralytics/ultralytics) for fast inference suitable for real-time or near-real-time clinical use.

---

## Repository Structure

```
KeypointDetection/
├── checkpoint/
├── input/
├── output/
├── inference.py
└── README.md
```

---

## 📌 Pretrained Weights

[Download the keypoint detection weights from Google Drive](https://drive.google.com/drive/folders/1eWku1JKmvnhvB_ZHUA9Pba_PZYBzbzYk?usp=drive_link)

Place the weights here:
```
KeypointDetection/checkpoint/keypoint_best.pt
```

---

## 🚀 Inference Usage

The actual runtime may vary depending on the GPU/CPU model, CUDA version, input image resolution, and system load.

### ⚡ CUDA Inference

```bash
python inference.py \
    --weights checkpoint/keypoint_best.pt \
    --img_path input/test1.jpg \
    --save_path output/thyroid_keypoint_result1.jpg \
    --device cuda
```

### 🖥️ CPU Inference

```bash
python inference.py \
    --weights checkpoint/keypoint_best.pt \
    --img_path input/test1.jpg \
    --save_path output/thyroid_keypoint_result1.jpg \
    --device cpu
```

---

## ⚙️ Parameters

| Argument       | Type   | Default                                      | Description |
|----------------|--------|----------------------------------------------|-------------|
| `--weights`    | str    | `checkpoint/keypoint_best.pt`                | Path to pretrained YOLO-Pose weights |
| `--img_path`   | str    | `input/test1.jpg`                            | Input image |
| `--save_path`  | str    | `output/thyroid_keypoint_result1.jpg`        | Output detection result |
| `--device`     | str    | `cuda`                                       | Device: `cuda` or `cpu` |
| `--conf`       | float  | `0.3`                                        | Confidence threshold |

---

## 🖼️ Visualization

### Input Image

![Input](../../demo/demo_keypoint_input.png)

### Output Image

![Output](../../demo/demo_keypoint_output.png)

---

## Demo Video

You can refer to this video for a quick overview of the system's capabilities and usage.



https://github.com/user-attachments/assets/c44117e5-19a7-46cc-93b8-bd4d6dd5781f



---

## 📬 Contact

For issues or improvements, please open an Issue.
