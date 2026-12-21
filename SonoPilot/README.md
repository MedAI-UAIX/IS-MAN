# SonoPilot

SonoPilot provides three independent image inference tools for ultrasound image analysis and vision-based anatomical localization.

| Task | Script | Required weights |
| --- | --- | --- |
| [Multi-organ segmentation](Segmentation/README.md) | `Segmentation/Inference.py` | `seg_best.pth` |
| [Thyroid nodule detection](LesionDetection/README.md) | `LesionDetection/inference.py` | `LesionDetection_best.pt` |
| [Anatomical keypoint detection](KeypointDetection/README.md) | `KeypointDetection/inference.py` | `keypoint_best.pt` |

## Model weights

For academic research, you may contact the corresponding author at [ultrasonography@live.com](mailto:ultrasonography@live.com) to request the weights for the corresponding model. Each of the task guides above also includes a Google Drive download link.

## Setup

From this directory, run `python -m pip install -r requirements.txt` in a dedicated Python environment.
Place the weights in a `checkpoint/` directory inside each task folder.
Sample images and outputs are included. Model weights are distributed separately.

## Run inference

Change into the task folder before running its script. For example, from SonoPilot run

```bash
cd Segmentation
python Inference.py --device cpu --img_path input/thyroid.png --save_path output/prediction.png
```

Use `--device cuda` with a CUDA-enabled PyTorch installation. See each task guide for the full list of arguments.
