import argparse
import os
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description='Thyroid Keypoint Detection Inference')
    parser.add_argument('--weights', type=str, default='checkpoint/keypoint_best.pt',
                        help='Path to pretrained weights')
    parser.add_argument('--img_path', type=str, default='input/test1.jpg',
                        help='Path to input RGB image of the anterior neck')
    parser.add_argument('--save_path', type=str, default='output/thyroid_keypoint_result1.jpg',
                        help='Path to save output result')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Inference device: cuda or cpu')
    parser.add_argument('--conf', type=float, default=0.3,
                        help='Confidence threshold for detection')
    return parser.parse_args()

def main():
    args = parse_args()

    os.makedirs(Path(args.save_path).parent, exist_ok=True)

    model = YOLO(args.weights)

    img = cv2.imread(args.img_path)
    if img is None:
        raise FileNotFoundError(f"Input image not found: {args.img_path}")

    results = model(img, conf=args.conf, device=args.device)

    annotated_img = results[0].plot()
    cv2.imwrite(args.save_path, annotated_img)

    print(f"Inference completed! Result saved to: {args.save_path}")

if __name__ == "__main__":
    main()
