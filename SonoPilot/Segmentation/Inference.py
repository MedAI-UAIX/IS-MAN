import os
import argparse
import torch
import numpy as np
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from model.UNet_with_ReparamBlock import U_Net


def get_val_transforms():
    return A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])


def load_model(checkpoint_path, device="cuda"):
    model = U_Net(out_ch=5)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()
    return model


def preprocess_image(img_path, transforms):
    img = Image.open(img_path).convert("RGB")
    img = np.array(img)

    img = transforms(image=img)["image"]
    img = img.unsqueeze(0)
    return img.float()


def logits_to_class_map(logits: torch.Tensor):
    return torch.argmax(logits, dim=1)


def save_overlay_multiclass(img_tensor, pred, save_path, alpha=0.5):
    img = img_tensor.permute(1, 2, 0).cpu().numpy()
    img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    class_colors = {
        1: (255, 0, 0),
        2: (0, 255, 255),
        3: (0, 0, 255),
        4: (0, 255, 0),
    }

    mask_color = np.zeros_like(img_bgr)

    for cls_id, color in class_colors.items():
        mask = (pred == cls_id)
        mask_color[mask] = color

    overlay = cv2.addWeighted(mask_color, alpha, img_bgr, 1 - alpha, 0)

    cv2.imwrite(save_path, overlay)
    print(f"[Saved Multi-Class Overlay] {save_path}")


def inference_single_image(model, img_path, save_path, device="cuda"):
    transforms = get_val_transforms()
    xb = preprocess_image(img_path, transforms).to(device)

    with torch.no_grad():
        logits = model(xb)
        pred = logits_to_class_map(logits).cpu().numpy()[0]

    save_overlay_multiclass(
        xb.cpu()[0],
        pred,
        save_path,
        alpha=0.3
    )


def parse_args():
    parser = argparse.ArgumentParser(description="UNet Inference Script")

    parser.add_argument("--weights", type=str,
                        default="checkpoint/seg_best.pth",
                        help="Path to model checkpoint.")
    
    parser.add_argument("--img_path", type=str,
                        default="input/thyroid.png",
                        help="Path to input image.")

    parser.add_argument("--save_path", type=str,
                        default="output/thyroid.png",
                        help="Path to save overlay image.")

    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda or cpu.")

    return parser.parse_args()


def main():
    args = parse_args()

    print("======= Inference Configuration =======")
    print(f"Input Image:   {args.img_path}")
    print(f"Checkpoint:    {args.weights}")
    print(f"Save Path:     {args.save_path}")
    print(f"Device:        {args.device}")
    print("=======================================")

    model = load_model(args.weights, args.device)
    inference_single_image(model, args.img_path, args.save_path, args.device)


if __name__ == "__main__":
    main()
