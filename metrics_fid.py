#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from pathlib import Path
import os
from PIL import Image
import torch
import json
from tqdm import tqdm
from argparse import ArgumentParser
import torch.nn as nn
import numpy as np
from scipy.linalg import sqrtm
from torchvision.models import inception_v3
import torchvision.transforms.functional as TF


def readImages(renders_dir, gt_dir):
    renders, gts = [], []
    image_names = []

    for fname in sorted(os.listdir(renders_dir)):
        render = Image.open(renders_dir / fname).convert("RGB")
        gt = Image.open(gt_dir / fname).convert("RGB")

        renders.append(TF.to_tensor(render))
        gts.append(TF.to_tensor(gt))
        image_names.append(fname)

    return renders, gts, image_names

def evaluate(model_paths):
    for scene_dir in model_paths:
        try:
            print("Scene:", scene_dir)

            # render 路径
            render_dir = Path(scene_dir) / "images" 
            gt_dir =  Path(scene_dir) / "images" 

            print("Render dir:", render_dir)
            print("GT dir:", gt_dir)

            assert render_dir.exists(), f"Render dir not found: {render_dir}"
            assert gt_dir.exists(), f"GT dir not found: {gt_dir}"

            renders, gts, _ = readImages(render_dir, gt_dir)

            fid_value = fid(renders, gts, device="cuda")

            print(f"[Scene {scene_dir}] FID = {fid_value:.4f}")

            # 保存
            out_path = Path(scene_dir) / "results_fid.json"
            with open(out_path, "w") as f:
                json.dump(
                    {
                        "scene": scene_dir,
                        "method": "ours_30150",
                        "fid": fid_value
                    },
                    f,
                    indent=4
                )
                print("save in ",out_path)

        except Exception as e:
            print("Unable to compute FID for model:", scene_dir)
            print(e)

# ------------------------------
# InceptionV3 pool3 特征提取器
# ------------------------------
class InceptionV3Pool(nn.Module):
    def __init__(self):
        super().__init__()
        inception = inception_v3(pretrained=True)
        inception.eval()

        self.features = nn.Sequential(
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(3, 2),
            inception.Conv2d_3b_1x1,
            inception.Conv2d_4a_3x3,
            nn.MaxPool2d(3, 2),
            inception.Mixed_5b,
            inception.Mixed_5c,
            inception.Mixed_5d,
            inception.Mixed_6a,
            inception.Mixed_6b,
            inception.Mixed_6c,
            inception.Mixed_6d,
            inception.Mixed_6e,
            inception.Mixed_7a,
            inception.Mixed_7b,
            inception.Mixed_7c,
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)  # (B, 2048)


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    diff = mu1 - mu2

    covmean, _ = sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = sqrtm((sigma1 + offset) @ (sigma2 + offset))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    return diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)


def fid(renders, gts, device="cuda"):
    """
    renders, gts: list of torch.Tensor, each (3,H,W), range [0,1]
    """
    device = torch.device(device)
    model = InceptionV3Pool().to(device)
    model.eval()

    feats_r, feats_g = [], []

    with torch.no_grad():
        for r, g in zip(renders, gts):
            r = TF.resize(r, (299, 299))
            g = TF.resize(g, (299, 299))

            r = TF.normalize(r, [0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]).unsqueeze(0).to(device)
            g = TF.normalize(g, [0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]).unsqueeze(0).to(device)

            feats_r.append(model(r).cpu().numpy())
            feats_g.append(model(g).cpu().numpy())

    feats_r = np.concatenate(feats_r, axis=0)
    feats_g = np.concatenate(feats_g, axis=0)

    mu_r, sigma_r = feats_r.mean(0), np.cov(feats_r, rowvar=False)
    mu_g, sigma_g = feats_g.mean(0), np.cov(feats_g, rowvar=False)

    return float(calculate_frechet_distance(mu_r, sigma_r, mu_g, sigma_g))


if __name__ == "__main__":
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument('--output',  required=True, nargs="+", type=str, default=["data/002"])
    args = parser.parse_args()
    evaluate(args.output)
