import json
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def load_ground_truth_captions(json_path: str) -> Dict[str, List[str]]:
    """Charge le dictionnaire de légendes de référence LEVIR-MCI (indexé par `filename` et par `stem`)."""
    if not json_path or not os.path.exists(json_path):
        return {}
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    captions_map: Dict[str, List[str]] = {}
    if isinstance(data, dict) and "images" in data:
        for img_info in data["images"]:
            fname = img_info.get("filename", "")
            stem = os.path.splitext(fname)[0]
            sents = [s["raw"] for s in img_info.get("sentences", []) if "raw" in s]
            if sents:
                captions_map[stem] = sents
                captions_map[fname] = sents
    elif isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list) and len(v) > 0:
                stem = os.path.splitext(k)[0]
                captions_map[stem] = v
                captions_map[k] = v
    return captions_map


class LEVIRMCIEvalDataset(Dataset):
    """Dataset bi-temporel LEVIR-MCI (`256 x 256`) pour l'évaluation (`A`, `B`, `label` binaire `{0, 1}`)."""

    def __init__(self, split_dir: str):
        dir_a = os.path.join(split_dir, "A")
        dir_b = os.path.join(split_dir, "B")
        dir_l = os.path.join(split_dir, "label")
        fnames = sorted(fn for fn in os.listdir(dir_a) if fn.endswith(".png"))
        self.im1 = [os.path.join(dir_a, fn) for fn in fnames]
        self.im2 = [os.path.join(dir_b, fn) for fn in fnames]
        self.lab = [os.path.join(dir_l, fn) for fn in fnames]

    def __len__(self) -> int:
        return len(self.im1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        with Image.open(self.im1[idx]) as f1:
            arr1 = np.array(f1.convert("RGB"), copy=True).transpose(2, 0, 1)            # [3, H, W]
        with Image.open(self.im2[idx]) as f2:
            arr2 = np.array(f2.convert("RGB"), copy=True).transpose(2, 0, 1)            # [3, H, W]
        with Image.open(self.lab[idx]) as fl:
            lbl_arr = np.array(fl, copy=True)
            if lbl_arr.ndim == 3:
                lbl_arr = lbl_arr[:, :, 0]                                              # [H, W]

        im1 = torch.tensor(arr1, dtype=torch.float32) / 255.0                           # [3, H, W]
        im2 = torch.tensor(arr2, dtype=torch.float32) / 255.0                           # [3, H, W]
        label = (torch.tensor(lbl_arr, dtype=torch.float32).unsqueeze(0) / 255.0 > 0.5).float()  # [1, H, W]
        return im1, im2, label, self.im1[idx]
