"""Paired images and masks for all four datasets."""

import random
from pathlib import Path

import numpy as np
import scipy.ndimage
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

DATASETS = ("Kvasir_SEG", "CVC_ClinicDB", "CVC_ColonDB", "ETIS_LaribPolypDB")


def image_files(folder):
    files = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".tif",
            ".tiff",
            ".bmp",
        }:
            if path.stem in files:
                raise ValueError(f"Duplicate sample ID in {folder}: {path.stem}")
            files[path.stem] = path
    if not files:
        raise ValueError(f"No images in {folder}")
    return files


class PolypDataset(Dataset):
    def __init__(self, folder, training=False, labeled_count=None, seed=0):
        folder = Path(folder)
        images = image_files(folder / "images")
        masks = image_files(folder / "masks")
        self.training = training
        names = list(images)
        if training:
            random.Random(seed).shuffle(names)
        self.samples = []
        for i, name in enumerate(names):
            labeled = labeled_count is None or i < labeled_count
            if labeled and name not in masks:
                raise ValueError(f"Missing mask for {images[name]}")
            self.samples.append((images[name], masks[name] if labeled else None))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, mask_path = self.samples[index]
        with Image.open(path) as source:
            image = TF.resize(source.convert("RGB"), [320, 320])
        mask = Image.new("L", image.size)
        if mask_path is not None:
            with Image.open(mask_path) as source:
                mask = TF.resize(source.convert("L"), [320, 320])
        if self.training:
            for flip in (TF.hflip, TF.vflip):
                if random.random() < 0.5:
                    image, mask = flip(image), flip(mask)
            if random.random() < 0.5:
                angle = random.uniform(-90, 90)
                image, mask = TF.rotate(image, angle), TF.rotate(mask, angle)
            if random.random() < 0.5:
                scale = random.uniform(0.9, 1.1)
                image, mask = (
                    Image.fromarray(clipped_zoom(np.array(x), scale).astype("uint8"))
                    for x in (image, mask)
                )
            top, left = random.randint(0, 96), random.randint(0, 96)
            image, mask = (TF.crop(x, top, left, 224, 224) for x in (image, mask))
        return TF.to_tensor(image), TF.to_tensor(mask), path.stem


def clipped_zoom(img, zoom_factor, **kwargs):
    h, w = img.shape[:2]
    zoom_tuple = (zoom_factor,) * 2 + (1,) * (img.ndim - 2)

    # Zooming out
    if zoom_factor < 1:
        # Bounding box of the zoomed-out image within the output array
        zh = int(np.round(h * zoom_factor))
        zw = int(np.round(w * zoom_factor))
        top = (h - zh) // 2
        left = (w - zw) // 2

        # Zero-padding
        out = np.zeros_like(img)
        out[top : top + zh, left : left + zw] = scipy.ndimage.zoom(
            img, zoom_tuple, **kwargs
        )

    # Zooming in
    elif zoom_factor > 1:
        # Bounding box of the zoomed-in region within the input array
        zh = int(np.round(h / zoom_factor))
        zw = int(np.round(w / zoom_factor))
        top = (h - zh) // 2
        left = (w - zw) // 2

        zoom_in = scipy.ndimage.zoom(
            img[top : top + zh, left : left + zw], zoom_tuple, **kwargs
        )

        if zoom_in.shape[0] >= h:
            zoom_top = (zoom_in.shape[0] - h) // 2
            sh = h
            out_top = 0
            oh = h
        else:
            zoom_top = 0
            sh = zoom_in.shape[0]
            out_top = (h - zoom_in.shape[0]) // 2
            oh = zoom_in.shape[0]
        if zoom_in.shape[1] >= w:
            zoom_left = (zoom_in.shape[1] - w) // 2
            sw = w
            out_left = 0
            ow = w
        else:
            zoom_left = 0
            sw = zoom_in.shape[1]
            out_left = (w - zoom_in.shape[1]) // 2
            ow = zoom_in.shape[1]

        out = np.zeros_like(img)
        out[out_top : out_top + oh, out_left : out_left + ow] = zoom_in[
            zoom_top : zoom_top + sh, zoom_left : zoom_left + sw
        ]

    # If zoom_factor == 1, just return the input array
    else:
        out = img
    return out
