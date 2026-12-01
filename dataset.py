"""Frame loading and image pipeline of stage 1."""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

ZOOM = 1.2

SCALE = (0.4, 1.0)
RATIO = (3 / 4, 4 / 3)
FLIP = 0.5
JITTER = 0.3
ROTATE = 15.0
ERASE = 0.25


def load_frame(path):
    with Image.open(path) as img:
        return torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1)


class ClipDataset(Dataset):
    def __init__(self, videos, clip_len):
        self.clip_len = clip_len
        self.paths, self.labels, self.ends = [], [], []
        for paths, labels in videos:
            start = len(self.paths)
            self.paths.extend(paths)
            self.labels.extend(labels.tolist())
            self.ends.extend((start + t, start) for t in range(len(paths)))

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        end, start = self.ends[i]
        idx = [max(start, end - self.clip_len + 1 + j) for j in range(self.clip_len)]
        return torch.stack([load_frame(self.paths[k]) for k in idx]), self.labels[end]


class FrameDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_frame(self.paths[i])


def augment_clips(imgs):
    B, L, C, H, W = imgs.shape
    dev = imgs.device
    x = imgs.flatten(0, 1).float() / 255.0

    def rnd(*shape):
        return torch.rand(*shape, device=dev)

    area = SCALE[0] + (SCALE[1] - SCALE[0]) * rnd(B)
    r = torch.exp(math.log(RATIO[0]) + (math.log(RATIO[1]) - math.log(RATIO[0])) * rnd(B))
    w = torch.sqrt(area * r).clamp(max=1.0)
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (2 * rnd(B) - 1) * (1 - w)
    cy = (2 * rnd(B) - 1) * (1 - h)
    sign = torch.where(rnd(B) < FLIP, -1.0, 1.0)
    ang = (2 * rnd(B) - 1) * math.radians(ROTATE)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = w * sign * cos; theta[:, 0, 1] = -w * sign * sin; theta[:, 0, 2] = cx
    theta[:, 1, 0] = h * sin;        theta[:, 1, 1] = h * cos;         theta[:, 1, 2] = cy
    grid = F.affine_grid(theta.repeat_interleave(L, 0), (B * L, C, H, W), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    def factor():
        return (1 + (2 * rnd(B) - 1) * JITTER).repeat_interleave(L).view(B * L, 1, 1, 1)

    x = x * factor()
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * factor() + mean
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (x - gray) * factor() + gray

    eh = ((0.1 + 0.2 * rnd(B)) * H).long(); ew = ((0.1 + 0.2 * rnd(B)) * W).long()
    ey = (rnd(B) * (H - eh)).long(); ex = (rnd(B) * (W - ew)).long()
    on = rnd(B) < ERASE
    yy = torch.arange(H, device=dev)[None, :, None]; xx = torch.arange(W, device=dev)[None, None, :]
    box = (yy >= ey[:, None, None]) & (yy < (ey + eh)[:, None, None]) & (xx >= ex[:, None, None]) & (xx < (ex + ew)[:, None, None])
    box = (box & on[:, None, None]).repeat_interleave(L, 0)[:, None]
    x = torch.where(box, torch.full_like(x, 0.5), x)
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).view(B, L, C, H, W)


def crop_normalize(x, crop, mean, std, train):
    B, L, C, H, W = x.shape
    if train:
        out = []
        for b in range(B):
            y0, x0 = random.randint(0, H - crop), random.randint(0, W - crop)
            clip = x[b, :, :, y0:y0 + crop, x0:x0 + crop]
            if random.random() < 0.5:
                clip = clip.flip(-1)
            out.append(clip)
        x = torch.stack(out)
    else:
        y0, x0 = (H - crop) // 2, (W - crop) // 2
        x = x[:, :, :, y0:y0 + crop, x0:x0 + crop]
    mean = torch.tensor(mean, device=x.device).view(1, 1, 3, 1, 1)
    std = torch.tensor(std, device=x.device).view(1, 1, 3, 1, 1)
    return (x.float() / 255.0 - mean) / std


def train_view(x, crop, mean, std):
    return crop_normalize(augment_clips(x), crop, mean, std, train=True)


def zoom_frames(x, zoom=ZOOM):
    size = (int(round(x.shape[-2] * zoom)), int(round(x.shape[-1] * zoom)))
    y = F.interpolate(x.float(), size=size, mode="bilinear", align_corners=False)
    return y.round().clamp(0, 255).to(torch.uint8)
