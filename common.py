"""Constants and helpers (ACL27)."""
import json
import os

import numpy as np

PHASES = ["Preparation", "Diagnosis", "FemoralTunnelCreation", "TibialTunnelCreation", "ACLReconstruction"]
NUM_CLASSES = len(PHASES)
SOURCE_FPS = 30

ALL_VIDEOS = list(range(1, 28))
TRAIN_VIDEOS = list(range(1, 19))
TEST_VIDEOS = list(range(19, 28))

FRAME_SIZE = 250
CROP = 240
CLIP_LEN = 10
WINDOW_LEN = 80

SPI_TRANSITIONS = [0.0, 0.073, 0.309, 0.534, 0.765, 1.0]


def frames_dir(data):
    return os.path.join(data, "frames")


def load_lists(data):
    with open(os.path.join(data, "lists.json")) as fh:
        d = json.load(fh)
    root = frames_dir(data)
    return {int(v): ([os.path.join(root, p) for p in x["frames"]], np.asarray(x["labels"], dtype=np.int64))
            for v, x in d.items()}


def load_mean_std(data):
    with open(os.path.join(data, "mean_std.json")) as fh:
        d = json.load(fh)
    return d["mean"], d["std"]


def spi_targets(labels):
    labels = np.asarray(labels)
    T = len(labels)
    t = np.arange(T, dtype=np.float64) / max(T - 1, 1)
    missing = [p for p in range(NUM_CLASSES) if p not in set(labels.tolist())]
    if not missing:
        return t.astype(np.float32)
    share = np.diff(np.array(SPI_TRANSITIONS))
    scale = 1.0 - share[missing].sum()
    offset = np.zeros(T)
    for p in missing:
        offset += share[p] * (labels > p)
    return (offset + scale * t).astype(np.float32)
