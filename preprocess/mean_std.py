"""Mean and standard deviation of the training frames."""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import TRAIN_VIDEOS, load_lists


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    args = p.parse_args()
    lists = load_lists(args.data)
    s = np.zeros(3); s2 = np.zeros(3); n = 0
    for v in TRAIN_VIDEOS:
        for path in lists[v][0]:
            a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64).reshape(-1, 3) / 255.0
            s += a.sum(0); s2 += (a * a).sum(0); n += len(a)
        print(f"video {v:02d} done", flush=True)
    mean = s / n
    std = np.sqrt(s2 / n - mean * mean)
    out = {"mean": mean.tolist(), "std": std.tolist()}
    with open(os.path.join(args.data, "mean_std.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(out)


if __name__ == "__main__":
    main()
