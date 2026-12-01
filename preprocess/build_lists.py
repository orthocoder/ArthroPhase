"""Frame and label lists."""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ALL_VIDEOS, PHASES, SOURCE_FPS, frames_dir

PHASE_ID = {name: i for i, name in enumerate(PHASES)}


def frame_number(path):
    return int(re.search(r"-(\d+)\.jpg$", path).group(1))


def read_labels(path):
    out = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            i, lab = int(parts[0]), PHASE_ID[parts[1]]
            if i == len(out):
                out.append(lab)
            else:
                assert i == len(out) - 1 and out[i] == lab, (path, line)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", required=True, help="folder with video01-phase.txt .. video27-phase.txt")
    p.add_argument("--data", default="data")
    args = p.parse_args()
    lists = {}
    for v in ALL_VIDEOS:
        name = f"video{v:02d}"
        frames = sorted(glob.glob(os.path.join(frames_dir(args.data), name, f"{name}-*.jpg")), key=frame_number)
        assert frames and frame_number(frames[-1]) == len(frames), f"{name}: frames missing"
        labels = read_labels(os.path.join(args.labels, f"{name}-phase.txt"))[::SOURCE_FPS]
        n = min(len(frames), len(labels))
        lists[v] = {"frames": [f"{name}/{os.path.basename(f)}" for f in frames[:n]], "labels": labels[:n]}
        print(f"{name}: {n} frames, phases {sorted(set(labels[:n]))}", flush=True)
    with open(os.path.join(args.data, "lists.json"), "w") as fh:
        json.dump(lists, fh)


if __name__ == "__main__":
    main()
