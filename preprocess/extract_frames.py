"""Videos -> frames (1 frame per second, 250 x 250)."""
import argparse
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ALL_VIDEOS, FRAME_SIZE, frames_dir


def extract(v, args):
    name = f"video{v:02d}"
    dst = os.path.join(frames_dir(args.data), name)
    os.makedirs(dst, exist_ok=True)
    if glob.glob(os.path.join(dst, f"{name}-*.jpg")):
        return name, "exists"
    cmd = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", os.path.join(args.videos, f"video{v}.mp4"),
           "-vf", f"fps=1,scale={FRAME_SIZE}:{FRAME_SIZE}", "-q:v", "2", "-threads", "2", os.path.join(dst, f"{name}-%d.jpg")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return name, f"FAILED: {r.stderr.strip()[:300]}"
    return name, f"{len(glob.glob(os.path.join(dst, f'{name}-*.jpg')))} frames"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", required=True, help="folder with video1.mp4 .. video27.mp4")
    p.add_argument("--data", default="data")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    with ThreadPoolExecutor(args.jobs) as ex:
        for name, msg in ex.map(lambda v: extract(v, args), ALL_VIDEOS):
            print(f"{name}: {msg}", flush=True)


if __name__ == "__main__":
    main()
