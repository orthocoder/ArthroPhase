"""Stage 1: training, BatchNorm re-estimation, feature extraction."""
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import ALL_VIDEOS, CLIP_LEN, CROP, NUM_CLASSES, TRAIN_VIDEOS, load_lists, load_mean_std
from dataset import ClipDataset, FrameDataset, crop_normalize, train_view, zoom_frames
from models import ResNetTransformer


def reestimate_bn(model, dataset, mean, std, seed, batches=20, skip=160, workers=8):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True,
                        persistent_workers=workers > 0)
    model.eval()
    bn_layers = [m for m in model.share.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bn_layers:
        m.reset_running_stats(); m.momentum = None; m.train()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if i == skip + batches:
                break
            x = train_view(x.cuda(non_blocking=True), CROP, mean, std)
            if i < skip:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model.spatial(x.flatten(0, 1).contiguous(memory_format=torch.channels_last))
    for m in bn_layers:
        m.momentum = 0.1
    model.eval()


def extract_features(model, lists, mean, std, out, batch=256, workers=8):
    os.makedirs(out, exist_ok=True)
    paths = [path for v in ALL_VIDEOS for path in lists[v][0]]
    loader = DataLoader(FrameDataset(paths), batch_size=batch, num_workers=workers, pin_memory=True)
    spatial = torch.empty(len(paths), 2048, device="cuda")
    pos = 0
    with torch.no_grad():
        for x in loader:
            x = crop_normalize(zoom_frames(x.cuda(non_blocking=True))[:, None], CROP, mean, std, train=False)[:, 0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = model.spatial(x.contiguous(memory_format=torch.channels_last))
            spatial[pos:pos + len(x)] = f.float()
            pos += len(x)
        start = 0
        for v in ALL_VIDEOS:
            T = len(lists[v][0])
            sp = spatial[start:start + T]
            start += T
            ar = torch.arange(T, device="cuda")
            win = (ar[:, None] - (CLIP_LEN - 1) + torch.arange(CLIP_LEN, device="cuda")[None]).clamp(0, T - 1)
            feats = torch.empty(T, 2048, device="cuda")
            for s in range(0, T, 1024):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f, _ = model.temporal(sp[win[s:s + 1024]])
                feats[s:s + len(f)] = f.float()
            np.save(os.path.join(out, f"video{v:02d}.npy"), feats.half().cpu().numpy())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/stage1")
    p.add_argument("--features", default="runs/features")
    p.add_argument("--epochs", default=30, type=int)
    p.add_argument("--batch", default=32, type=int, help="clips per optimiser step")
    p.add_argument("--micro", default=16, type=int, help="clips per forward pass (gradients are accumulated)")
    p.add_argument("--lr", default=5e-6, type=float)
    p.add_argument("--lr-step", default=10, type=int)
    p.add_argument("--lr-gamma", default=0.1, type=float)
    p.add_argument("--seed", default=31, type=int)
    p.add_argument("--workers", default=10, type=int)
    p.add_argument("--resume", action="store_true", help="continue from <out>/checkpoint.pth")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "train.log"), "a", buffering=1)

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n")

    log(f"args: {vars(args)}")
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    lists = load_lists(args.data)
    mean, std = load_mean_std(args.data)
    train_ds = ClipDataset([lists[v] for v in TRAIN_VIDEOS], CLIP_LEN)
    log(f"{len(train_ds)} training clips from {len(TRAIN_VIDEOS)} videos")

    model = ResNetTransformer(CLIP_LEN, NUM_CLASSES).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)
    ckpt_path = os.path.join(args.out, "checkpoint.pth")
    start_epoch = 0
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cuda")
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        log(f"resumed at epoch {start_epoch + 1}")

    accum = max(1, args.batch // args.micro)
    loader = DataLoader(train_ds, batch_size=args.micro, shuffle=True, num_workers=args.workers, pin_memory=True,
                        drop_last=True, persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers > 0 else None)
    steps = len(loader) // accum
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time(); loss_sum = 0.0; correct = 0; n = 0; step = 0
        optimizer.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(loader, 1):
            x = train_view(x.cuda(non_blocking=True), CROP, mean, std)
            y = y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x)
            loss = F.cross_entropy(logits.float(), y)
            (loss / accum).backward()
            loss_sum += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)
            if i % accum == 0:
                optimizer.step(); optimizer.zero_grad(set_to_none=True); step += 1
                if step % 100 == 0:
                    log(f"epoch {epoch + 1} step {step}/{steps} loss {loss_sum / n:.4f} acc {correct / n:.4f} "
                        f"elapsed {(time.time() - t0) / 60:.1f} min")
        scheduler.step()
        log(f"epoch {epoch + 1} done: train loss {loss_sum / max(n, 1):.4f} acc {correct / max(n, 1):.4f} "
            f"time {(time.time() - t0) / 60:.1f} min")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "epoch": epoch}, ckpt_path)
    del loader

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    reestimate_bn(model, train_ds, mean, std, args.seed)
    torch.save({"model": model.state_dict()}, os.path.join(args.out, "stage1.pth"))
    extract_features(model, lists, mean, std, args.features)
    log("finished")


if __name__ == "__main__":
    main()
