"""Stage 2: training and evaluation."""
import argparse
import os
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from common import ALL_VIDEOS, NUM_CLASSES, TEST_VIDEOS, TRAIN_VIDEOS, WINDOW_LEN, load_lists, spi_targets
from models import FeatureTransformer

BOUNDARY = 10


def _segments(mask):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    return list(zip(np.concatenate([[idx[0]], idx[cuts + 1]]), np.concatenate([idx[cuts], [idx[-1]]])))


def errors(gt, pred):
    diff = pred.astype(np.int64) - gt.astype(np.int64)
    for p in range(NUM_CLASSES):
        for s, e in _segments(gt == p):
            t = int(min(BOUNDARY, e - s + 1))
            head = diff[s:s + t]; head[head == -1] = 0
            tail = diff[e - t + 1:e + 1]; tail[tail == 1] = 0
    return diff


def evaluate(gts, preds):
    acc, prec, rec, jac = [], [], [], []
    for v in sorted(gts):
        gt, pred = np.asarray(gts[v]), np.asarray(preds[v])
        diff = errors(gt, pred)
        P = np.full(NUM_CLASSES, np.nan); R = np.full(NUM_CLASSES, np.nan); J = np.full(NUM_CLASSES, np.nan)
        for p in range(NUM_CLASSES):
            g, q = gt == p, pred == p
            if g.sum() == 0:
                continue
            tp = np.sum(diff[g | q] == 0)
            J[p] = 100.0 * tp / (g | q).sum()
            R[p] = 100.0 * tp / g.sum()
            if q.sum() > 0:
                P[p] = 100.0 * tp / q.sum()
        acc.append(100.0 * np.mean(diff == 0)); prec.append(P); rec.append(R); jac.append(J)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prec, rec, jac = (float(np.nanmean(np.nanmean(np.minimum(np.array(x), 100), 0))) for x in (prec, rec, jac))
    return float(np.mean(acc)), float(np.std(acc)), prec, rec, jac


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--features", default="runs/features")
    p.add_argument("--out", default="runs/stage2")
    p.add_argument("--epochs", default=30, type=int)
    p.add_argument("--batch", default=32, type=int)
    p.add_argument("--lr", default=5e-6, type=float)
    p.add_argument("--lr-step", default=10, type=int)
    p.add_argument("--lr-gamma", default=0.1, type=float)
    p.add_argument("--lam", default=0.5, type=float, help="weight of the phase loss; 1 - lam weighs the SPI loss")
    p.add_argument("--stride", default=7, type=int, help="one training window every N frames")
    p.add_argument("--seed", default=31, type=int)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dev = torch.device("cuda")
    lists = load_lists(args.data)
    labels = {v: lists[v][1] for v in ALL_VIDEOS}
    feats, offset, pos = [], {}, 0
    for v in ALL_VIDEOS:
        f = np.load(os.path.join(args.features, f"video{v:02d}.npy"))
        assert len(f) == len(labels[v]), (v, f.shape, len(labels[v]))
        feats.append(torch.from_numpy(f)); offset[v] = pos; pos += len(f)
    feats = torch.cat(feats).to(dev)
    labels_all = torch.cat([torch.from_numpy(labels[v]) for v in ALL_VIDEOS]).to(dev)
    spi_all = torch.cat([torch.from_numpy(spi_targets(labels[v])) for v in ALL_VIDEOS]).to(dev)

    def windows(videos, stride=1):
        rows = []
        for v in videos:
            t = torch.arange(0, len(labels[v]), stride)
            rows.append(offset[v] + (t[:, None] - (WINDOW_LEN - 1) + torch.arange(WINDOW_LEN)[None]).clamp_min(0))
        return torch.cat(rows).to(dev)

    train_idx = windows(TRAIN_VIDEOS, args.stride)
    test_idx = windows(TEST_VIDEOS)
    train_y, train_spi = labels_all[train_idx[:, -1]], spi_all[train_idx[:, -1]]
    n_train = len(train_idx)
    steps = n_train // args.batch

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = FeatureTransformer(WINDOW_LEN, NUM_CLASSES).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)
    seed_base = 2000000 + 100000 * args.seed
    for epoch in range(args.epochs):
        epoch_seed = args.seed if epoch == 0 else seed_base + 1000 * epoch
        if epoch > 0:
            torch.manual_seed(epoch_seed)
        g = torch.Generator(device=dev); g.manual_seed(epoch_seed)
        order = torch.randperm(n_train, device=dev, generator=g)
        model.train()
        loss_sum = 0.0
        for i in range(steps):
            b = order[i * args.batch:(i + 1) * args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, spi = model(feats[train_idx[b]])
            logits, spi = logits.float(), spi.float()
            loss = args.lam * F.cross_entropy(logits, train_y[b]) + (1 - args.lam) * F.l1_loss(spi, train_spi[b])
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            loss_sum += loss.item()
        scheduler.step()
        print(f"epoch {epoch + 1}/{args.epochs} loss {loss_sum / steps:.4f}", flush=True)

    model.eval()
    out_phase, out_spi = [], []
    with torch.no_grad():
        for s in range(0, len(test_idx), 1024):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, spi = model(feats[test_idx[s:s + 1024]])
            out_phase.append(logits.argmax(1).cpu()); out_spi.append(spi.float().cpu())
    out_phase, out_spi = torch.cat(out_phase).numpy(), torch.cat(out_spi).numpy()
    gts, preds, spis, pos = {}, {}, {}, 0
    for v in TEST_VIDEOS:
        T = len(labels[v])
        gts[v] = labels[v]; preds[v] = out_phase[pos:pos + T]; spis[v] = out_spi[pos:pos + T]; pos += T
    torch.save({"model": model.state_dict(), "args": vars(args)}, os.path.join(args.out, "stage2.pth"))
    np.savez_compressed(os.path.join(args.out, "predictions.npz"),
                        **{f"video{v:02d}_phase": preds[v] for v in TEST_VIDEOS}, **{f"video{v:02d}_spi": spis[v] for v in TEST_VIDEOS})

    acc, std, prec, rec, jac = evaluate(gts, preds)
    print(f"accuracy {acc:.2f} +/- {std:.2f}  precision {prec:.2f}  recall {rec:.2f}  Jaccard {jac:.2f}")
    print(f"SPI error {100 * np.mean([np.mean(np.abs(spi_targets(gts[v]) - spis[v])) for v in TEST_VIDEOS]):.2f} %")


if __name__ == "__main__":
    main()
