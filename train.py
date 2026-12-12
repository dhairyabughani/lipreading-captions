"""Train the lip reader on GRID.

Example:
  python train.py --cache data/cache --align-root data/grid/alignments --epochs 60
Validation uses *unseen speakers* (default s1 s2 s20 s22), the standard GRID protocol.
"""
import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import GridDataset, collate, list_speakers
from model import LipReader
from utils import error_rates, greedy_decode


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    refs, hyps = [], []
    for vids, _, in_len, _, texts in loader:
        logits = model(vids.to(device))
        hyps += greedy_decode(logits, in_len)
        refs += texts
    wer, cer = error_rates(refs, hyps)
    return wer, cer, list(zip(refs, hyps))[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--align-root", required=True)
    ap.add_argument("--val-speakers", nargs="+", default=["s1", "s2", "s20", "s22"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    all_spk = list_speakers(args.cache)
    train_spk = [s for s in all_spk if s not in args.val_speakers]
    val_spk = [s for s in all_spk if s in args.val_speakers]
    print(f"train speakers: {len(train_spk)} | val speakers: {val_spk}")

    train_ds = GridDataset(args.cache, args.align_root, train_spk, train=True)
    val_ds = GridDataset(args.cache, args.align_root, val_spk)
    train_dl = DataLoader(train_ds, args.bs, shuffle=True, num_workers=args.workers,
                          collate_fn=collate, drop_last=True)
    val_dl = DataLoader(val_ds, args.bs, num_workers=args.workers, collate_fn=collate)

    model = LipReader().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best_cer = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for vids, targets, in_len, tgt_len, _ in tqdm(train_dl, desc=f"epoch {epoch}"):
            vids, targets = vids.to(device), targets.to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                logits = model(vids)
            log_probs = logits.float().log_softmax(-1).permute(1, 0, 2)   # (T, B, V)
            loss = F.ctc_loss(log_probs, targets, in_len, tgt_len, blank=0, zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()

        wer, cer, samples = validate(model, val_dl, device)
        print(f"epoch {epoch}: loss {running / len(train_dl):.3f} | val WER {wer:.3%} CER {cer:.3%}")
        for ref, hyp in samples:
            print(f"   ref: {ref}\n   hyp: {hyp}")
        if cer < best_cer:
            best_cer = cer
            torch.save({"model": model.state_dict(), "val_wer": wer, "val_cer": cer, "epoch": epoch},
                       os.path.join(args.out, "best.pt"))
            print("   saved best.pt")


if __name__ == "__main__":
    main()
