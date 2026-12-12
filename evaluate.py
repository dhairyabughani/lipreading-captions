"""Evaluate a checkpoint on chosen GRID speakers and print WER / CER.

  python evaluate.py --ckpt checkpoints/best.pt --cache data/cache --align-root data/grid/alignments --speakers s1 s2 s20 s22
"""
import argparse

import torch
from torch.utils.data import DataLoader

from dataset import GridDataset, collate
from model import LipReader
from train import validate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--align-root", required=True)
    ap.add_argument("--speakers", nargs="+", default=["s1", "s2", "s20", "s22"])
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LipReader().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    dl = DataLoader(GridDataset(args.cache, args.align_root, args.speakers), args.bs, collate_fn=collate)
    wer, cer, samples = validate(model, dl, device)
    print(f"WER {wer:.2%} | CER {cer:.2%}")
    for ref, hyp in samples:
        print(f"ref: {ref}\nhyp: {hyp}\n")


if __name__ == "__main__":
    main()
