"""GRID dataset over pre-cropped mouth clips (.npy) + word alignments (.align)."""
import os
from glob import glob

import numpy as np
import torch
from torch.utils.data import Dataset

from utils import CLIP_FRAMES, IMG_H, IMG_W, encode, normalise_clip


def list_speakers(cache_root: str):
    return sorted(d for d in os.listdir(cache_root) if os.path.isdir(os.path.join(cache_root, d)))


def parse_align(path: str) -> str:
    words = []
    for line in open(path):
        parts = line.split()
        if len(parts) == 3 and parts[2] not in ("sil", "sp"):
            words.append(parts[2])
    return " ".join(words)


class GridDataset(Dataset):
    def __init__(self, cache_root, align_root, speakers, train=False):
        self.train = train
        self.items = []
        for spk in speakers:
            for npy in sorted(glob(os.path.join(cache_root, spk, "*.npy"))):
                name = os.path.splitext(os.path.basename(npy))[0]
                align = os.path.join(align_root, spk, name + ".align")
                if os.path.exists(align):
                    self.items.append((npy, align))
        if not self.items:
            raise RuntimeError("No (clip, alignment) pairs found - check --cache / --align-root paths.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        npy, align = self.items[i]
        clip = np.load(npy)[:CLIP_FRAMES]
        n = len(clip)
        if self.train and np.random.rand() < 0.5:   # horizontal flip augmentation
            clip = clip[:, :, ::-1].copy()
        if n < CLIP_FRAMES:                          # pad short clips with the last frame
            pad = np.repeat(clip[-1:], CLIP_FRAMES - n, axis=0)
            clip = np.concatenate([clip, pad])
        text = parse_align(align)
        return normalise_clip(clip), torch.tensor(encode(text), dtype=torch.long), n, text


def collate(batch):
    vids = torch.stack([b[0] for b in batch])                       # (B, 1, T, H, W)
    max_len = max(len(b[1]) for b in batch)
    targets = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, b in enumerate(batch):
        targets[i, : len(b[1])] = b[1]
    in_len = torch.tensor([b[2] for b in batch], dtype=torch.long)
    tgt_len = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    return vids, targets, in_len, tgt_len, [b[3] for b in batch]
