"""Shared helpers: vocabulary, CTC decoding, WER/CER, clip normalisation."""
import numpy as np
import torch

# Index 0 is the CTC blank.
VOCAB = ["<blank>"] + list("abcdefghijklmnopqrstuvwxyz") + [" "]
CHAR2IDX = {c: i for i, c in enumerate(VOCAB)}
IDX2CHAR = {i: c for c, i in CHAR2IDX.items()}

FPS = 25          # GRID frame rate; inference resamples videos to this
CLIP_FRAMES = 75  # GRID clips are 3 s long
IMG_H, IMG_W = 64, 128


def encode(text: str):
    return [CHAR2IDX[c] for c in text.lower() if c in CHAR2IDX and len(c) == 1]


def greedy_decode(logits: torch.Tensor, lengths=None):
    """logits: (B, T, V). Returns list[str] using CTC collapse (merge repeats, drop blanks)."""
    best = logits.argmax(-1).cpu().numpy()
    out = []
    for b in range(best.shape[0]):
        seq = best[b][: int(lengths[b])] if lengths is not None else best[b]
        chars, prev = [], -1
        for idx in seq:
            if idx != prev and idx != 0:
                chars.append(IDX2CHAR[int(idx)])
            prev = idx
        out.append(" ".join("".join(chars).split()))
    return out


def edit_distance(ref, hyp) -> int:
    """Levenshtein distance between two sequences (strings or lists)."""
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev = cur
    return d[len(hyp)]


def error_rates(refs, hyps):
    """Corpus-level (WER, CER) as fractions."""
    w_err = w_tot = c_err = c_tot = 0
    for r, h in zip(refs, hyps):
        rw, hw = r.split(), h.split()
        w_err += edit_distance(rw, hw)
        w_tot += max(len(rw), 1)
        c_err += edit_distance(r, h)
        c_tot += max(len(r), 1)
    return w_err / max(w_tot, 1), c_err / max(c_tot, 1)


def normalise_clip(clip: np.ndarray) -> torch.Tensor:
    """uint8 (T, H, W) grayscale -> float tensor (1, T, H, W), zero-mean / unit-std per clip."""
    x = torch.from_numpy(clip.astype(np.float32)) / 255.0
    x = (x - x.mean()) / (x.std() + 1e-6)
    return x.unsqueeze(0)
