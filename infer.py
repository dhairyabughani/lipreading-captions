"""Silent video -> captions (+ .srt subtitle file).

  python infer.py --ckpt checkpoints/best.pt --video my_clip.mp4 --srt out.srt

Long videos are split into 3-second windows (the length the model was trained on),
so caption timing is per-window and words at window edges can be cut.
"""
import argparse

import torch

from model import LipReader
from preprocess import extract_mouth_clip, read_frames
from utils import CLIP_FRAMES, FPS, greedy_decode, normalise_clip

MIN_WINDOW = 15  # drop trailing windows shorter than this many frames (0.6 s)


def load_model(ckpt: str, device: str = "cpu") -> LipReader:
    model = LipReader().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    return model.eval()


@torch.no_grad()
def predict_video(video_path: str, model: LipReader, device: str = "cpu", window: int = CLIP_FRAMES):
    """Returns a list of (start_sec, end_sec, text) caption segments."""
    frames, _ = read_frames(video_path)
    clip = extract_mouth_clip(frames)
    segments = []
    for start in range(0, len(clip), window):
        chunk = clip[start:start + window]
        if len(chunk) < MIN_WINDOW:
            continue
        x = normalise_clip(chunk).unsqueeze(0).to(device)      # (1, 1, T, H, W)
        text = greedy_decode(model(x))[0]
        if text:
            segments.append((start / FPS, (start + len(chunk)) / FPS, text))
    return segments


def _ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for i, (a, b, text) in enumerate(segments, 1):
            f.write(f"{i}\n{_ts(a)} --> {_ts(b)}\n{text}\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--srt", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    segs = predict_video(args.video, load_model(args.ckpt, device), device)
    for a, b, t in segs:
        print(f"[{a:6.2f}s - {b:6.2f}s] {t}")
    if args.srt:
        write_srt(segs, args.srt)
        print(f"wrote {args.srt}")


if __name__ == "__main__":
    main()
