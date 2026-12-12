"""Gradio demo: upload a silent video of a speaker's face, get captions + an .srt file.

  python app.py --ckpt checkpoints/best.pt
"""
import argparse
import tempfile

import gradio as gr
import torch

from infer import load_model, predict_video, write_srt

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/best.pt")
ap.add_argument("--share", action="store_true")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(args.ckpt, device)


def run(video_path):
    if video_path is None:
        return "Please upload a video.", None
    try:
        segs = predict_video(video_path, model, device)
    except ValueError as e:
        return f"Error: {e}", None
    if not segs:
        return "(no speech recognised)", None
    text = "\n".join(f"[{a:.1f}s - {b:.1f}s] {t}" for a, b, t in segs)
    srt_path = tempfile.NamedTemporaryFile(suffix=".srt", delete=False).name
    write_srt(segs, srt_path)
    return text, srt_path


demo = gr.Interface(
    fn=run,
    inputs=gr.Video(label="Silent video (frontal face, clearly visible lips)"),
    outputs=[gr.Textbox(label="Predicted captions"), gr.File(label="Download .srt")],
    title="Lip Reading -> Captions",
    description="Trained on the GRID corpus: works best on frontal faces speaking GRID-style "
                "sentences. It will not generalise to arbitrary speech (see README).",
)

if __name__ == "__main__":
    demo.launch(share=args.share)
