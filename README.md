# Lip Reading -> Captions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dhairyabughani/lipreading-captions/blob/main/notebooks/demo.ipynb)

A deep-learning model that reads lips from **silent video** and turns them into **text captions** (with an optional `.srt` subtitle file).

![Demo: silent GRID clip in, captions out](assets/demo.gif)

*Demo on a clip from a validation speaker (never seen in training).*
*Reference: "bin blue at f two now" → model output: "place blue an j two soon". Not perfect (≈39% WER overall), which is why the results below are reported honestly.*

**Pipeline:** video -> face/lip detection (MediaPipe) -> 64x128 grayscale mouth crops -> 3D-CNN -> Bi-GRU -> CTC -> text.
The architecture follows [LipNet](https://arxiv.org/abs/1611.01599) (Assael et al., 2016).

> > **Status:** trained baseline (GRID, 6 speakers) with results below. See [Limitations](#limitations) before judging the demo.

## Run it yourself

1. Clone this repo and install requirements: `pip install -r requirements.txt`
2. Download `best.pt` from [Hugging Face – Dhairya11/lipreading-grid](https://huggingface.co/Dhairya11/lipreading-grid) and put it in a folder named `checkpoints/`.
3. Caption a video: `python infer.py --ckpt checkpoints/best.pt --video your_clip.mp4 --srt captions.srt`
4. Or launch the web demo: `python app.py --ckpt checkpoints/best.pt`

The model was trained on GRID, so it works on GRID-style clips (frontal face, fixed sentence grammar), not on arbitrary speech.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Get the data (GRID corpus)

```bash
SPEAKERS="1 2 3 4" bash download_grid.sh   # small subset to test the pipeline
bash download_grid.sh                       # full corpus (33 speakers, ~33k clips)
```

Please read the GRID page for its terms and cite Cooke et al. (2006). Dataset files are git-ignored; never commit them.

## 2. Preprocess (crop mouths once, cache as `.npy`)

```bash
python preprocess.py --grid-root data/grid --out data/cache
```

Lip detection uses MediaPipe (the current Tasks `FaceLandmarker`, which downloads a ~4 MB model file to `~/.cache/lipreading` on first run; older MediaPipe versions use the legacy Face Mesh instead). If MediaPipe can't be installed, it falls back to an OpenCV Haar face detector with a coarser mouth box (`--backend haar`; needs OpenCV 4, since OpenCV 5 no longer ships the cascade file). Check a few cached crops by eye before training: if the mouths are cut off or off-centre, training will fail silently.

## 3. Train

```bash
python train.py --cache data/cache --align-root data/grid/alignments --epochs 60
```

Validation uses **unseen speakers** (`s1 s2 s20 s22`), the standard GRID protocol. A free Colab/Kaggle GPU is enough.

## 4. Evaluate

```bash
python evaluate.py --ckpt checkpoints/best.pt --cache data/cache --align-root data/grid/alignments
```

## 5. Caption a video

```bash
python infer.py --ckpt checkpoints/best.pt --video my_clip.mp4 --srt captions.srt
python app.py --ckpt checkpoints/best.pt        # Gradio web demo
```

## Results

| Model | Training data | Eval split | WER | CER |
|---|---|---|---|---|
| 3D-CNN + BiGRU + CTC (this repo) | GRID, 6 speakers, 60 epochs (best @ epoch 54) | validation: unseen speakers s1, s2, s20, s22 | 39.2% | 22.9% |



## Limitations
- Trained on only 6 speakers, so the model overfits (train loss ~0.04 vs. validation WER ~39%). Accuracy on unseen speakers would improve substantially with more training speakers, as in the original LipNet setup. The checkpoint was selected on this same validation set, so the reported numbers are validation, not held-out test, results.
- Trained on **GRID**: short, fixed-grammar sentences (command-colour-preposition-letter-digit-adverb) with a small vocabulary. It will **not** transcribe arbitrary speech.
- Works best on frontal, well-lit faces at roughly GRID framing. Pose, lighting, beards, and new speakers hurt accuracy.
- Many sounds look identical on the lips (e.g. p/b/m), so open-vocabulary lip reading is inherently ambiguous.
- Long videos are split into 3-second windows, so words can be cut at window boundaries.

## Roadmap

- [ ] Evaluate pretrained open-vocabulary models (e.g. Auto-AVSR, AV-HuBERT) on LRS2/LRS3 and compare against this baseline (check dataset licences).
- [ ] Beam search + language-model rescoring.
- [ ] Mouth-crop preview in the demo.
- [ ] Data augmentation (random crop, brightness, time masking).

## Project layout

| File | Purpose |
|---|---|
| `preprocess.py` | MediaPipe lip detection and cropping |
| `dataset.py` | GRID dataset + collate function |
| `model.py` | 3D-CNN + BiGRU model |
| `train.py` / `evaluate.py` | Training loop (CTC) and WER/CER evaluation |
| `infer.py` | Video -> captions / `.srt` |
| `app.py` | Gradio demo |

## References

- Assael et al., *LipNet: End-to-End Sentence-level Lipreading*, 2016.
- Cooke et al., *An audio-visual corpus for speech perception and automatic speech recognition*, JASA 2006.
