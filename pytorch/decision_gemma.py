#!/usr/bin/env python3
"""Gemma-video-classifier-1 on PyTorch: video or image in, decisions out. It does not generate text.

Command line:
  python decision_gemma.py classify clip.mp4
  python decision_gemma.py expressions face.mp4 --every 0.5

Library:
  from decision_gemma import DecisionGemma, read_clip
  m = DecisionGemma()
  m.classify([read_clip("clip.mp4")], top=5)       # 735 actions -> [{"label", "description", "confidence", "probs"}]
  m.classify([pil_face], head="expressions")       # a list of PIL images"""
import argparse, json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
N_PAD, N_EOS, N_BOS, N_BOI, N_EOI = range(5)     # the 5 text tokens kept in the trimmed vocabulary
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi"}


class DecisionGemma:
    def __init__(self, folder=HERE, device=None, dtype=None):
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoImageProcessor, AutoVideoProcessor
        from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model
        folder = Path(folder)
        auto = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device or auto
        self.dtype = dtype or (torch.bfloat16 if self.device != "cpu" else torch.float32)   # never float16
        self.cfg = json.loads((folder / "decision_config.json").read_text())
        model = EmbeddingGemma2Model(AutoConfig.from_pretrained(folder))      # no audio, 5-token vocabulary
        missing, unexpected = model.load_state_dict(load_file(folder / "model.safetensors"), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"weights do not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.model = model.to(self.device, self.dtype).eval()
        self.readout = {k.split(".")[0]: v.to(self.device, torch.float32)
                        for k, v in load_file(folder / "heads/readout.safetensors").items()}
        w = load_file(folder / "heads/actions.safetensors")                   # trained head: logits = W·v + b
        self.linear = {"actions": tuple(w[k].to(self.device, torch.float32) for k in ("weight", "bias"))}
        self.cfg["heads"]["actions"] = json.loads((folder / "heads/actions.json").read_text())
        self.calibration = json.loads((folder / "heads/calibration.json").read_text())
        self.video_proc = AutoVideoProcessor.from_pretrained(folder / "video")
        self.image_proc = AutoImageProcessor.from_pretrained(folder / "image")
        self.set_tokens(self.cfg["vision_tokens"])

    def set_tokens(self, n):
        """Vision tokens per frame. 70/140/280... are official; below 70 is experimental (faster, less accurate)."""
        import transformers.models.embedding_gemma2.video_processing_embedding_gemma2 as evp
        import transformers.models.gemma4.image_processing_gemma4 as ip
        import transformers.models.gemma4.image_processing_pil_gemma4 as ipp
        import transformers.models.gemma4.video_processing_gemma4 as vp
        for mod in (vp, ip, ipp, evp):
            if n not in mod._SUPPORTED_SOFT_TOKENS:
                mod._SUPPORTED_SOFT_TOKENS = tuple(sorted({*mod._SUPPORTED_SOFT_TOKENS, n}))
        self.video_proc.max_soft_tokens = n
        self.image_proc.max_soft_tokens = n

    @torch.inference_mode()
    def embed(self, inputs):
        """inputs: a list of clips (each a list of PIL frames) or a list of PIL images, not mixed -> (B, 768), normalised."""
        if isinstance(inputs[0], (list, tuple)):
            f = self.video_proc(videos=list(inputs), return_tensors="pt")
            pv, pos = f["pixel_values_videos"], f["video_position_ids"]
            frames = f.get("num_frames_per_video")
            if frames is None:
                frames = torch.tensor([len(c) for c in inputs])
            feats = self.model.get_video_features(pv.to(self.device, self.dtype), pos.to(self.device),
                                                  frames.to(self.device)).pooler_output
        else:
            f = self.image_proc(images=list(inputs), return_tensors="pt")
            pv, pos = f["pixel_values"], f["image_position_ids"]
            frames = torch.ones(len(inputs), dtype=torch.long)
            feats = self.model.get_image_features(pv.to(self.device, self.dtype), pos.to(self.device)).pooler_output
        # vision tokens per frame (the vision tower pools 3x3 patches and drops the padding)
        k2 = self.model.config.vision_config.pooling_kernel_size ** 2
        per_frame = list(torch.split((pos != -1).all(-1).sum(-1).cpu() // k2, frames.tolist()))
        # sequence: <bos> (<boi> slot*n <eoi>) * frames <eos>, padded on the right
        seqs = []
        for clip in per_frame:
            s = [N_BOS]
            for n in clip.tolist():
                s += [N_BOI] + [N_PAD] * n + [N_EOI]
            seqs.append(s + [N_EOS])
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), N_PAD, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        slots = torch.zeros((len(seqs), L), dtype=torch.bool)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
            j = 1
            for n in per_frame[i].tolist():
                slots[i, j + 1:j + 1 + n] = True
                j += n + 2
        ids, mask, slots = ids.to(self.device), mask.to(self.device), slots.to(self.device)
        x = self.model.language_model.embed_tokens(ids)
        x = x.masked_scatter(slots.unsqueeze(-1).expand_as(x), torch.cat(list(feats), 0).to(x.dtype))
        h = self.model.language_model(inputs_embeds=x, attention_mask=mask).last_hidden_state.float()
        m = mask.unsqueeze(-1).float()
        return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)

    def classify(self, inputs, head="actions", top=None):
        """head: "actions" (735), "expressions" (7) or "activities" (12). top=None returns every probability."""
        c, v = self.cfg["heads"][head], self.embed(inputs)
        if head in self.linear:
            W, b = self.linear[head]
            logits = (v @ W.T + b) / self.calibration[f"choice_{head}"]["tau"]
        else:
            logits = (v @ self.readout[head].T) * c["temperature"]
        out, labels = [], c["labels"]
        for p in torch.softmax(logits, -1).cpu().numpy():
            k = int(p.argmax())
            out.append({"label": labels[k]["key"], "description": labels[k]["description"], "confidence": round(float(p[k]), 4),
                        "probs": {labels[i]["key"]: round(float(p[i]), 4)
                                  for i in (np.argsort(-p)[:top] if top else range(len(p)))}})
        return out

    def expressions(self, path, every=0.5, batch=8):
        """Facial expression along a close-up video, one frame every `every` seconds
        (happy, sad, angry, surprise, fear, disgust, neutral). -> [{"t", "expression", "confidence", "probs"}]"""
        frames, out = read_frames(path, every), []
        for k in range(0, len(frames), batch):
            times, images = zip(*frames[k:k + batch])
            for t, r in zip(times, self.classify(list(images), "expressions")):
                out.append({"t": round(float(t), 2), "expression": r["label"], "confidence": r["confidence"], "probs": r["probs"]})
        return out


def _grab(path, pick):
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(path))
    fps, out = cap.get(cv2.CAP_PROP_FPS) or 25, []
    for i in pick(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), fps):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            out.append((i / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
    cap.release()
    return out


def read_clip(path, n=4, start=None, end=None):
    """n frames spread between start and end (seconds) -> [PIL image]. By default, between 5 % and 95 % of the video."""
    def spread(total, fps):
        a = int(start * fps) if start is not None else total * 0.05
        b = min(total - 1, int(end * fps)) if end is not None else max(total * 0.95 - 1, 0)
        return np.linspace(a, b, n).round().astype(int)
    return [im for _, im in _grab(path, spread)]


def read_frames(path, every=0.5):
    """One frame every `every` seconds of a video -> [(second, PIL image)]."""
    return _grab(path, lambda total, fps: np.arange(0, total, max(1, round(fps * every))).astype(int))


def main():
    ap = argparse.ArgumentParser(description="Gemma-video-classifier-1 (PyTorch)")
    ap.add_argument("command", choices=["classify", "expressions"])
    ap.add_argument("path", help="video or image")
    ap.add_argument("--model", default=str(HERE))
    ap.add_argument("--head", default="actions", choices=["actions", "expressions", "activities"])
    ap.add_argument("--every", type=float, default=0.5, help="expressions: seconds between frames")
    a = ap.parse_args()
    m = DecisionGemma(a.model)
    if a.command == "expressions":
        previous = None
        for r in m.expressions(a.path, a.every):
            if r["expression"] != previous:
                print(f'{r["t"]:6.1f} s  {r["expression"]:9s} {r["confidence"] * 100:3.0f}%')
                previous = r["expression"]
        return
    from PIL import Image
    media = read_clip(a.path) if Path(a.path).suffix.lower() in VIDEO_SUFFIXES else Image.open(a.path).convert("RGB")
    r = m.classify([media], a.head, top=5)[0]
    print(r["label"], "·", r["description"], f"{r['confidence'] * 100:.0f}%")
    print("  others:", ", ".join(f"{k} {q * 100:.0f}%" for k, q in list(r["probs"].items())[1:]))


if __name__ == "__main__":
    main()
