#!/usr/bin/env python3
"""Gemma-video-classifier-1 on MLX (Apple silicon): video or image in, decisions out. It does not generate text.

Built on the embedding_gemma2 implementation in mlx-vlm (Gemma 4 vision + text trunk), with these changes:
  - patch positions are looked up in the table instead of multiplying by a 10,240-wide one-hot
  - fast vision layers: fused q/k/v and gate/up, mx.fast.rms_norm, 2D RoPE computed once, mx.compile
  - trailing patch padding is dropped from every frame

Command line:
  python decision_gemma_mlx.py classify clip.mp4
  python decision_gemma_mlx.py expressions face.mp4 --every 0.5
  python decision_gemma_mlx.py decide clip.mp4 '{"action": {"type": "choice"},
      "sport": {"type": "choice", "criteria": ["swimming", "running", "cycling"]},
      "horse": {"type": "bool", "instructions": "a person riding a horse"}}'

Library:
  from decision_gemma_mlx import DecisionGemmaMLX
  m = DecisionGemmaMLX()
  m.decide("clip.mp4", {"action": {"type": "choice"}})"""
import argparse, json, time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HERE = Path(__file__).resolve().parent
N_PAD, N_EOS, N_BOS, N_BOI, N_EOI = range(5)     # the 5 text tokens kept in the trimmed vocabulary
SLOT_ID = 99                                     # id outside the vocabulary: marks the image slots
FULL_BOS, FULL_EOS = 2, 1                        # ids in the full vocabulary (text/)
PROMPT = "task: classification | query: "
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi"}


def _position_lookup(self, patch_positions, padding_positions):
    """Same result as VisionPatchEmbedder._position_embeddings in mlx-vlm, with take instead of one-hot @ table."""
    pos = mx.maximum(patch_positions, 0)
    t = self.position_embedding_table
    pe = mx.take(t[0], pos[..., 0], axis=0) + mx.take(t[1], pos[..., 1], axis=0)
    return mx.where(mx.expand_dims(padding_positions, -1), 0.0, pe)


def _rope_2d(pos, head_dim, base, dtype):
    """cos/sin of Gemma 4's 2D RoPE (channels 0-31: x, 32-63: y), computed once for all layers: [B, L, 1, D]."""
    quarter = head_dim // 4                                       # 16 frequencies per axis
    inv = 1.0 / mx.power(base, (2.0 / (head_dim // 2)) * mx.arange(quarter).astype(mx.float32))
    ang = [pos[..., d:d + 1].astype(mx.float32) * inv for d in (0, 1)]          # [B, L, 16] per axis
    cos = mx.concatenate([mx.cos(ang[0])] * 2 + [mx.cos(ang[1])] * 2, -1)
    sin = mx.concatenate([mx.sin(ang[0])] * 2 + [mx.sin(ang[1])] * 2, -1)
    return cos[:, :, None].astype(dtype), sin[:, :, None].astype(dtype)


def _rotate(x):
    """rotate_half inside each half (x | y) of the head: [..., 2, 2, 16] -> [-b, a]."""
    s = x.shape
    x = x.reshape(*s[:-1], 2, 2, s[-1] // 4)
    return mx.concatenate([-x[..., 1:, :], x[..., :1, :]], axis=-2).reshape(s)


class _FastLayer:
    """Same maths as VisionTransformerBlock in mlx-vlm, with fused q/k/v and gate/up and fast norms."""

    def __init__(self, layer, eps):
        a, m = layer.self_attn, layer.mlp
        self.qkv = mx.concatenate([a.q_proj.linear.weight, a.k_proj.linear.weight, a.v_proj.linear.weight], 0)
        self.o = a.o_proj.linear.weight
        self.gu = mx.concatenate([m.gate_proj.linear.weight, m.up_proj.linear.weight], 0)
        self.d = m.down_proj.linear.weight
        self.qn, self.kn = a.q_norm.weight, a.k_norm.weight
        self.n = [layer.input_layernorm.weight, layer.post_attention_layernorm.weight,
                  layer.pre_feedforward_layernorm.weight, layer.post_feedforward_layernorm.weight]
        self.h, self.hd, self.eps = a.num_heads, a.head_dim, eps

    def __call__(self, x, cos, sin, mask):
        B, L, D = x.shape
        r = mx.fast.rms_norm
        q, k, v = mx.split(r(x, self.n[0], self.eps) @ self.qkv.T, 3, axis=-1)
        q = r(q.reshape(B, L, self.h, self.hd), self.qn, self.eps)
        k = r(k.reshape(B, L, self.h, self.hd), self.kn, self.eps)
        v = r(v.reshape(B, L, self.h, self.hd), None, self.eps)
        q = q * cos + _rotate(q) * sin
        k = k * cos + _rotate(k) * sin
        o = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3),
                                                 v.transpose(0, 2, 1, 3), scale=1.0, mask=mask)
        x = x + r(o.transpose(0, 2, 1, 3).reshape(B, L, D) @ self.o.T, self.n[1], self.eps)
        g, u = mx.split(r(x, self.n[2], self.eps) @ self.gu.T, 2, axis=-1)
        return x + r((nn.gelu_approx(g) * u) @ self.d.T, self.n[3], self.eps)


def _speed_up_vision(vision_tower, cfg):
    """Replace mlx-vlm's vision encoder with the fast layers, compiled."""
    layers = [_FastLayer(layer, cfg.rms_norm_eps) for layer in vision_tower.encoder.layers]
    base, hd = cfg.rope_parameters["rope_theta"], cfg.head_dim

    def encode(h, pos, mask):
        cos, sin = _rope_2d(pos, hd, base, h.dtype)
        for layer in layers:
            h = layer(h, cos, sin, mask)
        return h

    fast = mx.compile(encode)

    class _Encoder:
        def __call__(self, h, pos, mask):
            return fast(h, pos, mask.astype(h.dtype))
    vision_tower.encoder = _Encoder()


class DecisionGemmaMLX:
    # what this model answers, in the terms of mlx-vlm's typed decision API (mlx_vlm.decision.predict)
    decision_types = ("choice", "bool", "noul")
    decision_media = ("images", "videos")

    def __init__(self, folder=HERE, dtype=mx.float16):
        from mlx_vlm.models.embedding_gemma2 import Model, ModelConfig
        from mlx_vlm.models.gemma4.vision import VisionPatchEmbedder
        VisionPatchEmbedder._position_embeddings = _position_lookup
        folder = Path(folder)
        hf = json.loads((folder / "config.json").read_text())
        hf["video_token_id"] = hf["image_token_id"] = SLOT_ID
        self.config = ModelConfig.from_dict(hf)
        self.model = Model(self.config)
        weights = self.model.sanitize(mx.load(str(folder / "model.safetensors")))
        self.model.load_weights(list(weights.items()), strict=True)
        self.model.set_dtype(dtype)
        mx.eval(self.model.parameters())
        self.model.eval()
        _speed_up_vision(self.model.vision_tower, self.config.vision_config)
        self.cfg = json.loads((folder / "decision_config.json").read_text())
        self.readout = {k.split(".")[0]: v.astype(mx.float32)
                        for k, v in mx.load(str(folder / "heads/readout.safetensors")).items()}
        w = mx.load(str(folder / "heads/actions.safetensors"))
        self.linear = {"actions": (w["weight"], w["bias"])}
        self.cfg["heads"]["actions"] = json.loads((folder / "heads/actions.json").read_text())
        self.calibration = json.loads((folder / "heads/calibration.json").read_text())
        self.k2 = self.config.vision_config.pooling_kernel_size ** 2
        self.folder = folder
        self._load_processors(folder)
        self.set_tokens(self.cfg["vision_tokens"])

    # ── preprocessing: mlx-vlm processors (no torch) with the settings stored in the model folder ──
    def _load_processors(self, folder):
        from mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 import EmbeddingGemma2ImageProcessor
        from mlx_vlm.models.embedding_gemma2.video_processing_embedding_gemma2 import EmbeddingGemma2VideoProcessor
        kv = json.loads((folder / "video/video_preprocessor_config.json").read_text())
        ki = json.loads((folder / "image/preprocessor_config.json").read_text())
        for k in (kv, ki):
            for x in ("video_processor_type", "image_processor_type", "processor_class"):
                k.pop(x, None)
        self.video_proc = EmbeddingGemma2VideoProcessor(**kv)
        self.image_proc = EmbeddingGemma2ImageProcessor(**ki)

    def set_tokens(self, n):
        """Vision tokens per frame. 70/140/280... are official; below 70 is experimental (faster, less accurate)."""
        import mlx_vlm.models.gemma4.processing_gemma4 as g4
        import mlx_vlm.models.embedding_gemma2.image_processing_embedding_gemma2 as ei
        for mod in (g4, ei):
            if n not in mod._SUPPORTED_SOFT_TOKENS:
                mod._SUPPORTED_SOFT_TOKENS = tuple(sorted({*mod._SUPPORTED_SOFT_TOKENS, n}))
        self.video_proc.max_soft_tokens = n
        self.image_proc.max_soft_tokens = n

    def prepare(self, inputs):
        """-> pixel_values (frames, patches, 768), positions (frames, patches, 2), frames per input."""
        if isinstance(inputs[0], (list, tuple)):
            f = self.video_proc(videos=list(inputs), return_tensors="np")
            pv, pos = f["pixel_values_videos"], f["video_position_ids"]
            frames = f.get("num_frames_per_video")
            frames = [len(c) for c in inputs] if frames is None else list(np.asarray(frames).tolist())
        else:
            f = self.image_proc(images=list(inputs), return_tensors="np")
            pv, pos = f["pixel_values"], f["image_position_ids"]
            frames = [1] * len(inputs)
        return np.asarray(pv), np.asarray(pos), frames

    # ── model ──
    def embed_pixels(self, pv, pos, frames):
        pos = np.asarray(pos)
        valid = (pos != -1).all(-1).sum(-1)
        per_frame = (valid // self.k2).tolist()
        L = int(-(-valid.max() // self.k2) * self.k2)            # drop trailing padding (same result, ~5 % less work)
        pv, pos = np.asarray(pv)[:, :L], pos[:, :L]
        cuts = np.cumsum([0] + list(frames))
        seqs = []
        for i in range(len(frames)):                             # <bos> (<boi> slot*n <eoi>) * frames <eos>
            s = [N_BOS]
            for n in per_frame[cuts[i]:cuts[i + 1]]:
                s += [N_BOI] + [SLOT_ID] * n + [N_EOI]
            seqs.append(s + [N_EOS])
        L = max(map(len, seqs))
        ids = np.full((len(seqs), L), N_PAD, np.int32)
        mask = np.zeros((len(seqs), L), np.int32)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = s
            mask[i, :len(s)] = 1
        dt = self.model.language_model.embed_tokens.weight.dtype
        out = self.model(mx.array(ids), attention_mask=mx.array(mask),
                         pixel_values_videos=mx.array(pv).astype(dt), video_position_ids=mx.array(pos))
        return out.text_embeds.astype(mx.float32)

    def embed(self, inputs):
        """inputs: a list of clips (each a list of PIL frames) or a list of PIL images, not mixed -> (B, 768)."""
        return self.embed_pixels(*self.prepare(inputs))

    def _text_tables(self):
        """Vocabulary table (256 MB) and tokenizer: loaded only when a question brings new text."""
        if not hasattr(self, "_tok"):
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(str(self.folder / "text/tokenizer.json"))
            self._E = mx.load(str(self.folder / "text/embed_tokens.safetensors"))["weight"]
            self._text_cache = {}
        return self._tok, self._E

    def embed_text(self, phrases):
        """Normalised 768-d vector of each phrase, with EmbeddingGemma 2's classification prompt. Cached."""
        tok, E = self._text_tables()
        lm, dt = self.model.language_model, self.model.language_model.embed_tokens.weight.dtype
        out = []
        for f in phrases:
            if f not in self._text_cache:
                ids = [FULL_BOS] + tok.encode(PROMPT + f, add_special_tokens=False).ids + [FULL_EOS]
                x = E[mx.array([ids])].astype(dt) * mx.array(self.config.text_config.hidden_size ** 0.5, dtype=dt)
                v = lm(x, mx.ones((1, len(ids)), dtype=mx.int32)).astype(mx.float32).mean(1)[0]
                self._text_cache[f] = v / mx.linalg.norm(v)
            out.append(self._text_cache[f])
        return mx.stack(out)

    # ── decisions ──
    def classify(self, inputs, head="actions", top=None):
        """head: "actions" (735), "expressions" (7) or "activities" (12). top=None returns every probability."""
        return [self.classify_vector(v, head, top) for v in self.embed(inputs)]

    def classify_vector(self, v, head="actions", top=5):
        """Same as classify, from a vector that embed() already returned."""
        c = self.cfg["heads"][head]
        if head in self.linear:
            W, b = self.linear[head]
            logits = (v @ W.T + b) / self.calibration[f"choice_{head}"]["tau"]
        else:
            logits = (v @ self.readout[head].T) * c["temperature"]
        p = np.array(mx.softmax(logits))
        k, labels = int(p.argmax()), c["labels"]
        return {"label": labels[k]["key"], "description": labels[k]["description"], "confidence": round(float(p[k]), 4),
                "probs": {labels[i]["key"]: round(float(p[i]), 4) for i in (np.argsort(-p)[:top] if top else range(len(p)))}}

    def decide(self, media, questions, top=5):
        """media: path to a video or image, a PIL image, or a list of PIL frames (one clip).
        questions: {name: question}, where a question is one of
          {"type": "choice"}                                    one of the 735 actions (trained head)
          {"type": "choice", "criteria": ["cooking", ...]}      one of your own options (or {key: description})
          {"type": "bool", "instructions": "a person riding a horse"}     probability that the sentence is true
          {"type": "expression"}                                facial expression (7), for close-ups
        In "choice", "instructions" is informative only: the clip is compared with each option.
        All questions share one pass of the vision encoder. -> {"answers": {name: answer}, "ms": ...}"""
        t0 = time.time()
        v = self.embed([_as_clip(media)])[0]
        answers = {name: self._answer(v, q, top) for name, q in questions.items()}
        return {"answers": answers, "ms": round((time.time() - t0) * 1000)}

    def _answer(self, v, q, top=5):
        kind = q.get("type", "choice")
        if kind == "choice" and not q.get("criteria"):
            r = self.classify_vector(v, "actions", top)
            return {"type": "choice", "choice": r["label"], "description": r["description"],
                    "probability": r["confidence"], "top": r["probs"]}
        if kind == "choice":
            options = q["criteria"]
            options = {k: None for k in options} if isinstance(options, (list, tuple)) else dict(options)
            O = mx.stack([self._option(k, d) for k, d in options.items()])
            p, keys = np.array(mx.softmax((O @ v) * self.calibration["choice_custom"]["temperature"])), list(options)
            return {"type": "choice", "choice": keys[int(p.argmax())], "probability": round(float(p.max()), 4),
                    "probs": {k: round(float(x), 4) for k, x in zip(keys, p)}}
        if kind == "expression":
            r = self.classify_vector(v, "expressions", None)
            return {"type": "expression", "expression": r["label"], "probability": r["confidence"],
                    "probs": dict(sorted(r["probs"].items(), key=lambda kv: -kv[1]))}
        if kind in ("noul", "bool"):
            return {"type": "noul", "noul": round(self._probability_of_yes(v, q["instructions"]), 4)}
        raise ValueError(f"type {kind!r} is not supported: use choice, bool or expression")

    def _option(self, key, value):
        """One choice option: "key", {key: description} or {key: [phrases]} -> normalised mean vector."""
        v = self.embed_text(list(value) if isinstance(value, (list, tuple)) else [value or key]).mean(0)
        return v / mx.linalg.norm(v)

    def _probability_of_yes(self, v, sentence):
        """sigmoid(a*cos + b*margin + c); margin = cos minus the best cos among the 735 action descriptions,
        leaving out the ones that say the same as the sentence (text cosine above a threshold)."""
        c = self.calibration["yes_no"]
        t = self.embed_text([sentence])[0]
        cos = float(v @ t)
        if not hasattr(self, "_bank"):
            self._bank = mx.array(np.load(self.folder / "heads/actions_text.npy"))
        far = np.array(self._bank @ t) <= c["same_meaning"]
        sims = np.array(self._bank @ v)[far]
        margin = cos - float(sims.max()) if sims.size else 0.0
        return float(1 / (1 + np.exp(-(c["cos"] * cos + c["margin"] * margin + c["intercept"]))))

    def predict(self, processor, state, questions, images=None, videos=None):
        """Entry point of mlx-vlm's decision API. Several images are read as the frames of one clip."""
        from PIL import Image
        if videos:
            media = videos[0] if isinstance(videos, (list, tuple)) else videos
        elif images:
            images = images if isinstance(images, (list, tuple)) else [images]
            images = [im if isinstance(im, Image.Image) else _load_image(im) for im in images]
            media = images if len(images) > 1 else images[0]
        else:
            raise ValueError("this model needs images or videos")
        v = self.embed([_as_clip(media)])[0]
        return {"model": "Gemma-video-classifier-1", "answers": {n: self._answer(v, q) for n, q in questions.items()},
                "usage": {"input_tokens": 0, "output_tokens": 0}}

    def expressions(self, path, every=0.5, batch=8):
        """Facial expression along a close-up video, one frame every `every` seconds
        (happy, sad, angry, surprise, fear, disgust, neutral). -> [{"t", "expression", "confidence", "probs"}]"""
        frames, out = read_frames(path, every), []
        for k in range(0, len(frames), batch):
            times, images = zip(*frames[k:k + batch])
            for t, r in zip(times, self.classify(list(images), "expressions")):
                out.append({"t": round(float(t), 2), "expression": r["label"], "confidence": r["confidence"], "probs": r["probs"]})
        return out


def _load_image(source):
    from mlx_vlm.utils import load_image
    return load_image(source).convert("RGB")


def _as_clip(media, n=4):
    """video path -> n frames; image path or PIL -> image; list of PIL -> the clip as it is."""
    from PIL import Image
    if isinstance(media, (list, tuple)):
        return list(media)
    if isinstance(media, Image.Image):
        return media
    if Path(media).suffix.lower() in VIDEO_SUFFIXES:
        return read_clip(media, n)
    return Image.open(media).convert("RGB")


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


def read_frames(path, every=0.5):
    """One frame every `every` seconds of a video -> [(second, PIL image)]."""
    return _grab(path, lambda total, fps: np.arange(0, total, max(1, round(fps * every))).astype(int))


def read_clip(path, n=4):
    """n frames spread between 5 % and 95 % of the video, as in training -> [PIL image]."""
    spread = lambda total, fps: np.linspace(total * 0.05, max(total * 0.95 - 1, 0), n).round().astype(int)
    return [im for _, im in _grab(path, spread)]


def main():
    ap = argparse.ArgumentParser(description="Gemma-video-classifier-1 (MLX)")
    ap.add_argument("command", choices=["classify", "decide", "expressions"])
    ap.add_argument("path", help="video or image")
    ap.add_argument("questions", nargs="?", help='decide: JSON {"name": {"type": ..., ...}}')
    ap.add_argument("--model", default=str(HERE))
    ap.add_argument("--head", default="actions", choices=["actions", "expressions", "activities"])
    ap.add_argument("--tokens", type=int, help="vision tokens per frame (default 70)")
    ap.add_argument("--every", type=float, default=0.5, help="expressions: seconds between frames")
    a = ap.parse_args()
    if a.command == "decide" and not a.questions:
        ap.error("decide needs the questions as JSON")
    m = DecisionGemmaMLX(a.model)
    if a.tokens:
        m.set_tokens(a.tokens)
    if a.command == "expressions":
        previous = None
        for r in m.expressions(a.path, a.every):
            if r["expression"] != previous:
                print(f'{r["t"]:6.1f} s  {r["expression"]:9s} {r["confidence"] * 100:3.0f}%')
                previous = r["expression"]
    elif a.command == "decide":
        print(json.dumps(m.decide(a.path, json.loads(a.questions)), ensure_ascii=False, indent=1))
    else:
        r = m.classify([_as_clip(a.path)], a.head, top=5)[0]
        print(r["label"], "·", r["description"], f"{r['confidence'] * 100:.0f}%")
        print("  others:", ", ".join(f"{k} {q * 100:.0f}%" for k, q in list(r["probs"].items())[1:]))


if __name__ == "__main__":
    main()
