"""OmniVoice wrapper: loading, conditioning layout, codec, and the sampler
primitives (CFG log-probs, stock commit schedule, confidence top-k).

All generation modes in this package share these primitives; they reproduce
OmniVoice's own iterative-unmasking sampler (deterministic argmax, layer-
penalised confidence commits, warped schedule) but expose the forward pass so
that chunking and KV caching can be layered on top.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

DEFAULT_CHECKPOINT = "k2-fsa/OmniVoice"
# The revision used for every sample on the project page.
DEFAULT_REVISION = "999c332499c708b116876ff5fe1aa5dd15f422ce"
LAYER_PENALTY = 0.05


@dataclass
class Conditioning:
    """Batched cond (row 0) + uncond (row 1) inputs for one canvas.

    Layout of the cond row: ``[style | text(ref_text + target_text) | prompt
    audio | target canvas]``; the uncond row holds only the target canvas
    (padded to the same length). ``target_slice`` indexes the canvas in the
    cond row; ``audio_start`` is the first prompt-audio column.
    """

    input_ids: torch.Tensor        # [2, C, L] long
    audio_mask: torch.Tensor       # [2, L] bool
    attention_mask: torch.Tensor   # [2, 1, L, L] bool
    L: int
    T: int
    ref_len: int
    audio_start: int
    target_slice: slice


class Engine:
    """A frozen OmniVoice model plus the settings used for all experiments
    (guidance 2.0, t_shift 0.1, ``<|denoise|>`` on, bf16)."""

    def __init__(self, model, *, lang: Optional[str] = "en",
                 guidance: float = 2.0, t_shift: float = 0.1,
                 denoise: bool = True):
        from omnivoice.models.omnivoice import _resolve_language

        self.model = model
        self.lang = _resolve_language(lang)     # "en", "English" -> "en"
        self.guidance = float(guidance)
        self.t_shift = float(t_shift)
        self.denoise = bool(denoise)
        self.num_codebook = int(model.config.num_audio_codebook)
        self.mask_id = int(model.config.audio_mask_id)
        self.device = model.device
        self.sampling_rate = int(model.sampling_rate)
        self.frame_rate = float(model.audio_tokenizer.config.frame_rate)

    # -- text / codec ---------------------------------------------------------
    def text_ids(self, s: str) -> torch.Tensor:
        """Token ids [1, N] from OmniVoice's own tokenizer wrapper."""
        from omnivoice.models.omnivoice import _tokenize_with_nonverbal_tags

        return _tokenize_with_nonverbal_tags(s, self.model.text_tokenizer).to(self.device)

    def encode_audio(self, wav, sr: int) -> torch.Tensor:
        """Waveform ``[n]`` or ``[n, channels]`` -> codec codes [C, T] (cpu
        long). Mixed to mono, resampled to the codec rate and trimmed to a
        whole number of hops."""
        import torchaudio.functional as AF

        w = torch.as_tensor(wav).float()
        if w.dim() == 2:                        # [n, channels] -> mono
            w = w.mean(dim=-1)
        w = w.unsqueeze(0)
        if int(sr) != self.sampling_rate:
            w = AF.resample(w, int(sr), self.sampling_rate)
        hop = int(self.model.audio_tokenizer.config.hop_length)
        clip = int(w.shape[-1] % hop)
        if clip:
            w = w[:, :-clip]
        tok = self.model.audio_tokenizer
        with torch.no_grad():
            codes = tok.encode(w.to(tok.device).unsqueeze(0)).audio_codes.squeeze(0)
        return codes.to("cpu").long()

    def encode_file(self, path: str) -> torch.Tensor:
        import soundfile as sf

        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        return self.encode_audio(wav, sr)

    def decode_audio(self, codes: torch.Tensor) -> torch.Tensor:
        """Codes [C, T] -> waveform (1-D float, cpu)."""
        tok = self.model.audio_tokenizer
        with torch.no_grad():
            wav = tok.decode(codes.long().to(tok.device).unsqueeze(0)).audio_values[0]
        return wav.squeeze().float().to("cpu")

    def estimate_frames(self, text: str, ref_text: str, ref_frames: int) -> int:
        """OmniVoice's duration estimate for ``text`` in the prompt's pace."""
        return int(self.model._estimate_target_tokens(text, ref_text, int(ref_frames)))

    def seconds_to_frames(self, seconds: float) -> int:
        return max(1, int(round(float(seconds) * self.frame_rate)))

    # -- conditioning ---------------------------------------------------------
    def _style(self, has_ref: bool) -> str:
        s = "<|denoise|>" if (self.denoise and has_ref) else ""
        s += f"<|lang_start|>{self.lang if self.lang else 'None'}<|lang_end|>"
        s += "<|instruct_start|>None<|instruct_end|>"
        return s

    def build_conditioning(self, ref_codes: torch.Tensor, ref_text: str,
                           target_text: str, num_frames: int) -> Conditioning:
        """The stock OmniVoice input layout for one prompt + target canvas."""
        C, T = self.num_codebook, int(num_frames)
        style = self.text_ids(self._style(True)).repeat(C, 1)
        full_text = join_text(ref_text, target_text)
        text = self.text_ids(f"<|text_start|>{full_text}<|text_end|>").repeat(C, 1)
        ref = ref_codes.to(self.device).long()
        if ref.dim() == 3:
            ref = ref.squeeze(0)
        ref = ref.to(dtype=style.dtype)
        ref_len = int(ref.shape[1])
        target = torch.full((C, T), self.mask_id, dtype=style.dtype, device=style.device)
        cond = torch.cat([style, text, ref, target], dim=1)
        L = int(cond.shape[1])
        dev = cond.device

        input_ids = torch.full((2, C, L), self.mask_id, dtype=cond.dtype, device=dev)
        audio_mask = torch.zeros((2, L), dtype=torch.bool, device=dev)
        attention_mask = torch.zeros((2, 1, L, L), dtype=torch.bool, device=dev)
        input_ids[0] = cond
        audio_start = L - T - ref_len
        audio_mask[0, audio_start:] = True
        attention_mask[0, 0] = True                       # cond: bidirectional
        input_ids[1, :, :T] = cond[:, L - T:]             # uncond: canvas only
        audio_mask[1, :T] = True
        attention_mask[1, 0, :T, :T] = True
        if L > T:                                         # padding diagonal
            diag = torch.arange(T, L, device=dev)
            attention_mask[1, 0, diag, diag] = True
        return Conditioning(input_ids.long(), audio_mask, attention_mask, L, T,
                            ref_len, audio_start, slice(L - T, L))


def join_text(ref_text: str, text: str) -> str:
    """Prompt transcript + target text, whitespace-normalised (OmniVoice's
    ``_combine_text``)."""
    full = (ref_text.strip() + " " + text.strip()) if ref_text else text.strip()
    full = re.sub(r"[\r\n]+", "", full)
    return re.sub(r"[ \t]+", " ", full)


def load_engine(checkpoint: str = DEFAULT_CHECKPOINT,
                revision: Optional[str] = None, *,
                device: str = "cuda", lang: Optional[str] = "en") -> Engine:
    """Load OmniVoice (eval, bf16, no grad). ``checkpoint`` is a Hugging Face
    repo id (downloaded at ``revision``; for the default checkpoint the
    revision used for the samples) or a local directory."""
    from omnivoice import OmniVoice

    path = checkpoint
    if not _is_local_dir(checkpoint):
        from huggingface_hub import snapshot_download

        if revision is None and checkpoint == DEFAULT_CHECKPOINT:
            revision = DEFAULT_REVISION
        path = snapshot_download(checkpoint, revision=revision)
    model = OmniVoice.from_pretrained(path, dtype=torch.bfloat16)
    model = model.to(device).eval()
    model.requires_grad_(False)
    return Engine(model, lang=lang)


def _is_local_dir(p: str) -> bool:
    import os

    return os.path.isdir(p)


# ---------------------------------------------------------------------------
# Sampler primitives
# ---------------------------------------------------------------------------
def cfg_log_probs(c_logits: torch.Tensor, u_logits: torch.Tensor,
                  guidance: float, mask_id: int) -> torch.Tensor:
    """Classifier-free-guided log-probs with the mask token suppressed."""
    if guidance != 0:
        c_lp = F.log_softmax(c_logits, dim=-1)
        u_lp = F.log_softmax(u_logits, dim=-1)
        lp = torch.log_softmax(c_lp + guidance * (c_lp - u_lp), dim=-1)
    else:
        lp = F.log_softmax(c_logits, dim=-1)
    lp = lp.clone()
    lp[..., mask_id] = -float("inf")
    return lp


def stock_schedule(total: int, num_steps: int, t_shift: float = 0.1) -> List[int]:
    """Cells committed per step (sums to ``total``): OmniVoice's warped
    schedule ``w(u) = s*u / (1 + (s-1)*u)`` with ceil rounding, last step
    drains the remainder."""
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")
    cum = [t_shift * (i / num_steps) / (1.0 + (t_shift - 1.0) * (i / num_steps))
           for i in range(num_steps + 1)]
    rem, out = int(total), []
    for s in range(num_steps):
        k = rem if s == num_steps - 1 else min(int(math.ceil(total * (cum[s + 1] - cum[s]))), rem)
        k = max(int(k), 0)
        out.append(k)
        rem -= k
    return out


def commit_indices(lp: torch.Tensor, masked: torch.Tensor, k: int):
    """Argmax predictions and the flat indices of the ``k`` most confident
    still-masked cells (confidence minus 0.05 per codebook layer).

    ``lp`` [C, T, V] guided log-probs; ``masked`` [C, T] bool."""
    pred = lp.argmax(dim=-1)
    conf = lp.max(dim=-1).values.exp()
    C = conf.shape[0]
    layer = torch.arange(C, device=conf.device, dtype=torch.float32).view(C, 1)
    scores = (conf.float() - layer * LAYER_PENALTY).masked_fill(~masked, -float("inf"))
    flat = scores.reshape(-1)
    k = min(int(k), int(torch.isfinite(flat).sum().item()))
    if k <= 0:
        return pred, torch.empty(0, dtype=torch.long, device=flat.device)
    return pred, flat.topk(k).indices


def audio_logits(model, hidden: torch.Tensor) -> torch.Tensor:
    """OmniVoice's audio-head reshape: [B, S, H] -> [B, C, S, V]."""
    b, sl, _ = hidden.shape
    flat = model.audio_heads(hidden)
    return flat.view(b, sl, model.config.num_audio_codebook,
                     model.config.audio_vocab_size).permute(0, 2, 1, 3)
