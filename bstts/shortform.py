"""Short-form synthesis: one canvas for the whole target text, four modes.

* ``offline`` - the whole canvas is unmasked at once (``num_step`` full
  forward passes); not streamable. Reference quality.
* ``stock``   - chunk-wise streaming: chunks of ``words_per_chunk`` words are
  committed left to right on the same canvas, each with its own ``num_step``
  schedule; every step is a full forward over the whole sequence.
* ``refresh`` - bounded-staleness KV caching: at each chunk boundary one full
  forward fills a KV bank; the chunk's ``num_step`` steps then run as
  mini-passes over the active chunk's rows only, attending to the bank.
* ``stack``   - ``refresh`` plus a persistent voice-prompt bank: the prompt's
  KV is captured once (against a fixed capture sentence) and reused, so prompt
  rows are never recomputed; live positions are RoPE-rebased so every
  prompt<->canvas offset equals its stock value.

All modes use guidance 2.0, t_shift 0.1 and deterministic argmax commits.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch

from .capture_texts import capture_text_for
from .chunking import allocate_spans, chunk_text
from .emission import DEFAULT_HOLD, stream_pieces
from .model import Engine, audio_logits, cfg_log_probs, commit_indices, stock_schedule

MODES = ("offline", "stock", "refresh", "stack")


@dataclass
class VoiceBank:
    """Prompt-row KV of one voice (see :func:`capture_voice_bank`)."""

    cache: object
    a0_capture: int


def synthesize(engine: Engine, ref_codes: torch.Tensor, ref_text: str, text: str, *,
               mode: str = "stack", num_frames: Optional[int] = None,
               num_step: int = 16, words_per_chunk: int = 4, seed: int = 1234,
               capture_text: Optional[str] = None, capture_frames: int = 250,
               voice_bank: Optional[VoiceBank] = None) -> Tuple[np.ndarray, dict]:
    """Synthesise ``text`` in the voice of ``ref_codes`` / ``ref_text``.

    ``num_frames`` (codec frames, 25 per second) defaults to OmniVoice's own
    duration estimate. Only for ``stack``: ``voice_bank`` reuses a bank from
    :func:`capture_voice_bank` (same voice); otherwise one is captured here
    from ``capture_text`` (default: a fixed sentence in ``engine.lang``) and an
    all-mask canvas of ``capture_frames`` frames.
    Returns ``(waveform, info)``; ``info`` has the chunking and pass counts.
    """
    t0 = time.perf_counter()
    commits, spans, info = _start(engine, ref_codes, ref_text, text, mode, num_frames,
                                  num_step, words_per_chunk, seed, capture_text,
                                  capture_frames, voice_bank)
    tokens = None
    for _, tokens in commits:
        pass
    audio = engine.decode_audio(tokens.to("cpu")).numpy().astype(np.float32)
    info["wall_s"] = round(time.perf_counter() - t0, 3)
    return audio, info


def stream(engine: Engine, ref_codes: torch.Tensor, ref_text: str, text: str, *,
           mode: str = "stack", num_frames: Optional[int] = None, num_step: int = 16,
           words_per_chunk: int = 4, seed: int = 1234, capture_text: Optional[str] = None,
           capture_frames: int = 250, voice_bank: Optional[VoiceBank] = None,
           hold: int = DEFAULT_HOLD) -> Iterator[np.ndarray]:
    """Like :func:`synthesize` (same tokens), but yields audio pieces while
    generating: each chunk is decoded as soon as it commits, with
    delayed-boundary emission (``hold`` frames, see ``bstts.emission``).
    ``stock``, ``refresh`` and ``stack`` stream; ``offline`` yields once."""
    commits, spans, _ = _start(engine, ref_codes, ref_text, text, mode, num_frames,
                               num_step, words_per_chunk, seed, capture_text,
                               capture_frames, voice_bank)
    yield from stream_pieces(engine, commits, spans, hold)


def _start(engine, ref_codes, ref_text, text, mode, num_frames, num_step,
           words_per_chunk, seed, capture_text, capture_frames, voice_bank):
    """Common setup; returns (commit generator, spans, info)."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} (want one of {MODES})")
    if not text.split():
        raise ValueError("empty text")
    if num_frames is None:
        num_frames = engine.estimate_frames(text, ref_text, int(ref_codes.shape[-1]))
    chunks = chunk_text(text, words_per_chunk, whole=(mode == "offline"))
    spans = allocate_spans(chunks, int(num_frames))
    cond = engine.build_conditioning(ref_codes, ref_text, text, int(num_frames))
    info = dict(mode=mode, num_frames=int(num_frames), num_step=int(num_step),
                chunks=chunks, spans=[list(s) for s in spans], forward_passes=0)
    torch.manual_seed(seed)
    if mode in ("offline", "stock"):
        commits = _canvas(engine, cond, spans, num_step, info)
    elif mode == "refresh":
        commits = _refresh(engine, cond, spans, num_step, info)
    else:
        if voice_bank is None:
            if capture_text is None:
                capture_text = capture_text_for(engine.lang)
            voice_bank = capture_voice_bank(engine, ref_codes, ref_text, capture_text,
                                            int(capture_frames))
        commits = _stack(engine, cond, spans, num_step, voice_bank, info)
    return commits, spans, info


def _commit(engine: Engine, tokens: torch.Tensor, logits: torch.Tensor,
            span: Tuple[int, int], k: int) -> None:
    """Guided argmax + confidence top-k commit inside ``span`` (in place).
    ``logits`` [2, C, span_len, V]: cond and uncond rows for the span."""
    s, e = span
    masked = tokens[:, s:e] == engine.mask_id
    lp = cfg_log_probs(logits[0:1].float(), logits[1:2].float(),
                       engine.guidance, engine.mask_id)[0]
    pred, idx = commit_indices(lp, masked, min(int(k), int(masked.sum().item())))
    span_tok = tokens[:, s:e].contiguous()
    span_tok.view(-1)[idx] = pred.reshape(-1)[idx]
    tokens[:, s:e] = span_tok


def _sync_ids(ids, cond, tokens):
    ids[0, :, cond.target_slice] = tokens
    ids[1, :, :cond.T] = tokens


# ---------------------------------------------------------------------------
# offline / stock: full forward passes, commits restricted to the active span
# ---------------------------------------------------------------------------
def _canvas(engine: Engine, cond, spans, num_step: int, info: dict):
    C, T, mask_id = engine.num_codebook, cond.T, engine.mask_id
    tokens = torch.full((C, T), mask_id, dtype=torch.long, device=engine.device)
    ids = cond.input_ids.clone()
    tsl = cond.target_slice
    for ci, (s, e) in enumerate(spans):
        for k in stock_schedule(C * (e - s), num_step, engine.t_shift):
            masked = torch.zeros_like(tokens, dtype=torch.bool)
            masked[:, s:e] = tokens[:, s:e] == mask_id
            rem = int(masked.sum().item())
            if rem == 0:
                break
            with torch.no_grad():
                out = engine.model(input_ids=ids, audio_mask=cond.audio_mask,
                                   attention_mask=cond.attention_mask)
            info["forward_passes"] += 1
            logits = out.logits.to(torch.float32)
            lp = cfg_log_probs(logits[0:1, :, tsl, :], logits[1:2, :, :T, :],
                               engine.guidance, mask_id)[0]
            pred, idx = commit_indices(lp, masked, min(int(k), rem))
            tokens.view(-1)[idx] = pred.view(-1)[idx]
            _sync_ids(ids, cond, tokens)
        if bool((tokens[:, s:e] == mask_id).any()):
            raise RuntimeError(f"span [{s},{e}) not fully committed")
        yield ci, tokens


# ---------------------------------------------------------------------------
# refresh: one bank capture per chunk + span-only mini-passes
# ---------------------------------------------------------------------------
def _refresh(engine: Engine, cond, spans, num_step: int, info: dict):
    model, C, T, mask_id, dev = (engine.model, engine.num_codebook, cond.T,
                                 engine.mask_id, engine.device)
    am, L = cond.attention_mask, cond.L
    cond_len = L - T
    tokens = torch.full((C, T), mask_id, dtype=torch.long, device=dev)
    ids = cond.input_ids.clone()
    _sync_ids(ids, cond, tokens)
    for ci, (s, e) in enumerate(spans):
        q = e - s
        with torch.no_grad():                       # bank: all rows, stock mask
            emb = model._prepare_embed_inputs(ids, cond.audio_mask)
            bank = model.llm(inputs_embeds=emb, attention_mask=am, use_cache=True,
                             return_dict=True).past_key_values
        info["forward_passes"] += 1
        # active rows attend to the bank (minus its stale copy of the span)
        # and to themselves; positions are their true canvas positions.
        attn = torch.zeros(2, 1, q, L + q, dtype=torch.bool, device=am.device)
        attn[0, 0, :, :L] = am[0, 0, cond_len + s:cond_len + e, :]
        attn[1, 0, :, :L] = am[1, 0, s:e, :]
        attn[0, 0, :, cond_len + s:cond_len + e] = False
        attn[1, 0, :, s:e] = False
        attn[:, 0, :, L:] = True
        pos = torch.stack([torch.arange(cond_len + s, cond_len + e),
                           torch.arange(s, e)]).long().to(dev)
        am_slice = torch.ones(2, q, dtype=cond.audio_mask.dtype, device=dev)
        for k in stock_schedule(C * q, num_step, engine.t_shift):
            if not bool((tokens[:, s:e] == mask_id).any()):
                break
            ids_slice = torch.stack([ids[0, :, cond_len + s:cond_len + e], ids[1, :, s:e]])
            with torch.no_grad():
                emb = model._prepare_embed_inputs(ids_slice, am_slice)
                out = model.llm(inputs_embeds=emb, attention_mask=attn,
                                past_key_values=bank, position_ids=pos,
                                use_cache=True, return_dict=True)
                logits = audio_logits(model, out.last_hidden_state)
            bank.crop(L)                            # drop the appended rows
            info["forward_passes"] += 1
            _commit(engine, tokens, logits, (s, e), k)
            _sync_ids(ids, cond, tokens)
        if bool((tokens[:, s:e] == mask_id).any()):
            raise RuntimeError(f"span [{s},{e}) not fully committed")
        yield ci, tokens


# ---------------------------------------------------------------------------
# stack: persistent voice-prompt bank + refresh over the live rows
# ---------------------------------------------------------------------------
CAPTURE_POS_BASE = 192   # RoPE headroom so the rebase shift stays >= 0


def capture_voice_bank(engine: Engine, ref_codes, ref_text: str,
                       capture_text: str, capture_frames: int,
                       pos_base: int = CAPTURE_POS_BASE):
    """Prompt-row KV of one forward over ``[ref_text + capture_text | prompt |
    all-mask canvas]``, with every position shifted by ``pos_base``. Reusable
    for any number of ``stack`` requests with the same voice and language."""
    from transformers.cache_utils import DynamicCache

    model = engine.model
    cs = engine.build_conditioning(ref_codes, ref_text, capture_text, int(capture_frames))
    pos = (torch.arange(cs.L, device=cs.input_ids.device).unsqueeze(0).repeat(2, 1)
           + int(pos_base)).long()
    with torch.no_grad():
        emb = model._prepare_embed_inputs(cs.input_ids, cs.audio_mask)
        out = model.llm(inputs_embeds=emb, attention_mask=cs.attention_mask,
                        use_cache=True, return_dict=True, position_ids=pos)
    a0, P = cs.audio_start, cs.ref_len
    bank = DynamicCache()
    for i, layer in enumerate(out.past_key_values.layers):
        bank.update(layer.keys[:, :, a0:a0 + P].contiguous(),
                    layer.values[:, :, a0:a0 + P].contiguous(), i)
    return VoiceBank(bank, a0 + int(pos_base))


def _seeded_cache(bank):
    """Fresh cache starting from the voice bank (the bank is never mutated)."""
    from transformers.cache_utils import DynamicCache

    c = DynamicCache()
    for i, layer in enumerate(bank.layers):
        c.update(layer.keys, layer.values, i)
    return c


def _stack(engine: Engine, cond, spans, num_step: int, voice_bank: VoiceBank, info: dict):
    model, C, T, mask_id, dev = (engine.model, engine.num_codebook, cond.T,
                                 engine.mask_id, engine.device)
    L, P, a0 = cond.L, cond.ref_len, cond.audio_start
    delta = voice_bank.a0_capture - a0              # RoPE rebase of live rows
    live_idx = torch.cat([torch.arange(0, a0), torch.arange(a0 + P, L)]).long().to(dev)
    q_r = int(live_idx.numel())

    refresh_attn = torch.zeros(2, 1, q_r, P + q_r, dtype=torch.bool)
    refresh_attn[0, 0] = True                       # cond: voice bank + live rows
    refresh_attn[1, 0, :T, P:P + T] = True          # uncond: no voice bank
    for i in range(T, q_r):
        refresh_attn[1, 0, i, P + i] = True
    refresh_attn = refresh_attn.to(dev)
    refresh_pos = torch.stack([live_idx + delta, torch.arange(q_r, device=dev)]).long()
    am_refresh = torch.stack([cond.audio_mask[0][live_idx], cond.audio_mask[1][:q_r]])

    tokens = torch.full((C, T), mask_id, dtype=torch.long, device=dev)
    ids = cond.input_ids.clone()
    _sync_ids(ids, cond, tokens)
    for ci, (s, e) in enumerate(spans):
        q = e - s
        ids_live = torch.stack([ids[0][:, live_idx], ids[1][:, :q_r]])
        with torch.no_grad():
            combined = _seeded_cache(voice_bank.cache)
            emb = model._prepare_embed_inputs(ids_live, am_refresh)
            model.llm(inputs_embeds=emb, attention_mask=refresh_attn,
                      past_key_values=combined, position_ids=refresh_pos,
                      use_cache=True, return_dict=True)
        info["forward_passes"] += 1
        attn = torch.zeros(2, 1, q, P + q_r + q, dtype=torch.bool)
        attn[0, 0, :, :P + q_r] = True
        attn[0, 0, :, P + a0 + s:P + a0 + e] = False   # stale copy of the span
        attn[1, 0, :, P:P + T] = True
        attn[1, 0, :, P + s:P + e] = False
        attn[:, 0, :, P + q_r:] = True
        attn = attn.to(dev)
        pos = torch.stack([torch.arange(a0 + P + s + delta, a0 + P + e + delta, device=dev),
                           torch.arange(s, e, device=dev)]).long()
        am_mini = torch.ones(2, q, dtype=cond.audio_mask.dtype, device=dev)
        for k in stock_schedule(C * q, num_step, engine.t_shift):
            if not bool((tokens[:, s:e] == mask_id).any()):
                break
            ids_slice = torch.stack([ids[0, :, a0 + P + s:a0 + P + e], ids[1, :, s:e]])
            with torch.no_grad():
                emb = model._prepare_embed_inputs(ids_slice, am_mini)
                out = model.llm(inputs_embeds=emb, attention_mask=attn,
                                past_key_values=combined, position_ids=pos,
                                use_cache=True, return_dict=True)
                logits = audio_logits(model, out.last_hidden_state)
            combined.crop(P + q_r)
            info["forward_passes"] += 1
            _commit(engine, tokens, logits, (s, e), k)
            _sync_ids(ids, cond, tokens)
        if bool((tokens[:, s:e] == mask_id).any()):
            raise RuntimeError(f"span [{s},{e}) not fully committed")
        yield ci, tokens
