"""Long-form synthesis: rolling windows with a cached voice + committed-tail
bank (R-stack, default K = 1).

The text is chunked into word groups; window ``i`` generates chunk ``i``.
Each window's canvas is ``[active chunk | scaffold]`` (the next 2 chunks as
masked lookahead, extended to the end of the sentence when it ends in ? or !),
conditioned on the voice prompt plus a short tail of already committed audio:
the words of the last ``tail_k`` chunks, located via attention alignment.

Nothing before the active chunk is recomputed: the voice prompt's KV is
captured in window 0 and every committed chunk's KV is captured once right
after it commits. Each window assembles its bank from these blocks
(re-rotating cached keys to their new RoPE positions), runs one refresh pass
over the live rows (text + canvas) and then ``num_step`` mini-passes over the
active chunk only. Memory and compute per window are therefore bounded, which
makes hour-long syntheses possible.
"""
from __future__ import annotations

import bisect
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .chunking import allocate_spans, chunk_text, is_cjk_text
from .emission import DEFAULT_HOLD, stream_pieces
from .model import Engine, audio_logits, cfg_log_probs, commit_indices, join_text, stock_schedule


def synthesize_long(engine: Engine, voice_codes: torch.Tensor, voice_text: str,
                    text: str, *, num_frames: Optional[int] = None, tail_k: int = 1,
                    num_step: int = 16, words_per_chunk: int = 4,
                    scaffold_chunks: int = 2, n_top_heads: int = 8,
                    seed: int = 1234, progress: bool = False
                    ) -> Tuple[np.ndarray, dict]:
    """Synthesise a long ``text`` in the voice of ``voice_codes`` / ``voice_text``.

    ``num_frames`` (25 per second) defaults to OmniVoice's duration estimate.
    Returns ``(waveform, info)``.
    """
    t0 = time.perf_counter()
    info: dict = {}
    committed = None
    for _, committed in _windows(engine, voice_codes, voice_text, text, num_frames,
                                 tail_k, num_step, words_per_chunk, scaffold_chunks,
                                 n_top_heads, seed, progress, info):
        pass
    audio = _safe_decode(engine, committed.to("cpu"), info.pop("_spans"))
    info["wall_s"] = round(time.perf_counter() - t0, 3)
    return audio, info


def stream_long(engine: Engine, voice_codes: torch.Tensor, voice_text: str, text: str, *,
                num_frames: Optional[int] = None, tail_k: int = 1, num_step: int = 16,
                words_per_chunk: int = 4, scaffold_chunks: int = 2, n_top_heads: int = 8,
                seed: int = 1234, hold: int = DEFAULT_HOLD) -> Iterator[np.ndarray]:
    """Like :func:`synthesize_long` (same tokens), but yields audio pieces as
    each window commits (delayed-boundary emission, see ``bstts.emission``)."""
    info: dict = {}
    commits = _windows(engine, voice_codes, voice_text, text, num_frames, tail_k, num_step,
                       words_per_chunk, scaffold_chunks, n_top_heads, seed, False, info)
    first = next(commits)                      # sets info["_spans"]
    yield from stream_pieces(engine, _chain(first, commits), info["_spans"], hold)


def _chain(first, rest):
    yield first
    yield from rest


def _windows(engine, voice_codes, voice_text, text, num_frames, tail_k, num_step,
             words_per_chunk, scaffold_chunks, n_top_heads, seed, progress, info):
    """Generator over windows; yields ``(chunk_index, committed_codes)``."""
    if not text.split():
        raise ValueError("empty text")
    if is_cjk_text(text):
        raise ValueError("long-form mode supports space-delimited languages only")
    if tail_k < 1:
        raise ValueError("tail_k must be >= 1")
    voice = voice_codes.to("cpu").long()
    if voice.dim() == 3:
        voice = voice.squeeze(0)
    P_v = int(voice.shape[1])
    if num_frames is None:
        num_frames = engine.estimate_frames(text, voice_text, P_v)

    chunks = chunk_text(text, words_per_chunk)
    words = text.split()
    if " ".join(chunks).split() != words:
        raise RuntimeError("chunking altered the word sequence")
    T = int(num_frames)
    spans = allocate_spans(chunks, T)
    n_chunks = len(chunks)
    cw = [0]                                  # first word index of each chunk
    for c in chunks:
        cw.append(cw[-1] + len(c.split()))
    w_sent = _sentence_ids(words)
    sent_last_word: Dict[int, int] = {sid: i for i, sid in enumerate(w_sent)}
    cap_frames = int(round((tail_k + 2) * (T / float(n_chunks))))

    C, mask_id, dev, model = engine.num_codebook, engine.mask_id, engine.device, engine.model
    inv_freq = _inv_freq(model)
    supp: List[Optional[Tuple[int, int]]] = [None] * len(words)

    def w_chunk(w: int) -> int:
        return min(bisect.bisect_right(cw, w) - 1, n_chunks - 1)

    def supp_start(w: int) -> int:
        return supp[w][0] if supp[w] is not None else spans[w_chunk(w)][0]

    def supp_end(w: int) -> int:
        return supp[w][1] if supp[w] is not None else spans[w_chunk(w)][1]

    voice_block: Optional[KVBlock] = None
    tail_blocks: List[KVBlock] = []

    def walk(f_lo: int, f_hi: int):
        """Tile committed frames [f_lo, f_hi) with stored blocks."""
        need = f_lo
        for b in sorted((b for b in tail_blocks if b.f0 is not None),
                        key=lambda b: (b.f0, -b.n)):
            if need >= f_hi:
                return
            if b.f0 + b.n <= need or b.f0 > need:
                continue
            i0, i1 = need - b.f0, min(b.n, f_hi - b.f0)
            yield b, i0, i1
            need = b.f0 + i1
        if need < f_hi:
            raise RuntimeError(f"tail frames [{f_lo},{f_hi}) not covered")

    def covered(f_lo: int, f_hi: int) -> bool:
        try:
            list(walk(f_lo, f_hi))
            return True
        except RuntimeError:
            return False

    committed = torch.empty(C, 0, dtype=torch.long, device=dev)
    info.update(num_frames=T, n_chunks=n_chunks, tail_k=int(tail_k), num_step=int(num_step),
                forward_passes=0, _spans=spans)

    for wi in range(n_chunks):
        c0, c1 = wi, wi + 1
        s_a, e_a = int(spans[c0][0]), int(spans[c0][1])
        emit = e_a - s_a
        frontier = int(committed.shape[1])

        # -- canvas: active chunk + scaffold ---------------------------------
        sc_hi = min(n_chunks, c1 + int(scaffold_chunks))
        slw = sent_last_word[w_sent[cw[c1] - 1]]
        if _ends_question_or_exclamation(words[slw]):
            sc_hi = min(n_chunks, max(sc_hi, w_chunk(slw) + 1))
        scaffold_text = " ".join(chunks[j] for j in range(c1, sc_hi))
        T_win = emit + ((spans[sc_hi - 1][1] - e_a) if sc_hi > c1 else 0)

        # -- committed tail: words of the last tail_k chunks -----------------
        if wi == 0:
            tail_start, tail_words = 0, []
        elif c0 <= tail_k:
            tail_start, tail_words = 0, words[:cw[c0]]
        else:
            thresh = spans[c0 - tail_k - 1][0]
            first_kept = cw[c0] - 1
            for w in range(cw[c0]):
                if supp_end(w) > thresh:
                    first_kept = w
                    break
            tail_start = min(supp_start(first_kept), frontier - 1)
            while frontier - tail_start > cap_frames and first_kept < cw[c0] - 1:
                first_kept += 1
                tail_start = min(supp_start(first_kept), frontier - 1)
            tail_words = words[first_kept:cw[c0]]

        prompt_codes = (torch.cat([voice, committed[:, tail_start:].to("cpu")], dim=1)
                        if frontier > tail_start else voice)
        prompt_text = (voice_text.strip() + " " + " ".join(tail_words)).strip()
        target_text = (chunks[c0] + " " + scaffold_text).strip()
        cond = engine.build_conditioning(prompt_codes, prompt_text, target_text, T_win)
        L, P, a0 = cond.L, cond.ref_len, cond.audio_start

        # -- bank: voice block + committed-tail blocks (none in window 0) ----
        if wi == 0:
            from transformers.cache_utils import DynamicCache

            P_bank, combined = 0, DynamicCache()
        else:
            bank_f_hi = max(frontier, tail_start)
            parts: List[Tuple[KVBlock, int]] = [(voice_block, a0)]
            if bank_f_hi > tail_start and covered(tail_start, bank_f_hi):
                for b, i0, i1 in walk(tail_start, bank_f_hi):
                    blk = b.slice(i0, i1)
                    parts.append((blk, a0 + P_v + (blk.f0 - tail_start)))
                P_bank = P_v + (bank_f_hi - tail_start)
            else:
                P_bank = P_v                     # tail rows computed live
            combined = _assemble_bank(parts, inv_freq)
        q_r = L - P_bank
        canvas_off = a0 + (P - P_bank)
        live_idx = torch.cat([torch.arange(0, a0), torch.arange(a0 + P_bank, L)]).long().to(dev)

        # -- refresh pass over the live rows ---------------------------------
        tokens = torch.full((C, T_win), mask_id, dtype=torch.long, device=dev)
        ids = cond.input_ids.clone()
        tsl = cond.target_slice
        ids[0, :, tsl] = tokens
        ids[1, :, :T_win] = tokens
        refresh_attn = _refresh_mask(P_bank, q_r, T_win).to(dev)
        refresh_pos = torch.stack([live_idx, torch.arange(q_r, device=dev)]).long()
        am_refresh = torch.stack([cond.audio_mask[0][live_idx], cond.audio_mask[1][:q_r]])
        ids_live = torch.stack([ids[0][:, live_idx], ids[1][:, :q_r]])
        with torch.no_grad():
            emb = model._prepare_embed_inputs(ids_live, am_refresh)
            model.llm(inputs_embeds=emb, attention_mask=refresh_attn,
                      past_key_values=combined, position_ids=refresh_pos,
                      use_cache=True, return_dict=True)
        info["forward_passes"] += 1
        if wi == 0:
            voice_block = _block(combined, a0, a0 + P_v, a0, None)
        elif P_bank < P and frontier > tail_start:
            # tail rows were computed live this window: keep them for reuse
            lo = P_bank + a0
            tail_blocks.append(_block(combined, lo, lo + (P - P_bank), a0 + P_bank,
                                      tail_start + (P_bank - P_v)))

        # -- mini-passes over the active chunk -------------------------------
        mini_attn = _mini_mask(P_bank, q_r, canvas_off, T_win, (0, emit)).to(dev)
        mini_pos = torch.stack([torch.arange(a0 + P, a0 + P + emit, device=dev),
                                torch.arange(0, emit, device=dev)]).long()
        am_mini = torch.ones(2, emit, dtype=cond.audio_mask.dtype, device=dev)
        torch.manual_seed(seed)
        for k in stock_schedule(C * emit, num_step, engine.t_shift):
            masked = tokens[:, :emit] == mask_id
            rem = int(masked.sum().item())
            if rem == 0:
                break
            ids_slice = torch.stack([ids[0, :, a0 + P:a0 + P + emit], ids[1, :, :emit]])
            with torch.no_grad():
                emb = model._prepare_embed_inputs(ids_slice, am_mini)
                out = model.llm(inputs_embeds=emb, attention_mask=mini_attn,
                                past_key_values=combined, position_ids=mini_pos,
                                use_cache=True, return_dict=True)
                logits = audio_logits(model, out.last_hidden_state).to(torch.float32)
            info["forward_passes"] += 1
            lp = cfg_log_probs(logits[0:1], logits[1:2], engine.guidance, mask_id)[0]
            pred, idx = commit_indices(lp, masked, min(int(k), rem))
            span_tok = tokens[:, :emit].contiguous()
            span_tok.view(-1)[idx] = pred.reshape(-1)[idx]
            tokens[:, :emit] = span_tok
            ids[0, :, tsl] = tokens
            ids[1, :, :T_win] = tokens
            combined.crop(P_bank + q_r)
        if bool((tokens[:, :emit] == mask_id).any()):
            raise RuntimeError(f"window {wi}: active chunk not committed")
        committed = torch.cat([committed, tokens[:, :emit]], dim=1)

        # -- capture the committed chunk's KV for later tails ----------------
        ids_slice = torch.stack([ids[0, :, a0 + P:a0 + P + emit], ids[1, :, :emit]])
        with torch.no_grad():
            emb = model._prepare_embed_inputs(ids_slice, am_mini)
            model.llm(inputs_embeds=emb, attention_mask=mini_attn,
                      past_key_values=combined, position_ids=mini_pos,
                      use_cache=True, return_dict=True)
        tail_blocks.append(_block(combined, P_bank + q_r, P_bank + q_r + emit, a0 + P, s_a))
        combined.crop(P_bank + q_r)
        info["forward_passes"] += 1

        # -- word alignment of the active chunk (selects future tails) -------
        if wi + 1 < n_chunks:
            sup = _word_support(engine, cond, ids, combined, P_bank=P_bank, q_r=q_r,
                                canvas_off=canvas_off, T_win=T_win, emit=emit,
                                prompt_text=prompt_text, target_text=target_text,
                                n_active_words=cw[c1] - cw[c0], n_top_heads=n_top_heads)
            info["forward_passes"] += 1
            for j, sl in enumerate(sup):
                if sl is not None:
                    supp[cw[c0] + j] = (s_a + sl[0], s_a + sl[1])

        tail_blocks = [b for b in tail_blocks if b.f0 is None or b.f0 + b.n > tail_start - 8]
        del combined
        if progress:
            print(f"  window {wi + 1}/{n_chunks}", flush=True)
        yield wi, committed

    assert int(committed.shape[1]) == T


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _sentence_ids(words: Sequence[str]) -> List[int]:
    sid, out = 0, []
    for w in words:
        out.append(sid)
        if re.search(r'[.!?…]["\')\]]*$', w):
            sid += 1
    return out


def _ends_question_or_exclamation(word: str) -> bool:
    return bool(re.search(r'[?!]["\')\]]*$', word))


# ---------------------------------------------------------------------------
# KV blocks and RoPE re-rotation
# ---------------------------------------------------------------------------
@dataclass
class KVBlock:
    """Cond-row K/V of consecutive rows, per layer, at capture positions
    ``pos0..``; ``f0`` is the committed-frame index of the first row (None
    for the voice prompt)."""

    keys: List[Any]
    values: List[Any]
    pos0: int
    f0: Optional[int]
    n: int

    def slice(self, i0: int, i1: int) -> "KVBlock":
        return KVBlock([k[:, i0:i1] for k in self.keys], [v[:, i0:i1] for v in self.values],
                       self.pos0 + i0, None if self.f0 is None else self.f0 + i0, i1 - i0)


def _block(cache, c0: int, c1: int, pos0: int, f0: Optional[int]) -> KVBlock:
    return KVBlock([layer.keys[0, :, c0:c1].detach().clone() for layer in cache.layers],
                   [layer.values[0, :, c0:c1].detach().clone() for layer in cache.layers],
                   int(pos0), f0, c1 - c0)


def _inv_freq(model):
    rot = model.llm.rotary_emb
    if abs(float(getattr(rot, "attention_scaling", 1.0)) - 1.0) > 1e-9:
        raise RuntimeError("scaled RoPE is not supported")
    return rot.inv_freq


def _rotate_keys(keys, delta: int, inv_freq):
    """Move RoPE'd keys by ``delta`` positions (exact for rotate_half RoPE)."""
    if int(delta) == 0:
        return keys
    ang = float(delta) * inv_freq.to(torch.float32)
    emb = torch.cat([ang, ang], dim=-1)
    cos, sin = emb.cos(), emb.sin()
    k = keys.to(torch.float32)
    half = k.shape[-1] // 2
    rot_half = torch.cat([-k[..., half:], k[..., :half]], dim=-1)
    return (k * cos + rot_half * sin).to(keys.dtype)


def _assemble_bank(parts: Sequence[Tuple[KVBlock, int]], inv_freq):
    """Concatenate blocks at new positions into a batch-2 cache (the uncond
    row's bank columns are zeros; every mask blocks them)."""
    from transformers.cache_utils import DynamicCache

    bank = DynamicCache()
    for li in range(len(parts[0][0].keys)):
        k = torch.cat([_rotate_keys(b.keys[li], int(p) - b.pos0, inv_freq) for b, p in parts], dim=1)
        v = torch.cat([b.values[li] for b, _ in parts], dim=1)
        bank.update(torch.stack([k, torch.zeros_like(k)]),
                    torch.stack([v, torch.zeros_like(v)]), li)
    return bank


# ---------------------------------------------------------------------------
# Attention masks
# ---------------------------------------------------------------------------
def _refresh_mask(P_bank: int, q_r: int, T_win: int):
    m = torch.zeros(2, 1, q_r, P_bank + q_r, dtype=torch.bool)
    m[0, 0] = True
    m[1, 0, :T_win, P_bank:P_bank + T_win] = True
    for i in range(T_win, q_r):
        m[1, 0, i, P_bank + i] = True
    return m


def _mini_mask(P_bank: int, q_r: int, canvas_off: int, T_win: int, span: Tuple[int, int]):
    s, e = int(span[0]), int(span[1])
    m = torch.zeros(2, 1, e - s, P_bank + q_r + (e - s), dtype=torch.bool)
    m[0, 0, :, :P_bank + q_r] = True
    m[0, 0, :, P_bank + canvas_off + s:P_bank + canvas_off + e] = False
    m[1, 0, :, P_bank:P_bank + T_win] = True
    m[1, 0, :, P_bank + s:P_bank + e] = False
    m[:, 0, :, P_bank + q_r:] = True
    return m


# ---------------------------------------------------------------------------
# Attention-based word alignment of the active chunk
# ---------------------------------------------------------------------------
def _word_support(engine: Engine, cond, ids, combined, *, P_bank: int, q_r: int,
                  canvas_off: int, T_win: int, emit: int, prompt_text: str,
                  target_text: str, n_active_words: int, n_top_heads: int = 8):
    """Frame span of each active word, from the most monotone attention heads
    of one eager pass over the committed active rows."""
    L, T, P, a0 = cond.L, cond.T, cond.ref_len, cond.audio_start
    combined_len = P_bank + q_r
    full = join_text(prompt_text, target_text)
    words = full.split()
    n_ref = len(prompt_text.split())
    n2 = int(engine.text_ids(f"<|text_start|>{full}<|text_end|>").shape[1])
    style_len = L - T - P - n2
    lo, hi = max(0, n_ref - 1), min(len(words), n_ref + n_active_words + 1)
    lens = {i: int(engine.text_ids("<|text_start|>" + " ".join(words[:i])).shape[1])
            for i in range(lo, hi + 1)}
    cols, roles = [], []
    for i in range(lo, hi):
        cols.append((P_bank + style_len + lens[i], P_bank + style_len + lens[i + 1]))
        roles.append("prev" if i < n_ref else ("active" if i < n_ref + n_active_words else "next"))

    model, dev = engine.model, engine.device
    attn_bool = _mini_mask(P_bank, q_r, canvas_off, T_win, (0, emit)).to(dev)
    edtype = next(model.llm.parameters()).dtype
    attn = torch.zeros(attn_bool.shape, dtype=edtype, device=dev)
    attn.masked_fill_(~attn_bool, torch.finfo(edtype).min)   # eager needs additive
    pos = torch.stack([torch.arange(a0 + P, a0 + P + emit, device=dev),
                       torch.arange(0, emit, device=dev)]).long()
    am = torch.ones(2, emit, dtype=cond.audio_mask.dtype, device=dev)
    ids_slice = torch.stack([ids[0, :, a0 + P:a0 + P + emit], ids[1, :, :emit]])

    llm = model.llm
    prev_impl = llm.config._attn_implementation
    llm.config._attn_implementation = "eager"
    try:
        with torch.no_grad():
            emb = model._prepare_embed_inputs(ids_slice, am)
            out = llm(inputs_embeds=emb, attention_mask=attn, past_key_values=combined,
                      position_ids=pos, use_cache=True, output_attentions=True,
                      return_dict=True)
        mats, scores = [], []
        for A in out.attentions:                      # [2, H, q, K]
            a = A[0].float()
            for h in range(a.shape[0]):
                m = np.stack([a[h, :, t0:t1].sum(dim=-1).cpu().numpy() for t0, t1 in cols],
                             axis=1)
                mats.append(m)
                scores.append(_monotonicity(m))
        del out
    finally:
        llm.config._attn_implementation = prev_impl
    combined.crop(combined_len)

    order = np.argsort(scores)[::-1][:n_top_heads]
    assign = _monotone_assign(np.mean([mats[i] for i in order], axis=0))
    supports: List[Optional[Tuple[int, int]]] = []
    for j, role in enumerate(roles):
        if role == "active":
            fr = np.nonzero(assign == j)[0]
            supports.append((int(fr[0]), int(fr[-1]) + 1) if fr.size else None)
    return supports


def _monotonicity(m: np.ndarray) -> float:
    if m.shape[0] < 2 or m.shape[1] < 1:
        return 0.0
    a = m.argmax(axis=1)
    return float(np.mean(a[1:] >= a[:-1])) * (len(np.unique(a)) / float(m.shape[1]))


def _monotone_assign(m: np.ndarray) -> np.ndarray:
    a = m.argmax(axis=1).astype(int)
    if len(a) >= 3:
        med = a.copy()
        for i in range(1, len(a) - 1):
            med[i] = int(np.median(a[i - 1:i + 2]))
        a = med
    for i in range(1, len(a)):
        a[i] = max(a[i], a[i - 1])
    return a


def _safe_decode(engine: Engine, codes, spans) -> np.ndarray:
    """Decode the committed grid; if it is too long for one codec call, split
    at the chunk boundary nearest the middle and recurse."""
    try:
        return engine.decode_audio(codes).numpy().astype(np.float32)
    except Exception:
        T = int(codes.shape[1])
        if T < 2 or len(spans) < 2:
            raise
        cut = min((e for (_, e) in spans[:-1]), key=lambda e: abs(e - T // 2), default=T // 2)
        left = [(s, e) for (s, e) in spans if e <= cut]
        right = [(s - cut, e - cut) for (s, e) in spans if s >= cut]
        return np.concatenate([_safe_decode(engine, codes[:, :cut], left),
                               _safe_decode(engine, codes[:, cut:], right)])
