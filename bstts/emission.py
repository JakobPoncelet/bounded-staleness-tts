"""Streaming audio emission: delayed-boundary decoding of committed chunks.

The codec decoder is non-causal (receptive field of about +/-10 frames), so
decoding each chunk on its own leaves an audible seam at every chunk boundary.
Delayed-boundary emission avoids this without reading the future: when chunk
``i`` commits, its audio is emitted except for its last ``hold`` frames; those
are emitted when chunk ``i + 1`` commits, decoded together with real context on
both sides. The streamed waveform then matches a single full decode (hold = 8
frames: 47 dB SNR, same UTMOS), at a steady-state emission lag of ``hold`` x
40 ms; the first audio is not delayed.
"""
from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

import numpy as np
import torch

DEFAULT_HOLD = 8


class DelayedBoundaryEmitter:
    """Turns chunk commits into audio pieces.

    Call :meth:`push` after chunk ``i`` commits, with the committed codes
    ``[C, >= spans[i][1]]``; it returns the audio that can be emitted now.
    The pieces of all calls concatenate to the full utterance."""

    def __init__(self, engine, spans: Sequence[Tuple[int, int]], hold: int = DEFAULT_HOLD):
        self.engine = engine
        self.spans = [(int(a), int(b)) for a, b in spans]
        self.hold = int(hold)
        self.emitted = 0
        self.hop = int(engine.sampling_rate // engine.frame_rate)

    def push(self, chunk: int, codes: torch.Tensor) -> np.ndarray:
        _, e = self.spans[chunk]
        last = chunk == len(self.spans) - 1
        target = e if last else max(e - self.hold, self.emitted)
        if target <= self.emitted:           # chunk shorter than the hold
            return np.zeros(0, dtype=np.float32)
        win_a = max(0, self.emitted - self.hold)
        wav = self.engine.decode_audio(codes[:, win_a:e].to("cpu")).numpy()
        piece = wav[(self.emitted - win_a) * self.hop:(target - win_a) * self.hop]
        self.emitted = target
        return piece.astype(np.float32)


def stream_pieces(engine, commits: Iterator[Tuple[int, torch.Tensor]],
                  spans: Sequence[Tuple[int, int]], hold: int = DEFAULT_HOLD
                  ) -> Iterator[np.ndarray]:
    """Decode ``(chunk_index, committed_codes)`` commits into audio pieces."""
    em = DelayedBoundaryEmitter(engine, spans, hold)
    for chunk, codes in commits:
        piece = em.push(chunk, codes)
        if piece.size:
            yield piece


def concat(pieces: List[np.ndarray]) -> np.ndarray:
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
