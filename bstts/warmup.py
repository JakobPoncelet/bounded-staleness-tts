"""GPU warm-up: run each code path once so later requests are not slowed
down by one-time CUDA initialisation (kernel loading, allocator growth,
attention kernel selection). Outputs of later requests are unaffected."""
from __future__ import annotations

import numpy as np

from .longform import synthesize_long
from .model import Engine
from .shortform import synthesize


def warmup(engine: Engine, long_form: bool = True) -> None:
    """Run tiny ``stock`` and ``stack`` syntheses (and one long-form window
    pair) on one second of silence."""
    codes = engine.encode_audio(np.zeros(engine.sampling_rate, dtype=np.float32),
                                engine.sampling_rate)
    ref, text = "Hello there.", "This is a short warm up sentence for the model."
    for mode in ("stock", "stack"):
        synthesize(engine, codes, ref, text, mode=mode, num_frames=75)
    if long_form:
        synthesize_long(engine, codes, ref, text, num_frames=75)
