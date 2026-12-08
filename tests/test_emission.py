"""CPU check of the delayed-boundary emitter with a fake codec."""
import numpy as np
import torch

from bstts.emission import DelayedBoundaryEmitter

HOP = 4


class FakeEngine:
    sampling_rate = 100
    frame_rate = 25.0                     # -> hop of 4 samples per frame

    def decode_audio(self, codes):        # sample value = frame index
        return torch.as_tensor(np.repeat(codes[0].numpy(), HOP).astype(np.float32))


def run(spans, hold):
    T = spans[-1][1]
    codes = torch.arange(T).view(1, T)
    em = DelayedBoundaryEmitter(FakeEngine(), spans, hold)
    pieces = [em.push(i, codes[:, :e]) for i, (_, e) in enumerate(spans)]
    return np.concatenate(pieces)


def test_pieces_tile_the_utterance_in_order():
    for spans in ([(0, 30), (30, 65), (65, 90)], [(0, 5), (5, 9), (9, 40)], [(0, 12)]):
        for hold in (0, 4, 8, 20):
            out = run(spans, hold)
            assert np.array_equal(out, np.repeat(np.arange(spans[-1][1]), HOP))


def test_first_chunk_emitted_at_its_commit():
    em = DelayedBoundaryEmitter(FakeEngine(), [(0, 30), (30, 60)], 8)
    assert len(em.push(0, torch.arange(30).view(1, 30))) == (30 - 8) * HOP
