"""Command line interface.

    bstts short --ref-audio prompt.wav --ref-text "..." --text "..." \
                --mode stack --out out.wav
    bstts long  --ref-audio prompt.wav --ref-text "..." --text-file story.txt \
                --out story.wav
"""
from __future__ import annotations

import argparse
import json
import time

import soundfile as sf

from .model import DEFAULT_CHECKPOINT, load_engine
from .shortform import MODES


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ref-audio", required=True, help="voice prompt (wav/flac)")
    p.add_argument("--ref-text", required=True,
                   help="exact transcript of the whole voice prompt")
    p.add_argument("--out", required=True, help="output wav (24 kHz)")
    p.add_argument("--lang", default="en", help="language code, e.g. en, de, zh")
    p.add_argument("--duration", type=float, default=None,
                   help="target duration in seconds (default: OmniVoice's estimate)")
    p.add_argument("--num-step", type=int, default=16,
                   help="unmasking steps per chunk (offline: for the whole canvas)")
    p.add_argument("--words-per-chunk", type=_at_least_2, default=4)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                   help="Hugging Face repo id or local directory")
    p.add_argument("--revision", default=None,
                   help="model revision (default: the one used for the samples)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--stream", action="store_true",
                   help="decode chunks as they commit (delayed-boundary emission) and "
                        "report the time to first audio")
    p.add_argument("--warmup", action="store_true",
                   help="run one tiny synthesis first so timings reflect a warm GPU")


def _at_least_2(v: str) -> int:
    if int(v) < 2:
        raise argparse.ArgumentTypeError("must be >= 2 (shorter chunks are merged)")
    return int(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bstts", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("short", help="one canvas: offline / stock / refresh / stack")
    _common(ps)
    ps.add_argument("--text", required=True)
    ps.add_argument("--mode", choices=MODES, default="stack")
    ps.add_argument("--capture-text", default=None,
                    help="stack: sentence used to capture the voice bank "
                         "(default: a fixed sentence in --lang)")
    ps.add_argument("--capture-frames", type=int, default=250,
                    help="stack: canvas length (frames) of the voice-bank capture")
    pl = sub.add_parser("long", help="rolling-window R-stack synthesis of a long text")
    _common(pl)
    src = pl.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--text-file")
    pl.add_argument("--tail-k", type=int, default=1,
                    help="committed chunks kept as context (K)")
    a = ap.parse_args(argv)

    engine = load_engine(a.checkpoint, a.revision, device=a.device, lang=a.lang)
    if a.warmup:
        from .warmup import warmup

        warmup(engine, long_form=(a.cmd == "long"))
    ref_codes = engine.encode_file(a.ref_audio)
    frames = engine.seconds_to_frames(a.duration) if a.duration is not None else None
    if a.cmd == "short":
        from .shortform import stream, synthesize

        kw = dict(mode=a.mode, num_frames=frames, num_step=a.num_step,
                  words_per_chunk=a.words_per_chunk, seed=a.seed,
                  capture_text=a.capture_text, capture_frames=a.capture_frames)
        text, run, run_stream = a.text, synthesize, stream
    else:
        from .longform import stream_long, synthesize_long

        text = a.text if a.text is not None else open(a.text_file, encoding="utf-8").read()
        text = " ".join(text.split())
        kw = dict(num_frames=frames, tail_k=a.tail_k, num_step=a.num_step,
                  words_per_chunk=a.words_per_chunk, seed=a.seed)
        run, run_stream = synthesize_long, stream_long
    if a.stream:
        import numpy as np

        t0, ttfa, pieces = time.perf_counter(), None, []
        for piece in run_stream(engine, ref_codes, a.ref_text, text, **kw):
            if ttfa is None:
                ttfa = time.perf_counter() - t0
            pieces.append(piece)       # a live application would play it here
        audio = np.concatenate(pieces)
        info = dict(time_to_first_audio_s=round(ttfa, 3), pieces=len(pieces),
                    wall_s=round(time.perf_counter() - t0, 3))
    else:
        if a.cmd == "long":
            kw["progress"] = True
        audio, info = run(engine, ref_codes, a.ref_text, text, **kw)
    sf.write(a.out, audio, engine.sampling_rate)
    info.pop("chunks", None)
    info.pop("spans", None)
    print(json.dumps(dict(out=a.out, seconds=round(len(audio) / engine.sampling_rate, 2),
                          **info)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
