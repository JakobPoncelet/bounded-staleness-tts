# Bounded-staleness KV caching for streaming masked-diffusion TTS

Code and audio samples for *Training-free streaming of masked-diffusion
non-autoregressive TTS with bounded-staleness KV caching*.

**Paper:** link will be added after publication  
**Audio samples:** https://jakobponcelet.github.io/bounded-staleness-tts/

The method streams [OmniVoice](https://github.com/k2-fsa/OmniVoice), a
masked-diffusion (iterative unmasking) zero-shot TTS model, without any
training: the target is generated chunk by chunk on one canvas, and the
key/value states of rows outside the active chunk are cached and refreshed only
at chunk boundaries.

This is output-side streaming: as in offline decoding, the complete text of the
current synthesis unit is needed before generation starts (in practice, one
sentence or even a single clause at a time is sufficient); the audio is then generated and played chunk by chunk, and
the 4-word chunks set how much audio is committed at a time, not which words
the model sees.

## Install

```bash
pip install -e .
```

Python ≥ 3.10 and a CUDA GPU. The samples were generated with `omnivoice
0.1.5`, `transformers 5.7.0` and `torch 2.11`. The model
([`k2-fsa/OmniVoice`](https://huggingface.co/k2-fsa/OmniVoice), pinned to the
revision used for the samples) is downloaded on first use.

Tests (CPU only): `pip install -e ".[test]" && pytest`.

## Short-form synthesis

```bash
bstts short --ref-audio prompt.wav --ref-text "Exact transcript of the prompt." \
            --text "The sentence to synthesise." --mode stack --out out.wav
```

| `--mode`  | What it does |
|-----------|--------------|
| `offline` | Whole canvas unmasked at once (16 full forward passes). Not streamable; the quality reference. |
| `stock`   | Chunk-wise streaming: 4-word chunks committed left to right on one canvas, 16 steps each, every step a full forward pass. |
| `refresh` | Bounded-staleness KV caching: one full forward per chunk fills a KV bank, then the chunk's 16 steps run over its own rows only. |
| `stack`   | `refresh` plus a persistent voice-prompt bank: the prompt's KV is captured once and reused, with RoPE re-basing of the live rows. |

Defaults are the settings used for the samples: 16 steps, 4 words per chunk
and seed 1234; guidance (2.0) and t_shift (0.1) are fixed. `--lang` sets the language tag (`en`,
`de`, `zh`, ...). The target duration defaults to OmniVoice's own estimate;
`--duration` (seconds) overrides it. The samples used the duration of the
reference recording.

`stack` captures the voice bank from the prompt plus a fixed sentence
(`--capture-text`, default: a sentence in `--lang`, see
[`bstts/capture_texts.py`](bstts/capture_texts.py)) and an all-mask canvas of
`--capture-frames` frames (default 250 = 10 s). For the samples, the canvas
length was the median target length of the test set.

## Long-form synthesis

```bash
bstts long --ref-audio prompt.wav --ref-text "Exact transcript of the prompt." \
           --text-file story.txt --out story.wav
```

Rolling-window synthesis (R-stack): one window per 4-word chunk, conditioned on
the voice prompt plus the words of the last `--tail-k` committed chunks
(default 1), with a 2-chunk masked lookahead. The voice prompt and every
committed chunk are encoded into the KV cache once and reused, so the cost
per window does not grow with the length of the text. Space-delimited
languages only.

## Streaming

Add `--stream` to either command to decode audio while it is generated; the
CLI then reports the time to first audio (add `--warmup` to measure it on a
warm GPU; in a long-running service, call `bstts.warmup(engine)` once after
loading). In Python, `stream` and
`stream_long` yield audio pieces (24 kHz float32) as chunks commit:

```python
from bstts import capture_voice_bank, load_engine, stream
from bstts.capture_texts import capture_text_for

engine = load_engine(lang="en")
codes = engine.encode_file("prompt.wav")
ref_text = "Exact transcript of the prompt."
# once per voice: the voice-prompt bank (capture sentence + 250-frame canvas)
bank = capture_voice_bank(engine, codes, ref_text, capture_text_for("en"), 250)
for piece in stream(engine, codes, ref_text, "The sentence to synthesise.",
                    mode="stack", voice_bank=bank):
    play(piece)                                        # your audio sink
```

The codec decoder looks about 10 frames to each side, so decoding each chunk
on its own leaves an audible seam at every chunk boundary. The streaming
functions therefore emit each chunk without its last 8 frames and release
those once the next chunk exists, decoded with context on both sides
(delayed-boundary emission: 320 ms steady-state lag, first audio not
delayed). The streamed audio matches a single full decode (38-58 dB SNR), and
the generated tokens are identical to `synthesize` / `synthesize_long`.

On an RTX 3060 (12 GB), first audio arrived after about 0.6-0.8 s with
`refresh` and `stack` and 1-1.5 s with `stock`; `refresh` and `stack`
generated 6-10 s utterances 1.4-2.6x faster than real time (`stock` roughly at
real time). Long-form R-stack started playing after 0.8 s and generated a
71 s passage in 47 s.

## Python

```python
import soundfile as sf
from bstts import load_engine, synthesize, synthesize_long

engine = load_engine(lang="en")
codes = engine.encode_file("prompt.wav")
audio, info = synthesize(engine, codes, "Exact transcript of the prompt.",
                         "The sentence to synthesise.", mode="refresh")
sf.write("out.wav", audio, engine.sampling_rate)
```

`capture_voice_bank` returns a reusable voice bank for `stack` (`voice_bank=`).

## Notes

* This code changes how OmniVoice is run, not the model itself: the streaming
  modes aim to match the quality of offline OmniVoice generation, so they also
  inherit its limitations. Occasional errors of the base model, such as
  skipped or mispronounced words or a less faithful voice match, can occur in
  every mode, including `offline`.
* The voice prompt transcript must cover the whole prompt audio.
* Voice prompts and reference recordings on the samples page come from
  LibriTTS (derived from LibriVox audiobooks) and FLEURS, both CC BY 4.0; the
  voices belong to their original speakers. The generated samples are
  synthetic and provided only to illustrate the research: please do not
  redistribute them or use them to imitate or identify the speakers.
* OmniVoice is released under Apache-2.0 by its authors; this repository
  (Apache-2.0) only wraps it.
