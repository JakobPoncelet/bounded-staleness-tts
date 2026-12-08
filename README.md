# Bounded-staleness KV caching for streaming masked-diffusion TTS

Code and audio samples for *Training-free streaming of masked-diffusion
non-autoregressive TTS with bounded-staleness KV caching*.

**Audio samples:** https://jakobponcelet.github.io/bounded-staleness-tts/

The method streams [OmniVoice](https://github.com/k2-fsa/OmniVoice), a
masked-diffusion (iterative unmasking) zero-shot TTS model, without any
training: the target is generated chunk by chunk on one canvas, and the
key/value states of rows outside the active chunk are cached and refreshed only
at chunk boundaries.

## Install

```bash
pip install -e .
```

Python ≥ 3.10 and a CUDA GPU. The samples were generated with `omnivoice
0.1.5`, `transformers 5.7.0` and `torch 2.11`. The model
([`k2-fsa/OmniVoice`](https://huggingface.co/k2-fsa/OmniVoice), pinned to the
revision used for the samples) is downloaded on first use.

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

Defaults are the settings used for the samples: 16 steps, 4 words per chunk,
guidance 2.0, t_shift 0.1, seed 1234. `--lang` sets the language tag (`en`,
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

`capture_voice_bank` exposes the stack's voice bank on its own.

## Notes

* This code changes how OmniVoice is run, not the model itself: the streaming
  modes aim to match the quality of offline OmniVoice generation, so they also
  inherit its limitations. Occasional errors of the base model, such as
  skipped or mispronounced words or a less faithful voice match, can occur in
  every mode, including `offline`.
* The voice prompt transcript must cover the whole prompt audio.
* Samples on the page use public test data: LibriTTS (CC BY 4.0) and FLEURS
  (CC BY 4.0) voice prompts and reference recordings. All generated audio is
  synthetic.
* OmniVoice is released under Apache-2.0 by its authors; this repository
  (Apache-2.0) only wraps it.
