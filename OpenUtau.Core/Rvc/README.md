# RVC v2 Voicebank Support

This folder implements first-class **RVC v2** (Retrieval-based Voice Conversion v2)
voicebank support for OpenUtau Mobile.

## How it works

RVC is a *voice conversion* model, not a TTS acoustic model: it has no notion of
phonemes or score. To make it usable as a singing voicebank, an RVC v2 bank here
is a **packed DiffSinger-style bank** plus the RVC conversion assets. Rendering a
phrase runs two stages:

1. **Base synthesis** — the inherited DiffSinger acoustic model + vocoder produce a
   44.1 kHz base voice from the score (`DiffSingerRenderer`).
2. **RVC conversion** — the base audio is resampled to 16 kHz, run through
   ContentVec/HuBERT to get content features, optionally blended with the
   retrieval index (KNN, `index_rate`), and fed to the NSF-HiFiGAN `net_g`
   generator conditioned on the score f0. The output is resampled back to
   44.1 kHz.

Every conversion step **fails soft**: if any RVC asset is missing or its ONNX I/O
is incompatible, the renderer returns the base DiffSinger audio instead of
crashing. This keeps renders robust on low-end Android devices.

## Voicebank layout

```
MySinger/
  character.txt / character.yaml      # standard OpenUtau metadata
  dsconfig.yaml                       # DiffSinger acoustic config (base synthesis)
  acoustic.onnx
  phonemes.txt
  dsvocoder/ or vocoder dependency    # base vocoder
  rvc.yaml                            # RVC manifest (presence => detected as RVC)
  model.onnx                          # RVC NSF-HiFiGAN generator (net_g)
  contentvec.onnx                     # HuBERT/ContentVec feature extractor
  added.bin                           # optional retrieval index (see below)
```

The presence of `rvc.yaml` is what makes the bank load as `USingerType.Rvc` and
use `RvcRenderer`.

### `rvc.yaml`

```yaml
model: model.onnx          # net_g generator
content_vec: contentvec.onnx
index: added.bin           # optional; "" to disable retrieval
version: v2                # v2 = 768-dim features, v1 = 256-dim
feature_dim: 768
sample_rate: 40000         # generator output rate (40000 / 48000)
f0: true
speaker_id: 0
default_index_rate: 0.5
default_protect: 0.33
default_pitch_shift: 0
```

### Retrieval index format

faiss has no Android-friendly managed binding, so the index is a flat feature
bank searched by brute-force KNN (`RvcIndex`). Convert a trained
`added_*.index` to either:

- **Headed `.bin`**: `"RVCI"` magic, `int32 version=1`, `int32 count`,
  `int32 dim`, then `float32[count*dim]` (row-major, little-endian); or
- **Headerless** raw `float32[count*dim]` matrix (set `feature_dim` in `rvc.yaml`).

## User settings (Settings ▸ Render)

- **Index rate** (0–1) — retrieval blend; higher = closer to training timbre.
- **Protect** (0–0.5) — protects voiceless consonants/breaths; lower = stronger.
- **Pitch shift** (semitones) — global transposition for the RVC stage.
- **Low-memory mode** — frees RVC ONNX sessions after each phrase.

## TODOs / parity

- On-device f0 estimation (rmvpe/harvest) instead of reusing the score curve
  (`Preferences.RvcF0Method`).
- INT8/FP16 quantized session options and NNAPI/CoreML execution providers.
- Direct `.pth` import with on-device conversion to ONNX.
- iOS / WebAssembly: the renderer is platform-agnostic, but execution-provider
  selection (`Onnx.getRunnerOptions`) needs CoreML wiring for iOS.
