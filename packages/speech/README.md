# `speech` — Audio & Speech Foundation Models for LiTorch

Native PyTorch/LiTorch audio & speech architectures built on `lib/nnlib` and `modelzoo`.

## Included Architectures

- **Whisper** (`WhisperModel`, `WhisperEncoder`, `WhisperDecoder`): 2× Conv1d log-Mel stem + bidirectional Transformer encoder + causal/cross-attention decoder with incremental encoder/decoder KV-cache and Hugging Face `openai/whisper-*` checkpoint loading & saving.
- **Wav2Vec 2.0 & HuBERT** (`Wav2Vec2Model`, `HuBERTModel`, `ctc-greedy-decode`): 7-layer raw-waveform 1D CNN frontend + grouped Conv1d relative positional embedding + Transformer encoder + CTC head.
- **EnCodec & DAC** (`EnCodecModel`, `DACModel`, `ResidualVectorQuantizer`): SEANet multi-stride 1D encoder + Residual Vector Quantizer (RVQ with straight-through gradient estimator) + ConvTranspose1d waveform decoder.

## Quick Start

```scheme
(import "speech")

(define bundle (speech-load "whisper-tiny" 'device (torch-default-device)))
(define whisper (dict-ref bundle 'model))
(define tokens  (whisper 'generate mel-tensor 'max-new-tokens 64))
```
