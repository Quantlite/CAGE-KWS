# CAGE-KWS: on-device wake-word detection for ESP32-S3

**Confidence-Adaptive Gated Edge Keyword Spotting.** A tiny keyword-spotting model that listens for the wake phrase **"Hey Astra"** on an ESP32-S3 with an INMP441 I2S microphone, then hands the command audio to a streaming speech recogniser on a host. Built for **Smart India Hackathon 2026** (problem statement SIH26172, ISRO, Hardware / Smart Automation) by team **ASTRAAA**.

| | |
|---|---|
| **Model** | DS-CNN-Small on log-mel features, quantised to **INT8 TFLite** |
| **Size** | **~36.9 KB** model |
| **Validation accuracy** | **98.33%** (held-out validation split; evaluation log not yet in this repo) |
| **Target hardware** | ESP32-S3 + INMP441 I2S mic (TFLite Micro) |
| **Host side (planned)** | WebSocket/TCP stream → Vosk streaming ASR → command parser |

https://github.com/Quantlite/CAGE-KWS/raw/main/SIH.mp4

### Status

| Stage | Status |
|---|---|
| Dataset pipeline (positives, hard negatives, Speech Commands, ESC-50/MUSAN noise, augmentation) | ✅ Done |
| Training, INT8 quantisation, evaluation | ✅ Done |
| Terminal prototype detecting "Hey Astra" on a laptop mic | ✅ Done |
| False-trigger robustness re-testing | 🔄 In progress |
| ESP32-S3 deployment, on-device debounce, latency/RAM benchmark | ⏳ Pending |
| WebSocket streaming, Vosk ASR, end-to-end command → action | ⏳ Pending |

> Accuracy is on the held-out validation split. The latency printed by `evaluate.py` is host-CPU only; on-device numbers will be added after ESP32-S3 benchmarking.

### Team and contributions

Team ASTRAAA. _To add: team members and who built which part._

### Repository layout

| File | Purpose |
|---|---|
| `prepare_dataset.py` | Standardise to 1 s / 16 kHz mono, augment (noise mix, time shift, pitch jitter), split |
| `generate_synthetic_positives.py` | Optional Piper TTS positives |
| `features.py` | Log-mel feature extraction |
| `train.py` | DS-CNN-Small training |
| `quantize.py` | Full-integer INT8 TFLite conversion with a representative dataset |
| `evaluate.py` | Accuracy, false-reject / false-accept rates, false activations per hour, latency |
| `estimate_resources.py` | Rough RAM / flash estimate for the microcontroller |
| `live_test.py` | Real-time microphone test on a laptop |
| `model_out/kws_model/` | Trained float SavedModel. The INT8 `.tflite` file is not committed (`*.tflite` is in `.gitignore`); `quantize.py` regenerates it |

---

## Training pipeline


Trains a DS-CNN-Small keyword spotter for the phrase "hey astra", then
quantizes it to INT8 TFLite for ESP32-S3 deployment.

## 0. Install deps

```bash
pip install -r requirements.txt
# Optional, for synthetic positive generation:
pip install piper-tts
```

## 1. Collect raw audio

Put raw (any format/sample-rate) recordings into:

```
raw/
  positive/       # you and others saying "hey astra" — aim for 50-150 clips
  hard_negative/  # phonetically close phrases, deliberately said
  negative/       # unpack Google Speech Commands here (other single words)
  background/     # unpack ESC-50 / MUSAN noise clips here
```

Google Speech Commands: https://www.tensorflow.org/datasets/catalog/speech_commands
ESC-50: https://github.com/karoldvl/ESC-50

Record positives with your phone in several rooms/distances. Vary pace and
loudness. 2-3 seconds per clip, phrase somewhere in the middle.

## 2. (Optional) Generate synthetic positives with Piper TTS

```bash
python generate_synthetic_positives.py --text "hey astra" --n 2000 --out raw/positive_synth
```

This needs Piper voice models downloaded once (script prints the command).

## 3. Standardize + augment + split

```bash
python prepare_dataset.py --raw_dir raw --out_dir dataset
```

Produces `dataset/train`, `dataset/val`, `dataset/test`, each with
`positive/`, `negative/`, `background/` subfolders of 1-second 16kHz mono
WAVs, augmented with noise mixing, time-shift, and pitch jitter.

## 4. Train

```bash
python train.py --data_dir dataset --epochs 40 --out_dir model_out
```

Saves `model_out/kws_model` (SavedModel) and `model_out/best.weights.h5`.

## 5. Quantize to INT8 TFLite

```bash
python quantize.py --saved_model model_out/kws_model --data_dir dataset --out model_out/hey_astra_int8.tflite
```

## 6. Evaluate

```bash
python evaluate.py --tflite model_out/hey_astra_int8.tflite --data_dir dataset/test
```

Reports: accuracy, false-reject rate, false-accept rate, estimated
false-activations/hour, and per-inference latency (host CPU, as a rough
proxy — re-measure on the actual ESP32-S3 before trusting these numbers).

## Notes / things you must verify yourself

- All thresholds (SNR ranges, augmentation counts, debounce frame count)
  are reasonable starting points, NOT tuned values. Tune them against
  your own validation set.
- The <256KB RAM / <10% CPU targets are only meaningful once measured on
  the actual ESP32-S3 — this pipeline gets you a trained + quantized
  model; the on-device benchmarking is a separate, later step.
