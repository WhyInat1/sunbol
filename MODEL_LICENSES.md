# Model, library and data licences

Sunbol's own code is MIT. It downloads models at run time (none are inside the wheel) and uses the libraries below. Every model licence below allows commercial use; see "Provenance notes" for questions we are still checking. Sunbol's own Python dependencies are permissive or LGPL (named below); no GPL or AGPL Python package is used, and Sunbol does not use espeak-ng or phonemizer. One optional binary wheel, PyAV (required by faster-whisper for the [whisper] extra), bundles GPL video encoders (x264, x265) that Sunbol never calls; pip installs it from PyPI, and Sunbol's demo Space and Docker image leave it out. numpy and ctranslate2 wheels also bundle GCC runtime libraries (libgfortran, libgomp) under the GCC Runtime Library Exception.

## Models Sunbol downloads

| Model | Used for | Source | Licence | Notes |
|---|---|---|---|---|
| IndicConformer 600M multilingual (AI4Bharat) | Speech to text, Indian languages | `ai4bharat/indic-conformer-600m-multilingual` | MIT | Sunbol runs it as ONNX on CPU. It downloads a byte-identical copy of the ONNX files (CTC files only) from `https://huggingface.co/WhyInat1/indic-conformer-600m-onnx` (MIT, with the upstream licence and notice; the SHA-256 of every file is pinned in Sunbol and listed at `github.com/WhyInat1/sunbol-models`) |
| Whisper (OpenAI), CTranslate2 conversions | Speech to text, English (`[whisper]` extra) | `Systran/faster-whisper-tiny`; the large-v3-turbo conversion `dropbox-dash/faster-whisper-large-v3-turbo` | MIT | Run with faster-whisper (MIT) and CTranslate2 (MIT) |
| Silero VAD v6 | Finding speech in audio | ONNX file from the `silero-vad` 6.2.3 release | MIT | Only the ONNX weights are used |
| IndicXlit (AI4Bharat) | Checking the Roman spelling of Hinglish words | `ai4bharat/IndicXlit` (model weights, not the pip package) | MIT | Converted once to a safe tensor format; Sunbol never unpickles it at run time |
| Indic Parler-TTS (AI4Bharat) | Studio voice | `ai4bharat/indic-parler-tts` | Apache-2.0 | Gated by AI4Bharat, so it loads only from a development mirror with `SUNBOL_ALLOW_DEV_MIRRORS=1`. Development only in this version: no install command. See "Provenance notes" |
| flan-t5-large tokenizer files (Google) | Reading the studio voice's description text | `google/flan-t5-large` (tokenizer files only) | Apache-2.0 | |
| Kokoro-82M (hexgrad), ONNX export | English voice, light Hindi voice | `onnx-community/Kokoro-82M-v1.0-ONNX` | Apache-2.0 | Run directly with onnxruntime. Pronunciations come from misaki, not from espeak-ng. See "Provenance notes" |

## Libraries

| Library | Licence | Notes |
|---|---|---|
| onnxruntime | MIT | Its builds contain Microsoft usage telemetry. Sunbol sets `ORT_DISABLE_TELEMETRY=1` before onnxruntime loads, and also calls `disable_telemetry_events()` (which covers Windows event tracing). Calling `disable_telemetry_events()` alone does not stop it on Linux |
| numpy | BSD-3-Clause | |
| soundfile | BSD-3-Clause; its wheel bundles libsndfile and its codecs (LGPL-2.1 / LGPL-2.0-or-later, BSD) | Reads WAV, FLAC, OGG/Opus and MP3 |
| faster-whisper, ctranslate2 | MIT | `[whisper]` extra |
| PyAV (`av`) | BSD-3-Clause (bindings); its wheel bundles FFmpeg (LGPL-3.0-or-later), x264 and x265 (GPL-2.0-or-later), gnutls/nettle/gmp/libunistring (LGPL) | Installed by pip from PyPI with the `[whisper]` extra, because faster-whisper requires it. Sunbol uses it only to read M4A/AAC/WebM files. Not included in Sunbol's demo Space or Docker image |
| tokenizers, huggingface-hub, safetensors, sentencepiece | Apache-2.0 | |
| misaki | Apache-2.0 | English pronunciation for Kokoro; installed without its GPL `[en]` extra |
| starlette, uvicorn | BSD-3-Clause | `[server]` extra |
| python-multipart | Apache-2.0 | `[server]` extra |
| platformdirs | MIT | |
| PyTorch, transformers, parler-tts | BSD-style / Apache-2.0 / Apache-2.0 | Only for the studio voice, which is development only in this version; no Sunbol extra installs them |
| TypeScript (build only) | Apache-2.0 | JavaScript client build; not shipped |

## Evaluation data (used to measure Sunbol; never shipped)

No audio or transcript from any of these is in git, the wheel, the npm package, the images or the demo. Only scores are published.

| Dataset | Licence | Use |
|---|---|---|
| FLEURS (Conneau et al., 2022) | CC BY 4.0 | Natural-speech test, 15 languages x 25 clips |
| Kathbath noisy test (AI4Bharat) | Stated differently: CC0 (packaging, IndicSUPERB README) and CC BY 4.0 (Hugging Face card). We apply the strictest treatment: evaluation only, scores only, no audio or transcripts redistributed | Noisy-speech test |
| MUCS 2021 Hindi-English (OpenSLR 104) | CC BY-SA 4.0 | Code-mixed test, evaluation only |
| FSD50K (Fonseca et al., 2022) | Compilation and labels CC BY 4.0; clips per Freesound uploader. We use only CC0 and CC BY clips | Background noise; every CC BY clip is credited in NOTICE |
| MS-SNSD noise clips | Freesound-sourced noise types only, CC0 per the MS-SNSD README (the README does not map files to sources, so the selection is by noise type); repository code MIT | Background noise |
| DEMAND (Thiemann, Ito, Vincent, 2013; DOI 10.5281/zenodo.1227121) | The Zenodo record states both CC BY 4.0 and CC BY-SA 3.0; we follow CC BY-SA 3.0 | Background noise |
| OpenSLR 28 room responses and noises (RWCP, REVERB 2014, Aachen AIR) | Apache-2.0, as stated by OpenSLR | Room echo for the TV/music test |

## Provenance notes (still being checked)

- Indic Parler-TTS: AI4Bharat lists its training data as GLOBE, IndicTTS, LIMMITS and Rasa. IIT Madras publishes its own licence for IndicTTS, which asks that its copyright notice be kept and limits resale of derivative works. We have not yet confirmed with AI4Bharat how this applies to the released model; until we do, treat it as an open question.
- Kokoro-82M: its model card says it was trained on permissive and public-domain audio and on synthetic audio from closed commercial TTS models, and credits CC BY audio (Koniwa, CC BY 3.0; SIWIS, CC BY 4.0).
- Silero: Sunbol uses only Silero VAD (MIT). Silero's text-to-speech models have a non-commercial licence and are not used.
