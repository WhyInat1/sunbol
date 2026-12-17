---
title: Sunbol
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Sunbol speech engine demo (English only for now)
models:
- Systran/faster-whisper-tiny
- dropbox-dash/faster-whisper-large-v3-turbo
- onnx-community/Kokoro-82M-v1.0-ONNX
---

# Sunbol demo

**Listen. Speak. Indian languages and English.**

Free and open source (MIT). Speak or upload audio to get text, or type something to hear it. This demo runs on a small free computer, so give it a few seconds.

Sunbol turns speech into text in Indian languages and English (22 Indian languages supported, 13 measured so far), and reads text aloud in English, with an experimental Hindi voice. You can run the same thing on your own computer with no account and no cloud API key: see the source code linked from the demo page. This demo runs English only for now. Indian languages work when you run Sunbol on your own computer.

This page is for trying Sunbol out, not for production use. It runs on a shared free machine, so each visitor gets a few tries a minute and uploads are capped at 25 MB. Voices you hear here are AI-generated. See the privacy note at the bottom of the demo page.

## How this Space is built

- `tools/build_space.sh` (in the main repository) builds a fresh Sunbol wheel, copies it into `vendor/`, writes its sha256 to `vendor/sunbol.txt`, copies the JavaScript client into `static/vendor/`, copies `space-config.json` into `static/`, and puts NOTICE, MODEL_LICENSES.md and the licence checks into `legal/`.
- `space-config.json` is the one place that says what the demo offers (today: English, light voice). `start.sh` downloads exactly those models, and the page shows exactly those choices.
- The `Dockerfile` checks the wheel against its sha256 before installing it. The image leaves out PyAV and ffmpeg: the page turns every recording and upload into WAV in the browser. A build guard stops the build if a GPL component would be added, and the image carries NOTICE, MODEL_LICENSES.md and the licence texts of the LGPL libraries it includes.
- `start.sh` starts the Sunbol server on loopback with a fresh key and puts `proxy.py` in front of it. Development model mirrors are never switched on here.

Sunbol is built on AI4Bharat's IndicConformer and Indic Parler-TTS models; this English demo uses Whisper and Kokoro. Sunbol is not affiliated with AI4Bharat, OpenAI or Hugging Face. See `MODEL_LICENSES.md` in the main repository for every model and dataset licence.
