# Changes

## 0.1.0a1 (alpha, not released yet)

The first release. Sunbol turns speech into text in 22 Indian languages and English (13 Indian languages measured so far), reads text aloud, and runs on your own computer with no account and no cloud API key.

### What it does

- **Speech to text.** Silero VAD finds the speech; AI4Bharat's IndicConformer (600M, ONNX on CPU) writes it down for Indian languages, and Whisper does English (the `[whisper]` extra). Sunbol detects the language and says how sure it is (`language_confidence`), or you pin it with `language=`.
- **Hinglish in Roman letters** (experimental). Hindi mixed with English is detected and written the way people type it in chat: Sunbol's spelling rules, checked word by word by AI4Bharat's IndicXlit. `script="native"` forces Devanagari. If the transliterator is missing, the warning `xlit_unavailable` says so. Kanglish and Tanglish are built but off by default (preview).
- **Text to speech.** Light voices that run on any CPU: Kokoro for English and an experimental Hindi voice. The studio voice (AI4Bharat's Indic Parler-TTS, for Indian languages and English) is in the code for development and testing only; it has no install command in this version.
- **Indian text reading.** Rupee amounts in lakh and crore, dates and OTPs.
- **Speed.** If you know a recording was sped up, pass the factor (`speed=2`, from 1 to 10) and how it was sped up (`speed_kind`). Without it, speed is off. Asking Sunbol to find the speed by itself is not in this version and is refused with a clear error before any audio is read. Measured on 60 clips in 6 Indian languages with the language set (WER 17 at normal speed): audio sped up by resampling (pitch goes up) gave WER 21 at 2x, 21 at 4x, 24 at 5x, 25 at 6x, 32 at 8x and 38 at 10x; audio sped up with the pitch kept gave 27 at 2x, 53 at 3x and 91 to 100 from 4x up, so use it only up to about 2x.
- **Server.** `sunbol serve` speaks the OpenAI audio API (`/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/models`, `/health`). It listens on 127.0.0.1, makes a local key, limits uploads to 25 MB and audio to 180 minutes.
- **JavaScript client** (`js/`): a typed client for the server, with typed errors, for browsers and Node 18+.
- **Demo Space** (`space/`): record or upload audio to get text, or type to hear it. English only for now; Indian languages work when you run Sunbol on your own computer.
- **Language table** generated from one data file into the docs, the demo and `reports/BENCHMARK.md`.
- **AI-generated speech is marked.** Every WAV file Sunbol makes says "AI-generated synthetic speech (Sunbol)" in its metadata, `sunbol serve` sends `X-Sunbol-Synthetic: true`, and Python and JavaScript speech results have `synthetic` set to true. The demo labels its voice "AI-generated voice".
- **Privacy.** Sunbol sends no audio, text or usage data anywhere, and switches off onnxruntime's built-in usage telemetry (`ORT_DISABLE_TELEMETRY=1`) when it loads. Once the models are downloaded, transcribing local audio or making speech opens no network connections (checked on Linux).
- **Images add no GPL component** (apart from GCC runtime libraries under the GCC Runtime Library Exception, which numpy and ctranslate2 bundle). The demo Space and the Docker image leave out PyAV and ffmpeg, check this when they are built, and carry NOTICE, MODEL_LICENSES.md and the licence texts of the LGPL and GCC runtime libraries they include. The Docker image reads WAV, MP3, FLAC and OGG/Opus; pip installs with `[whisper]` also read M4A/AAC and WebM.
- **Errors.** Every failure ends in a named error or a named warning.

### Known limits

Released under the owner's written risk acceptance of 2026-12-10, 01:27 IST. Failed release checks: B4.1a (pinned and automatic), B4.1b (automatic), B4.2-N (station, 10 dB).

- The Indian-language model (about 2.5 GB) is downloaded from Sunbol's own byte-identical copy of AI4Bharat's IndicConformer ONNX files, pinned by SHA-256; the release measurements were made on the same files. The studio voice (Indic Parler-TTS) still loads only with `SUNBOL_ALLOW_DEV_MIRRORS=1`, which is for development and testing.
- On noise with nobody talking, Sunbol can sometimes write words nobody said. In our tests this happened on 2 of 62 recordings with no speech. On a train-station recording it wrote 2 Hindi words with the language set to Hindi, and 6 English words with automatic language detection. On a recording of running water it wrote "Thank you." or "You" with automatic language detection only. With automatic language detection, the words written on noise can change from one run to the next.
- Background speech is written down too: Sunbol does not pick out only the main speaker.
- When Sunbol judges that a stretch of audio is unlikely to be real speech, it leaves it out and adds the warning `unsure_output_dropped`. In very noisy or very fast speech this can remove real words. In our tests it happened on 30 of 1,820 noisy recordings and 18 of 540 sped-up ones, and on none of our clean recordings. In 33 of those 48, nothing was left.
- Word times are approximate. For Indian languages they come in steps of 0.08 seconds, and the first word after a pause is often marked too early: typically by about 0.2 seconds, and by up to about 1.2 seconds in our tests. Use them to find your place in a recording, not to cut audio at exact word edges.
- If the Silero voice-activity model is missing or cannot be loaded, Sunbol uses a simpler energy detector and adds the warning `vad_fallback`. Results can differ, especially word times. Run `sunbol download` with your language code (for example `sunbol download hi`) to restore it.
- TV or music and a nearby talker cut accuracy the most (+6.4 and +4.0 WER points at 20 dB, against a goal of 3; much more when louder). Cafe, street, station and fan noise cost less than 1 point at 20 dB.
- When you pass a speed with `speed_kind="auto"`, a high-pitched (cartoon-like) voice can be mistaken for sped-up audio (10 of 11 tries on 7 recordings at 2.5x to 4x, in earlier testing). Use `speed_kind="resampled"` for such audio.
- English (Whisper) is about 8 times slower than Hindi on 2 cores: 0.808 seconds of work per second of audio in our speed test (about 48 minutes per hour of audio), with the language set and word times off. Short clips are slowest: each call costs about 6 seconds of work, even for a clip of a few seconds.
- When Sunbol writes Hindi in Roman letters (Hinglish), it is much slower: in our speed test, the one such clip (about 18 seconds of audio) took about 9 seconds, against under 2 seconds (0.6 to 1.8) for each of the other 24.
- The Hindi light voice is labelled experimental in this version. After we fixed one cause in the Hindi pronunciation rules, Sunbol read its own Hindi speech back with about 2 of every 100 letters wrong, on a new set of 100 sentences (English: fewer than 1 in 100). We will review the label in the next version.
- Kanglish and Tanglish are a preview and off by default.
- 8 of the 22 Indian languages are not measured yet.
- Sindhi comes out in a different script from the one Sindhi readers expect (experimental).
- Urdu: spoken Urdu and Hindi sound almost the same, so when Sunbol detects the language by itself it usually answers Hindi and writes in Devanagari. For Urdu script, pass `language="ur"`.
- The studio voice is for development only in this version, and it is slow on a CPU.
- Numbers (including rupee amounts in lakh and crore) and dates are read as words in English, Hindi, Marathi, Kannada, Tamil, Telugu and Malayalam. Other languages keep the digits, with the warning `number_words_unavailable`. Number reading has not been checked by native speakers yet, and Telugu had mistakes in earlier testing.
- The Docker recipe (`docker/Dockerfile`) and the demo Space image were not built with Docker for this alpha. Their install steps, image guard and licence check were run in a Python 3.13 virtual environment instead (the images use Python 3.12). If a build fails, please open an issue.

### Planned for 0.1.1

Plans, not promises; each lands only when it is measured.

- Audio sped up with the pitch kept: usable today only up to about 2x. A better slow-down step, measured on the same 60 clips.
- Hinglish: catch more of the mixed sentences (about a quarter to a half today), with a measured test set of everyday mixed speech.
- Working out by itself how much a recording was sped up, so `speed=` is not needed, without mistaking a high-pitched voice for sped-up audio.
