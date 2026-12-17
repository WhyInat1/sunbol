# Sunbol

**Listen. Speak. 22 Indian languages and English, on your own computer, with no account. Open source (MIT).**

Sunbol is a free, open-source speech engine for Indian languages that you run yourself, as a Python library or a small server. It turns speech into text in 22 Indian languages and English (13 Indian languages measured so far: see the table), reads text aloud in English, with an experimental Hindi voice, writes Hinglish the way people type it in chat (experimental), and reads rupee amounts in lakh and crore. It runs on an ordinary CPU with no account and no cloud API key, and it speaks the same API as OpenAI's speech endpoints, so existing OpenAI code works by changing `base_url`. It is built on AI4Bharat's IndicConformer and Indic Parler-TTS models. MIT licensed: anyone can use it, build on it, ship it. This is an alpha: read the Status note below before you install.

**One hour of Hindi audio becomes text in about 6 minutes on a 2-core CPU, with no per-minute fee** (measured: RTF 0.106, [reports/BENCHMARK.md](https://github.com/WhyInat1/sunbol/blob/main/reports/BENCHMARK.md); this needs the Indian-language models, see Status).

## Status

Sunbol 0.1.0a1 is an alpha. Three things to know before you install (the full list is under [Known limits](#known-limits)):

- **A plain install transcribes English and all 22 Indian languages (13 measured so far).** The Indian-language model (about 2.5 GB) downloads on first use from Sunbol's own copy of AI4Bharat's IndicConformer, so no Hugging Face login is needed; every file is checked against its SHA-256 before use. The light voices are English and Hindi.
- **Text to speech in a plain install: English and Hindi.** These are the light voices (Kokoro); the Hindi one is experimental. The studio voice for the other Indian languages (AI4Bharat's Indic Parler-TTS) is in the code but has no install command in this version: its model is gated by AI4Bharat (it needs a Hugging Face login and accepting their terms), and the extra software it needs is not packaged yet. It is for development only.
- **Numbers are first measurements.** Every figure in the language table says which test it comes from.

## Quickstart

```sh
pip install "sunbol[whisper]"
sunbol transcribe call.mp3
```

Nothing to install outside pip: no separate ffmpeg, no PyTorch, no GPU driver. The first run downloads the models it needs once and shows its progress (the English model is about 1.6 GB, the Indian-language model about 2.5 GB). To fetch a language's models ahead of time and then work with no internet, run `sunbol download` with the language code, for example `sunbol download en` or `sunbol download hi`. After that, local audio never leaves your computer: an automated test on Linux watches every connection the process tries to open and expects none.

From Python:

```python
import sunbol

r = sunbol.transcribe("call.mp3", language="kn")  # Kannada; the Indian-language model downloads on first use
print(r.text)
print(r["language_confidence"])  # how sure Sunbol is about the language
for w in r.warnings:             # named warnings, for example no_speech
    print(w["code"], w["message"])
```

Leave out `language=` and Sunbol detects it. Results work both as attributes and as a dictionary.

Hinglish comes out the way people type it in chat (experimental):

```python
r = sunbol.transcribe("voice-note.ogg")                   # Hindi mixed with English is detected on its own
r = sunbol.transcribe("voice-note.ogg", script="roman")   # always Roman letters
r = sunbol.transcribe("voice-note.ogg", script="native")  # always the language's own script (Devanagari for Hindi)
```

Kannada and Tamil mixed with English (Kanglish, Tanglish) are a preview and off by default: use `sunbol.Transcriber(codemix_preview=True)` and call its `transcribe`. See the FAQ for what we measured.

Word times are off by default. Pass `timestamps=True` to get `words` (each word with its start and end time). With timestamps off, `r.words` is `None` in Python, and the server leaves out the `words` field. Word times are approximate. For Indian languages the first word after a pause can be marked up to about 1.2 seconds early. Word times are repeatable: in our release test, 50 of 50 recordings (25 English, 25 Hindi) gave exactly the same words and times when transcribed a second time.

Two warnings to know about:

- `unsure_output_dropped`: some stretches of output were left out because the engine judged them unlikely to be real speech. In very noisy or very fast audio this can remove real words.
- If the Silero voice-activity model is missing or cannot be loaded, Sunbol uses a simpler energy detector and adds the warning `vad_fallback`. Results can differ, especially word times. Run `sunbol download` with your language code (for example `sunbol download hi`) to restore it.

Read text aloud:

```sh
sunbol speak "₹2,50,000 paid" -l hi -o paid.wav
```

That reads the amount as "two lakh fifty thousand rupees", in Hindi (the Hindi voice is experimental).

## Run it as a server

```sh
pip install "sunbol[server,whisper]"
sunbol serve
```

`sunbol serve` listens on `127.0.0.1:8000` and prints a local key. Point the official OpenAI client at it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="the key sunbol serve printed")

with open("call.mp3", "rb") as f:
    t = client.audio.transcriptions.create(model="sunbol", file=f, language="en")  # or any Indian language code, for example "hi"
print(t.text)

speech = client.audio.speech.create(
    model="sunbol", voice="auto", input="नमस्ते", response_format="wav",
    extra_body={"language": "hi"},
)
speech.write_to_file("namaste.wav")
```

To get word times from the server, ask for `response_format="verbose_json"` with `timestamp_granularities=["word"]`.

The OpenAI JavaScript client works the same way. There is also a small typed JavaScript client of our own in [js/](https://github.com/WhyInat1/sunbol/blob/main/js/README.md).

Docker: see [docker/Dockerfile](https://github.com/WhyInat1/sunbol/blob/main/docker/Dockerfile). The Docker image reads WAV, MP3, FLAC and OGG/Opus. Convert M4A/AAC or WebM first, or run Sunbol with pip (`sunbol[whisper]`), which reads them. For this alpha the recipe was checked without Docker (the same install steps in a Python virtual environment), so please tell us if the build fails.

## Languages

The language table ([reports/BENCHMARK.md](https://github.com/WhyInat1/sunbol/blob/main/reports/BENCHMARK.md)) lists every language with its quality tier, its error rates, the public test it was measured on, and which voices it has. Languages without a test yet are marked "Not measured". The table is generated from one data file by `tools/make_matrix.py`, so this table, its web-page copy (`docs/languages.html`) and the demo's language page always agree.

## Cost and where it runs

| | Sunbol |
|---|---|
| Price | Free, MIT licence |
| Per-minute fee | None |
| Account / cloud API key | None (`sunbol serve` makes a local key) |
| Where it runs | Your own computer or server, on an ordinary CPU |
| Internet | Only to download each model once |
| GPU | Not needed. |

## FAQ

**Does my audio leave my computer?** Sunbol itself sends no audio, text or usage data anywhere. It goes online only when you download a model. After that, transcribing a local file or making speech opens no network connections: an automated test on Linux watches every connection the process tries to open and expects none. One library Sunbol uses, onnxruntime, has built-in usage telemetry; Sunbol switches it off by setting `ORT_DISABLE_TELEMETRY=1` when it loads. If your own program imports onnxruntime before Sunbol, set that variable in the environment first (Sunbol warns you if it finds onnxruntime already loaded without it). Other software on your computer, and packages you add, are outside this promise.

**Do I need a GPU?** No. Speech-to-text for Indian languages runs well on a CPU (English, which uses Whisper, is about 8 times slower than Hindi on 2 cores; see Known limits). The English light voice needs about 1.06 seconds of work per second of speech on 2 CPU cores in our round-trip test, close to real time, with no GPU. The studio voice (development only in this version) is slow on a CPU.

**Can I use it in a commercial product?** Sunbol's code is MIT. Each model has its own licence, and every one of them allows commercial use; MODEL_LICENSES.md lists them, with provenance notes we are still checking. Read those licences yourself: this README is not legal advice.

**What does it do with Hinglish?** Hindi mixed with English is detected and written in Roman letters, the way people type it in chat. This is experimental: in earlier testing it caught about a quarter to a half of mixed sentences, and in a text-only check on 2,359 formal, news-style Hindi sentences, about 5 in 100 would have been written in Roman letters by mistake. Pass `script="native"` to always get Devanagari, or `script="roman"` to always get Roman letters. Kanglish and Tanglish are a preview behind `sunbol.Transcriber(codemix_preview=True)`.

**Does it handle sped-up audio?** Yes, when you tell it the factor: `speed=2` for a recording saved at 2x (1 to 10 accepted). Sunbol does not work out the factor by itself in this version. We measured it on 60 clips in 6 Indian languages, with the language set. WER counts wrong, missing and extra words per 100 words spoken; at normal speed it was 17:

- Sped up by plain resampling (the pitch goes up, like a fast-forwarded tape): WER 21 at 2x, 21 at 4x, 24 at 5x, 25 at 6x, 32 at 8x and 38 at 10x. Few words go missing; above 6x more of them are misheard.
- Sped up with the pitch kept (the "2x" button in most players): WER 27 at 2x, 53 at 3x, 91 at 4x and 99 to 100 from 5x up, where most clips come back with no text at all. Use it only up to about 2x.

**What if something goes wrong?** Sunbol says so. Every failure ends in a named error or a named warning, never silently empty text.

**How much memory does it need?** In our speed test on a 2-core machine, with the language set, the process used at most about 2.9 GB of memory for Hindi and 2.6 GB for English.

## Known limits

- On noise with nobody talking, Sunbol can sometimes write words nobody said. In our tests this happened on 2 of 62 recordings with no speech. On a train-station recording it wrote 2 Hindi words with the language set to Hindi, and 6 English words with automatic language detection. On a recording of running water it wrote "Thank you." or "You" with automatic language detection only. With automatic language detection, the words written on noise can change from one run to the next.
- Background speech is written down too: Sunbol does not pick out only the main speaker. In testing at 20 dB, about 0.3 words were written per 3 seconds of audio where only a TV was talking (45 words in 130 three-second stretches), and fewer than 0.1 where only a nearby person was talking (4 words in 130). Sunbol's "no made-up words" test therefore covers noise without speech (cafe, street, station, fan), not other people talking.
- When Sunbol judges that a stretch of audio is unlikely to be real speech, it leaves it out and adds the warning `unsure_output_dropped`. In very noisy or very fast speech this can remove real words. In our tests it happened on 30 of 1,820 noisy recordings and 18 of 540 sped-up ones, and on none of our clean recordings. In 33 of those 48, nothing was left.
- Word times are approximate. For Indian languages they come in steps of 0.08 seconds, and the first word after a pause is often marked too early: typically by about 0.2 seconds, and by up to about 1.2 seconds in our tests. Use them to find your place in a recording, not to cut audio at exact word edges.
- If the Silero voice-activity model is missing or cannot be loaded, Sunbol uses a simpler energy detector and adds the warning `vad_fallback`. Results can differ, especially word times. Run `sunbol download` with your language code (for example `sunbol download hi`) to restore it.
- TV or music in the background, and a person talking nearby, cut accuracy the most (WER, the word error rate, counts wrong, missing and extra words per 100 words spoken): +6.4 and +4.0 WER points at 20 dB, against a goal of 3, and much more when they are louder. Cafe, street, station and fan noise cost less than 1 point at 20 dB.
- When you pass a speed with `speed_kind="auto"`, a high-pitched (cartoon-like) voice can be mistaken for sped-up audio (10 of 11 tries on 7 recordings at 2.5x to 4x, in earlier testing). Use `speed_kind="resampled"` for such audio.
- English (Whisper) is about 8 times slower than Hindi on 2 cores: 0.808 seconds of work per second of audio in our speed test (about 48 minutes per hour of audio), with the language set and word times off. Short clips are slowest: each call costs about 6 seconds of work, even for a clip of a few seconds.
- When Sunbol writes Hindi in Roman letters (Hinglish), it is much slower: in our speed test, the one such clip (about 18 seconds of audio) took about 9 seconds, against under 2 seconds (0.6 to 1.8) for each of the other 24.
- The Hindi light voice is labelled experimental in this version. After we fixed one cause in the Hindi pronunciation rules, Sunbol read its own Hindi speech back with about 2 of every 100 letters wrong, on a new set of 100 sentences (English: fewer than 1 in 100). We will review the label in the next version.
- Kanglish and Tanglish (Kannada or Tamil mixed with English) are a preview and are off by default.
- 8 of the 22 Indian languages are not measured yet.
- Sindhi comes out in a different script from the one Sindhi readers expect (experimental).
- Urdu: spoken Urdu and Hindi sound almost the same, so when Sunbol detects the language by itself it usually answers Hindi and writes in Devanagari. For Urdu script, pass `language="ur"`.
- Numbers (including rupee amounts in lakh and crore) and dates are read as words in English, Hindi, Marathi, Kannada, Tamil, Telugu and Malayalam. Other languages keep the digits, with the warning `number_words_unavailable`. Number reading has not been checked by native speakers yet, and Telugu had mistakes in earlier testing.
- The studio voice is for development only in this version, and it is slow on a CPU.

## Your audio, your text, your responsibility

Sunbol claims no rights in your transcripts or in the audio it makes. You need the right to use the audio and text you give it: get consent before you record or transcribe other people, and follow the privacy and call-recording laws where you are.

## Responsible use

Audio made by Sunbol's text to speech is AI-generated, and Sunbol marks every file it makes: the WAV file's metadata says "AI-generated synthetic speech (Sunbol)", `sunbol serve` sends the header `X-Sunbol-Synthetic: true`, and Python and JavaScript speech results have `synthetic` set to true. Do not remove the mark. If you publish Sunbol-made speech that could be mistaken for a real person, say it is AI-generated. Do not use Sunbol to imitate a real person's voice without their permission, to deceive people, or for fraud. Sunbol has no voice cloning.

## Credits and licence

Sunbol's code is MIT licensed ([LICENSE](https://github.com/WhyInat1/sunbol/blob/main/LICENSE)). Sunbol builds on AI4Bharat's IndicConformer, Indic Parler-TTS and IndicXlit, on Kokoro, Whisper and Silero VAD; see [MODEL_LICENSES.md](https://github.com/WhyInat1/sunbol/blob/main/MODEL_LICENSES.md) and [NOTICE](https://github.com/WhyInat1/sunbol/blob/main/NOTICE) for every model and dataset and its licence.

Sunbol is an independent project. It is not affiliated with or endorsed by AI4Bharat, OpenAI or Hugging Face; their names are used only to say which models and APIs Sunbol works with.

Contributing: [CONTRIBUTING.md](https://github.com/WhyInat1/sunbol/blob/main/CONTRIBUTING.md). Security: [SECURITY.md](https://github.com/WhyInat1/sunbol/blob/main/SECURITY.md). How it works: [docs/how-it-works.md](https://github.com/WhyInat1/sunbol/blob/main/docs/how-it-works.md).
