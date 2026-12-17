# How Sunbol works

This page explains, in plain words, what happens to your audio and text.

## Speech to text

1. **Read the audio.** Sunbol opens the file (WAV, MP3, FLAC, OGG and others), mixes it down to one channel and converts it to 16,000 samples a second, which is what the speech models expect.
2. **Find the speech.** A small model called Silero VAD marks where someone is speaking. Silence and pure noise are skipped, but not perfectly. In our tests on 62 recordings with no speech, Sunbol wrote words on 2 with automatic language detection, and on 1 with the language set. See [Known limits](../README.md#known-limits). If Sunbol finds no speech at all, you get empty text and the warning `no_speech`.
3. **Pick the language.** If you did not pin one with `language=`, Sunbol listens to the speech and picks the most likely language, and reports how sure it is as `language_confidence` (0 to 1).
4. **Write it down.** For Indian languages, AI4Bharat's IndicConformer model turns speech into text. It runs as an ONNX model on an ordinary CPU. English goes to Whisper (the `[whisper]` extra).
5. **Tidy the text.** Hindi mixed with English (Hinglish) is written in Roman letters, the way people type it in chat. Sunbol's own spelling rules give the chat-style spelling, and AI4Bharat's IndicXlit model checks each word and replaces the spelling when it finds it clearly wrong. Pass `script="native"` to keep Devanagari.
6. **Report what happened.** The result carries the text, the language, timings for each part, and a list of named warnings. A failure is always a named error, for example `MODEL_UNAVAILABLE` when a model is not installed.

Long recordings are cut at pauses and processed piece by piece, so a two-hour file works without running out of memory, and nothing is cut off silently.

### Sped-up recordings

If a recording was saved faster than real speech (for example a voice note played at 2x), tell Sunbol the factor with `speed=2`. It slows the audio back down before writing it down. Sunbol does not guess the speed by itself in this version. In our tests, audio sped up by resampling (the pitch goes up) stayed within about 7 WER points of normal speed up to 6x, and more words were misheard at 8x and 10x; audio sped up with the pitch kept was handled up to about 2x, and above that words go missing. The measured numbers are in the README FAQ.

## Text to speech

1. **Read the text the Indian way.** Rupee amounts are read in lakh and crore (₹2,50,000 becomes "two lakh fifty thousand rupees"), and dates and OTPs are read the way people say them.
2. **Speak it.** Kokoro gives an English voice and an experimental Hindi voice that run on an ordinary CPU. The studio voice (AI4Bharat's Indic Parler-TTS) sounds the most natural and covers most Indian languages, but it is slow on a CPU, and in this version it is for development only.

### Every voice file is marked as AI-generated

Speech from Sunbol is AI-generated, and every WAV file it makes says so in its metadata (a RIFF `LIST`/`INFO` chunk with "AI-generated synthetic speech (Sunbol)"). `sunbol serve` also sends the header `X-Sunbol-Synthetic: true`, and Python and JavaScript speech results have `synthetic` set to true. To check a file:

```python
from sunbol.audio import read_wav_info

with open("paid.wav", "rb") as f:
    print(read_wav_info(f.read()))  # {'ISFT': 'Sunbol 0.1.0a1', 'ICMT': 'AI-generated synthetic speech (Sunbol)'}
```

Metadata can be stripped by other tools, so please keep the mark when you pass files on. An inaudible watermark is planned for a later version.

### How voices are rated

We check a voice with a round trip: Sunbol speaks a sentence, then its own speech-to-text engine listens to that audio and writes it down, and we compare what came back with what we typed. If many words come back wrong, the voice is hard to understand. This catches wrong or missing words; it does not measure how natural or pleasant the voice sounds.

## The server

`sunbol serve` puts the same engine behind the OpenAI audio API, so code written for OpenAI works by changing `base_url`. It listens only on your own computer (127.0.0.1) and makes a local key, so other programs on your network cannot use it.

## Privacy

Sunbol itself sends no audio, text or usage data anywhere, and does not log your text. It goes online only when you download a model. After that, transcribing a local file or making speech opens no network connections: an automated test on Linux watches every connection the process tries to open and expects none.

One library Sunbol uses, onnxruntime, has built-in usage telemetry from Microsoft. Calling its `disable_telemetry_events()` function is not enough on Linux; only the environment variable `ORT_DISABLE_TELEMETRY=1`, set before onnxruntime loads, switches it off. Sunbol sets that variable when it is imported (and still calls the function, which covers Windows). If your own program imports onnxruntime before Sunbol, set the variable in the environment first; Sunbol warns you if it finds onnxruntime already loaded without it. Sunbol's Docker image and demo Space set it for every process.
