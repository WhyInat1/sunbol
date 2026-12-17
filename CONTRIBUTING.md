# Contributing

Thanks for helping. Sunbol is small on purpose: one engine, a library, a CLI, a server, a JavaScript client and a demo.

## Set up

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[server,whisper]" pytest
pytest                      # tests that need models skip themselves when the models are absent
cd js && npm ci --ignore-scripts && npm test
```

## Ground rules

- **Licences.** See GOVERNANCE.md, Licences. Run `python tools/licence_gate.py` after adding a dependency, and add the item to MODEL_LICENSES.md (and NOTICE if it needs credit).
- **No recordings of people in git**, and no audio in the wheel. The only audio file in git, `tests/fixtures/t3_hi_sentence_741a738.wav`, is Sunbol's own synthetic speech, pinned for a timing test. Evaluation manifests record a URL and a sha256 for each file instead.
- **Measure honestly.** Write the pass bar down before you run a test, keep tuning data apart from test data, and report what you did not test.
- **Language quality** lives in one place: `tools/languages_data.json`. Change the numbers there and run `python tools/make_matrix.py`; never edit the generated pages or `reports/BENCHMARK.md` by hand.
- **Errors are named.** A new failure ends in a `SunbolError` subclass or a named warning, never silent empty output.
- **Plain words** in anything users read. `tests/test_governance.py` checks the public files for claims Sunbol cannot back up.

## The studio voice

The studio voice (AI4Bharat's Indic Parler-TTS) is in the code for development and testing only, and has no install command in this version. Its model is gated, so it loads only with `SUNBOL_ALLOW_DEV_MIRRORS=1`. The software it needs (PyTorch, parler-tts 0.2.3, which pins transformers 4.46.1, and sentencepiece) is not packaged with Sunbol: no extra installs it, because parler-tts pulls in further packages that have not been reviewed for users. Sunbol runs the voice in a separate worker process, using the Python named by `SUNBOL_TTS_PYTHON`. The light voices (Kokoro: English and an experimental Hindi voice) need no extra; they run on onnxruntime.

## Sign your work (DCO)

Every commit must be signed off: `git commit -s`. This adds "Signed-off-by: Your Name <email>" and means you agree to the Developer Certificate of Origin 1.1 (https://developercertificate.org/): you wrote the change, or have the right to submit it, under Sunbol's MIT licence. Code written with AI tools is welcome if you have reviewed it, understand it, and can sign off on it.

## Data you share

Do not attach recordings of other people's voices, or personal information, to issues or pull requests without their consent. Never add audio or dataset transcripts to the repository; record a URL and sha256 instead.

## Pull requests

Keep them small and focused. Say what changed, how you tested it, and what you could not test (for example, a language without a test set, or a real phone).
