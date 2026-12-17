# Releasing Sunbol

Only the maintainer publishes. Nothing here is run by automation without the maintainer.

## 1. Fill the placeholders

Replace every release placeholder with the real address once the accounts exist (GitHub organisation `<org>`, PyPI and npm names `sunbol`, Hugging Face Space `<org>/sunbol`):

- `pyproject.toml`: the `TODO-maintainer-org` URLs
- `js/package.json`: `repository`, `homepage`, `bugs`
- The contact token `{{CONTACT}}` in SECURITY.md, GOVERNANCE.md, CODE_OF_CONDUCT.md, `space/static/index.html` and `docs/consent-template.md`: replace it with the project contact address everywhere
- `tools/languages_data.json`: `repo_url` (then run `python3 tools/make_matrix.py`; this updates `docs/languages.html` and `space/static/languages.html`)
- `space/static/index.html`: the "Source code" link
- README links that PyPI shows: make them absolute (`https://github.com/<org>/sunbol/blob/main/...`)

## 2. Refresh the numbers

- A maintainer re-measures every figure marked `to re-measure` in `tools/languages_data.json` and changes its status to `measured YYYY-MM-DD`.
- Run `python3 tools/make_matrix.py`.
- Check the Hindi speed line in the README against `reports/BENCHMARK.md`.

## 3. Credits

- Run `python3 eval/fetch_noise.py` (if the noise set changed) and `python3 tools/fill_notice.py`, so NOTICE credits every FSD50K CC BY clip with its exact licence.
- Funding: there is no `funding.json` until a real funding channel exists. If one is added, it needs at least one entry in `channels` and in `plans` (a test checks this).

## 4. Checks (all must pass)

Before these checks, run `export SUNBOL_PRIVATE_WORDS_FILE=<path>`, where `<path>` is your private word list (one word or address per line), kept outside the repository. The release check fails without it, and it never prints the words.

```sh
SUNBOL_RELEASE=1 python3 -m pytest tests/test_governance.py   # no placeholders or {{CONTACT}}, no "to re-measure", NOTICE filled
python3 -m pytest
python3 tools/licence_gate.py
(cd js && npm ci --ignore-scripts && npm test && npm run check-pack)
tools/build_space.sh
```

## 5. Image checklist (before any image is published)

No Sunbol image is pushed to a registry in v0.1. Before one ever is, all of these must hold:

- 0.1.0a1 status: neither image has been built with Docker by the project yet. The checks below ran in a Python 3.13 virtual environment installed with the Dockerfile's commands (the images use Python 3.12). The first real build is the demo Space build on Hugging Face: create the Space as private, confirm in its build log that `tools/image_guard.sh` and `python tools/licence_gate.py --image` passed and that SOURCES.md matches the wheels in the image, run the smoke test, and only then make the Space public.
- The image guard (`tools/image_guard.sh`) passes in the build: no PyAV, no ffmpeg program, no FFmpeg, x264 or x265 library.
- `python tools/licence_gate.py --image` passes inside the image.
- `/usr/share/doc/sunbol/` holds NOTICE and MODEL_LICENSES.md, and `/usr/share/licenses/sunbol-thirdparty/` holds the LGPL, GPL-3.0 and GCC Runtime Library Exception texts and SOURCES.md.
- The versions in `licenses/sunbol-thirdparty/SOURCES.md` match the soundfile wheel in the image.
- The maintainer has signed off the push.

Export control: Sunbol contains no non-standard cryptography; it is published open source.

## 6. Publish (maintainer only)

Make the public commit with `git commit-tree -F <message file>`, author and committer `Why Inat <21307839+WhyInat1@users.noreply.github.com>`. Then `git log -1 --format=%B` and the published tree must give 0 hits for `grep -i -E 'cl[a]ude|anthr[o]pic|co-auth[o]red-by|generated w[i]th|c2[p]a|ca[b]x'` (the speech label "AI-generated" is expected and allowed).

1. Tag `v0.1.0a1` on `main`.
2. Upload the wheel and sdist to PyPI.
3. `cd js && npm publish` (the `prepack` script builds and runs `check-pack`).
4. Upload the `space/` folder, including `vendor/` from step 4, to the Space `<org>/sunbol`. (Create it private first; see the image checklist.)
5. Docker: publish the `docker/Dockerfile` recipe only. An image goes to `ghcr.io/<org>/sunbol` only after the image checklist above passes.
