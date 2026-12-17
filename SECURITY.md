# Security

## Reporting a problem

Please report security problems privately, using GitHub's "Report a vulnerability" button on the Security tab of this repository (https://github.com/WhyInat1/sunbol/security/advisories/new). Do not open a public issue. We reply within 7 days, aim to release a fix within 90 days, and agree a disclosure date with you. Once a fix is out we credit you in CHANGES.md and the GitHub advisory unless you would rather not be named, and we request a CVE when one is warranted.

We will not take legal action against good-faith research that respects users' privacy, avoids harm to the demo Space and other users, and gives us reasonable time to fix the problem before telling others.

## Supported versions

Sunbol is in alpha. Only the latest release gets security fixes.

## What Sunbol does to stay safe

- Local by default. `sunbol serve` listens on 127.0.0.1 only, makes a random local key on start, and compares keys in constant time. A server with no key may listen only on loopback.
- Limits. Uploads over 25 MB and audio over 180 minutes are refused with a named error.
- No telemetry. Sunbol sends nothing about you or your audio anywhere, and switches off onnxruntime's built-in usage telemetry (`ORT_DISABLE_TELEMETRY=1`) when it loads. After the one-time model download, transcribing a local file or making speech opens no network connections; an automated test checks this on Linux.
- Models are checked. Model files are pinned by sha256 and a mismatch is a hard error. Sunbol never runs code shipped inside a model download.
- The demo Space keeps the server key on the server, caps uploads at 25 MB, limits requests per visitor (it keeps a scrambled form of each visitor's IP address in memory for about a minute for this, and uses only the address Hugging Face's proxy reports, not one a visitor can set), sends a strict Content-Security-Policy, and does not store or log audio or text. Hugging Face, which hosts the Space, keeps its own logs.

## Out of scope

Running `sunbol serve` on a public address without a key, or behind a proxy that removes the key check, is not supported.
