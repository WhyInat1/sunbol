# Governance

Sunbol's code is MIT-licensed, so every released version stays free to use, change and share.

## Who decides

Sunbol is led by its maintainer, Why Inat (GitHub: WhyInat1), who makes the final call on what goes into a release. As more people contribute regularly, maintainers are added from among them.

## How changes get in

- Every change goes through a pull request and its tests.
- A change that touches accuracy, privacy or licences needs evidence in the pull request: test results, the licence of anything new, and what was not checked.
- Pass bars for a test are written down before the test is run, and tuning data is kept apart from test data.
- Nothing claims more than the code does. If the README, the language table or the demo would say something new, the pull request updates them together.

## Licences

Code is MIT. A new Python or JavaScript dependency must have a permissive licence (MIT, BSD, Apache-2.0, ISC, PSF, Zlib, MPL-2.0 for unmodified use) or be named in the licence gate's exception list with a reason (today: packages that bundle LGPL libraries, used unmodified). GPL and AGPL packages are not added. Some binary wheels bundle native libraries under the LGPL or GPL (for example PyAV, which faster-whisper requires); MODEL_LICENSES.md lists them. Sunbol's own images (the demo Space and the Docker image) add no GPL component apart from GCC runtime libraries (libgfortran in numpy, libgomp in ctranslate2), which those packages bundle under the GCC Runtime Library Exception; that exception lets programs use them without the GPL applying to those programs. The images leave out PyAV and ffmpeg, and carry the licence texts of the LGPL and GCC runtime libraries they include. Models must allow commercial use and redistribution (MIT, Apache-2.0, BSD, CC0, CC BY). Evaluation data may also be CC BY-SA; it is used only to compute scores, and no audio or transcript is redistributed. Non-commercial (NC) licences are never used. `tools/licence_gate.py` checks installed packages and the native libraries bundled in their wheels; in `--image` mode it fails on any GPL library that does not carry the GCC Runtime Library Exception, and on any library it does not know.

## Contact

Questions and ideas: open an issue at https://github.com/WhyInat1/sunbol/issues. Anything private (a security problem, a conduct report, or a concern about your data): use the private reporting form at https://github.com/WhyInat1/sunbol/security/advisories/new (the "Report a vulnerability" button on the Security tab). Only you and the maintainers can read it. Sunbol has no contact email address.
