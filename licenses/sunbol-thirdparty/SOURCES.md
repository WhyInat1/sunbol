# Third-party native libraries in Sunbol's images

Sunbol's demo Space image and the image built from `docker/Dockerfile` include
the native libraries below, bundled inside the `soundfile` 0.14.0, `numpy` and `ctranslate2` wheels
(Linux x86_64; the soundfile ones as `_soundfile_data/libsndfile_x86_64.so`).
Sunbol uses them unmodified. The images do not include PyAV or any ffmpeg program.

The licence texts are in this folder: `LGPL-2.1.txt` (GNU Lesser General Public
License 2.1), `LGPL-2.0.txt` (GNU Library General Public License 2.0) and
`GPL-3.0.txt` (GNU General Public License 3), copied from Debian's
`/usr/share/common-licenses` when the image is built; and
`GCC-exception-3.1.txt` (the GCC Runtime Library Exception 3.1, the FSF's text,
kept in Sunbol's repository), which covers libgfortran and libgomp.

| Library | Version | Licence | Source code |
|---|---|---|---|
| libsndfile | 1.2.2 | LGPL-2.1-or-later | https://github.com/libsndfile/libsndfile/releases/tag/1.2.2 |
| mpg123 (libmpg123) | 1.32.3 | LGPL-2.1 | https://www.mpg123.de/download/mpg123-1.32.3.tar.bz2 |
| LAME (libmp3lame) | 3.100 | LGPL-2.0-or-later | https://sourceforge.net/projects/lame/files/lame/3.100/ |
| FLAC (libFLAC) | 1.4.3 | BSD-3-Clause | https://github.com/xiph/flac/releases/tag/1.4.3 |
| libvorbis | 1.3.7 | BSD-3-Clause | https://github.com/xiph/vorbis/releases/tag/v1.3.7 |
| libopus | 1.4 | BSD-3-Clause | https://github.com/xiph/opus/releases/tag/v1.4 |
| libogg | not stated in the wheel | BSD-3-Clause | https://github.com/xiph/ogg |

The soundfile wheel and its build: https://github.com/bastibe/python-soundfile
(binaries built by https://github.com/bastibe/libsndfile-binaries). The wheel's
own notes are in `licensing/license_notes.md` inside the installed package.

Versions were read from the library itself (its version strings) and from the
wheel's licensing notes. If the soundfile pin in `space/requirements.txt`
changes, update this table.

Other native libraries in the images, bundled in other wheels:

| Library | Bundled in | Licence | Source code |
|---|---|---|---|
| libquadmath (GCC) | numpy | LGPL-2.1-or-later | https://gcc.gnu.org/ (the GCC release numpy's wheel was built with) |
| libgfortran (GCC) | numpy | GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1 | https://gcc.gnu.org/ |
| libgomp (GCC) | ctranslate2 | GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1 | https://gcc.gnu.org/ |
| OpenBLAS (scipy-openblas) | numpy | BSD-3-Clause | https://github.com/OpenMathLib/OpenBLAS |
| onnxruntime | onnxruntime | MIT | https://github.com/microsoft/onnxruntime |
| CTranslate2 | ctranslate2 | MIT | https://github.com/OpenNMT/CTranslate2 |

`tools/licence_gate.py --image` lists every bundled library with its licence
when the image is built, and fails on any GPL library without a runtime
exception or any library it does not know.
