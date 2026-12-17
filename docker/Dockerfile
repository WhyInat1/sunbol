# Sunbol server, CPU image. Build from the repository root:
#   docker build -f docker/Dockerfile -t sunbol .
# Run (the port is published on this computer only; models are kept in a volume):
#   docker run --rm -it -p 127.0.0.1:8000:8000 -v sunbol-models:/home/sunbol/.cache/sunbol sunbol
# The server prints its local key on start. Without -it it tells you which file holds the key.
#
# This image reads WAV, MP3, FLAC and OGG/Opus. It leaves out PyAV and ffmpeg (they would
# add GPL code), so convert M4A/AAC or WebM first, or run Sunbol with pip (sunbol[whisper]).
#
# Do not publish this image to a registry until docs/RELEASING.md's image checklist passes.

FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE MODEL_LICENSES.md ./
COPY python ./python
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /dist .

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ORT_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 DO_NOT_TRACK=1
RUN useradd --create-home --uid 1000 sunbol
COPY --from=build /dist/sunbol-0.1.0a1-py3-none-any.whl /tmp/
# faster-whisper is installed with --no-deps so PyAV (GPL encoders inside) stays out;
# its other dependencies are pinned here to the reviewed versions.
RUN pip install --only-binary=:all: "/tmp/sunbol-0.1.0a1-py3-none-any.whl[server]" \
      ctranslate2==4.9.0 tokenizers==0.23.3 huggingface-hub==2.4.0 hf-xet==1.8.0 \
      onnxruntime==1.29.0 tqdm==4.70.1 soundfile==0.14.0 numpy==2.5.3 \
 && pip install --only-binary=:all: --no-deps faster-whisper==1.2.1 \
 && rm /tmp/sunbol-0.1.0a1-py3-none-any.whl

# Credits and licence texts travel with the image.
COPY NOTICE MODEL_LICENSES.md /usr/share/doc/sunbol/
COPY licenses/sunbol-thirdparty/SOURCES.md licenses/sunbol-thirdparty/GCC-exception-3.1.txt /usr/share/licenses/sunbol-thirdparty/
RUN cp /usr/share/common-licenses/LGPL-2.1 /usr/share/licenses/sunbol-thirdparty/LGPL-2.1.txt \
 && cp /usr/share/common-licenses/LGPL-2 /usr/share/licenses/sunbol-thirdparty/LGPL-2.0.txt \
 && cp /usr/share/common-licenses/GPL-3 /usr/share/licenses/sunbol-thirdparty/GPL-3.0.txt

# Build guard: no PyAV, no ffmpeg, no GPL library added by Sunbol; licence gate in image mode.
COPY tools/licence_gate.py tools/image_guard.sh /opt/sunbol-checks/
RUN sh /opt/sunbol-checks/image_guard.sh /opt/sunbol-checks/licence_gate.py

USER sunbol
ENV SUNBOL_HOME=/home/sunbol/.cache/sunbol
EXPOSE 8000
ENTRYPOINT ["sunbol"]
# Inside the container the server must listen on 0.0.0.0 to be reachable; it always
# requires its key there. Publish the port on 127.0.0.1 as shown above.
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
