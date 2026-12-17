# Sunbol demo Space (Hugging Face, Docker SDK). Build context: this folder,
# after tools/build_space.sh has filled vendor/ and legal/.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ORT_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1

RUN useradd --create-home --uid 1000 user
WORKDIR /app

# The wheel must match the sha256 pin written by tools/build_space.sh, or the build stops.
COPY vendor/ /app/vendor/
COPY requirements.txt /app/requirements.txt
RUN cd /app/vendor && sha256sum -c sunbol.txt \
 && cd /app && pip install --only-binary=:all: -r requirements.txt \
 && pip install --only-binary=:all: --no-deps faster-whisper==1.2.1

# Credits and licence texts travel with the image.
COPY legal/ /app/legal/
RUN mkdir -p /usr/share/doc/sunbol /usr/share/licenses/sunbol-thirdparty \
 && cp /app/legal/NOTICE /app/legal/MODEL_LICENSES.md /usr/share/doc/sunbol/ \
 && cp /usr/share/common-licenses/LGPL-2.1 /usr/share/licenses/sunbol-thirdparty/LGPL-2.1.txt \
 && cp /usr/share/common-licenses/LGPL-2 /usr/share/licenses/sunbol-thirdparty/LGPL-2.0.txt \
 && cp /usr/share/common-licenses/GPL-3 /usr/share/licenses/sunbol-thirdparty/GPL-3.0.txt \
 && cp /app/legal/SOURCES.md /app/legal/GCC-exception-3.1.txt /usr/share/licenses/sunbol-thirdparty/

# Build guard: no PyAV, no ffmpeg, no GPL library added by Sunbol; licence gate in image mode.
RUN sh /app/legal/image_guard.sh /app/legal/licence_gate.py

COPY proxy.py start.sh space_config.py space-config.json /app/
COPY static/ /app/static/
RUN chmod 0555 /app/start.sh && chown -R root:root /app

USER user
ENV HOME=/home/user \
    SUNBOL_HOME=/home/user/.cache/sunbol
EXPOSE 7860
CMD ["sh", "/app/start.sh"]
