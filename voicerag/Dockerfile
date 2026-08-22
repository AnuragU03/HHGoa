# Hugging Face Space, Docker SDK. Free CPU tier: 2 vCPU / 16 GB.
#
# WHY CPU IS NOT A DOWNGRADE
# --------------------------
# The served index is float16 .npy plus a JSON of chunk texts, searched with a
# numpy matmul (src/serve.py, class Index) -- no FAISS, no GPU. The only tensor
# work per request is embedding ONE short query. Measured, on CPU, in
# voicerag_data/results/latency_embed.json: P50 143 ms, P70 152 ms, P100 230 ms,
# 99% inside the 200 ms budget. The GPU was only ever needed to BUILD the index.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/home/user/app \
    VOICERAG_ROOT=/home/user/app/data \
    VOICERAG_ASR=elevenlabs \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=4

USER user
WORKDIR /home/user/app

# torch from the CPU index. The default wheel drags in ~2.5 GB of CUDA that a
# free Space has no GPU to use.
RUN pip install --no-cache-dir --user \
      --index-url https://download.pytorch.org/whl/cpu torch==2.5.1

COPY --chown=user deploy/requirements.txt deploy/requirements.txt
RUN pip install --no-cache-dir --user -r deploy/requirements.txt

COPY --chown=user deploy/bake.py deploy/bake.py

# Bake the models into the IMAGE, not the boot path. A free Space sleeps after
# inactivity, so a judge opening the link is the one who pays the cold start.
# Downloading bge-m3 (2.3 GB) and the MMS voices at that moment costs minutes;
# baking moves that cost to build time, which nobody is watching.
ARG BAKE_LANGS=hi,bn,kn,mr
RUN python deploy/bake.py "$BAKE_LANGS"

COPY --chown=user src/ src/
COPY --chown=user deploy/boot.py deploy/boot.py

EXPOSE 7860
CMD ["python", "deploy/boot.py"]
