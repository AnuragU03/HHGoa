# Hugging Face Space, Docker SDK. Free CPU tier: 2 vCPU / 16 GB.
#
# WHAT THIS HOST IS FOR, AND WHAT IT IS NOT
# ----------------------------------------
# This Space exists so the live link STAYS UP, not so it sets the latency
# record. Serving needs no GPU -- the index is float16 .npy searched with a
# numpy matmul -- so a free CPU box can run the whole pipeline correctly.
#
# It cannot carry the 200 ms claim, and must not be quoted as if it does.
# results/cpu_optimisation.json marks p100_within_budget FALSE for every
# configuration tried; the best was 303.5 ms at 12 threads, on a 224-core host.
# This Space has 2 vCPU. The measured 200 ms result is a GPU result
# (P50 8.93 / P70 9.30 / P100 13.17 ms) and is reported with that hardware named.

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
