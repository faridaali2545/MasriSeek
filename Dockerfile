# MasriSeek: the trained models evaluated on the test sets, CPU only, a few minutes.
#   python docker/prepare_payload.py         (on the team laptop, before building: gathers models and test data)
#   docker build -t <user>/dsai456-2627-<team-name>:final .
#   docker run --rm <user>/dsai456-2627-<team-name>:final
FROM python:3.12.10-slim

ENV PYTHONHASHSEED=0 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app

# The evaluation needs only the core libraries of requirements.txt (the first section), at the same pins.
COPY requirements.txt .
RUN sed -n '/^# Core pipeline/,/^[[:space:]]*$/p' requirements.txt > /tmp/core.txt \
 && pip install --no-cache-dir -r /tmp/core.txt

# The project code, then the trained models and test data from docker/payload/ in the repo's own layout.
COPY . .
RUN cp -r docker/payload/. . && rm -rf docker/payload

CMD ["python", "evaluate.py"]
