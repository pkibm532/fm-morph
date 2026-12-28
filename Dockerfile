FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/fm-morph

RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt environment.yml ./
RUN pip install --upgrade pip \
    && grep -v -E '^(pytest|mypy|ruff|black|isort)' requirements.txt > runtime-requirements.txt \
    && pip install -r runtime-requirements.txt \
    && rm runtime-requirements.txt

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests

RUN pip install -e .

CMD ["python", "-m", "fm_morph.cli.train", "--config", "configs/experiment/main.yaml", "--output", "reports/train.txt"]
