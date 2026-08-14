# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

# System packages:
#   tesseract-ocr + eng  -> room names and dimension-string scale calibration
#   libgl1 / libglib     -> OpenCV runtime
#   (Devanagari data is included for municipality-submitted drawings that
#    label rooms in Hindi/Marathi; it costs ~4 MB and removes a whole class
#    of "why is this room called Room 3" support ticket in the Indian market.)
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin tesseract-ocr-mar \
      libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

# Run unprivileged; the data volume is the only writable path.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data && chown -R app:app /data /app
USER app

ENV P2I_DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health', timeout=4).status==200 else 1)"

CMD ["uvicorn", "plan2ifc.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
