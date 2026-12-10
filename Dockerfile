FROM python:3.11-slim-bookworm

# DPO coordination API: stdlib HTTP server + NumPy chunked math.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DPO_HOST=0.0.0.0 \
    DPO_PORTS=8080,8000 \
    DPO_LOG_LEVEL=INFO

WORKDIR /app

# Install NumPy.  The vendored wheel in ./vendor makes the build work
# offline/reproducibly on linux/x86_64; if it does not match the platform the
# build falls back to PyPI.
COPY requirements.txt /app/requirements.txt
COPY vendor /app/vendor
RUN python -m pip install --no-index --find-links=/app/vendor -r /app/requirements.txt \
    || python -m pip install -r /app/requirements.txt

COPY dpo_coordinator /app/dpo_coordinator

EXPOSE 8080 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=25s --retries=12 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3); sys.exit(0 if r.status == 200 else 1)"

CMD ["python", "-m", "dpo_coordinator"]
