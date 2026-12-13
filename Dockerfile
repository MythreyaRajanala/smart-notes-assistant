# Container for an online demo, e.g. a free Hugging Face Space (Docker SDK).
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    NOTES_PATH=/tmp/notes.json OMP_NUM_THREADS=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
# Download the embedding model at build time so the first visit is fast.
RUN python -c "from app.embeddings import get_model; get_model()"

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
