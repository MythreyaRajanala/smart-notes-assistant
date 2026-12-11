"""FastAPI server: the /classify API, note routes, search, and the web page.

    uvicorn app.main:app --port 8000      then open http://localhost:8000
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StrictStr, field_validator

from app.classifier import NoteClassifier
from app.paths import LABELS, ROOT
from app.search import SearchIndex
from app.store import NoteStore

MAX_CHARS = 2000  # the contract asks for up to 1,000; we allow some headroom
STATIC = Path(__file__).parent / "static"


class NoteText(BaseModel):
    # StrictStr: a number or null is rejected instead of being turned into text
    text: StrictStr = Field(max_length=MAX_CHARS)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain at least one non-whitespace character")
        return v


def get_embed_fn():
    """The embedding model for search; None (keyword-only search) if it cannot load."""
    try:
        from app.embeddings import embed
        embed(["warm-up"])  # load once at startup, not on the first search
        return embed
    except Exception as exc:  # e.g. offline on first run
        print(f"WARNING: embedding model unavailable ({exc}); search falls back to keywords only")
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load everything once at startup, so each request is fast.
    app.state.classifier = NoteClassifier()
    app.state.classifier.predict("warm-up")
    app.state.store = NoteStore(Path(os.environ.get("NOTES_PATH", ROOT / "storage" / "notes.json")))
    app.state.embed_fn = get_embed_fn()
    app.state.embedding_cache = {}
    yield


app = FastAPI(title="Smart Notes Assistant", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    """Bad input (empty, missing, wrong type, broken JSON) -> 422 with a readable message."""
    first = exc.errors()[0] if exc.errors() else {}
    message = first.get("msg", "Invalid request").removeprefix("Value error, ")
    return JSONResponse(status_code=422, content={"error": message, "detail": jsonable_encoder(exc.errors())})


# ------------------------------------------------------------------- API
@app.post("/classify")
def classify(body: NoteText):
    p = app.state.classifier.predict(body.text)
    return {"category": p.category, "uncertain": p.uncertain, "confidence": p.confidence}


@app.post("/notes", status_code=201)
def add_note(body: NoteText):
    return app.state.store.add(body.text, app.state.classifier)


@app.get("/notes")
def list_notes(category: str | None = None):
    if category and category not in LABELS + ["Uncertain"]:
        raise HTTPException(400, f"category must be one of {LABELS + ['Uncertain']}")
    return app.state.store.list(category)


@app.post("/notes/load-starter")
def load_starter():
    return app.state.store.load_starter(app.state.classifier)


@app.get("/search")
def search_notes(q: str, k: int = 5):
    if not q.strip():
        raise HTTPException(400, "Search query is empty.")
    index = SearchIndex(app.state.store.all(), app.state.embed_fn, app.state.embedding_cache)
    method = "hybrid" if app.state.embed_fn else "keyword"
    results = index.search(q, method=method, k=max(1, min(k, 20)))
    return {"query": q, "method": method, "results": results,
            "message": None if results else "No good matches."}


# ------------------------------------------------------------------- page
@app.get("/")
def page():
    return FileResponse(STATIC / "index.html")
