"""Saves notes to a JSON file so they survive a restart.

Every operation re-reads the file, so the web server and the command-line
starter loader always see the same notes. Writes go to a temporary file
first and then replace the real one, so a crash cannot leave half a file.
"""
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.classifier import NoteClassifier
from app.paths import ROOT, STARTER_NOTES, load_json

DEFAULT_NOTES_PATH = Path(os.environ.get("NOTES_PATH", ROOT / "storage" / "notes.json"))
USER_ID = re.compile(r"^U(\d{4,})$")


class NoteStore:
    def __init__(self, path: Path = DEFAULT_NOTES_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()

    # ------------------------------------------------------------ file I/O
    def _read(self) -> list:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def _write(self, notes: list) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(notes, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)  # atomic swap

    # ------------------------------------------------------------- queries
    def all(self) -> list:
        with self._lock:
            return self._read()

    def list(self, category: str | None = None) -> list:
        """All notes, or those in one category. 'Uncertain' = only flagged notes.

        Uncertain notes still appear under their best-guess category.
        """
        notes = self.all()
        if not category:
            return notes
        if category == "Uncertain":
            return [n for n in notes if n["uncertain"]]
        return [n for n in notes if n["category"] == category]

    # ------------------------------------------------------------- changes
    @staticmethod
    def _next_user_id(notes: list) -> str:
        """User notes get U0001, U0002, ... so they never clash with N001-N012."""
        numbers = [int(m.group(1)) for n in notes if (m := USER_ID.match(n["id"]))]
        return f"U{(max(numbers) + 1 if numbers else 1):04d}"

    @staticmethod
    def _make_note(note_id: str, text: str, prediction) -> dict:
        return {
            "id": note_id,
            "text": text,
            "category": prediction.category,
            "uncertain": prediction.uncertain,
            "confidence": prediction.confidence,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def add(self, text: str, classifier: NoteClassifier) -> dict:
        text = text.strip()
        if not text:
            raise ValueError("Note text is empty.")
        prediction = classifier.predict(text)
        with self._lock:
            notes = self._read()
            note = self._make_note(self._next_user_id(notes), text, prediction)
            notes.append(note)
            self._write(notes)
        return note

    def load_starter(self, classifier: NoteClassifier, path: Path = STARTER_NOTES) -> dict:
        """Add N001-N012 with their original IDs. IDs already present are skipped."""
        starter = load_json(path)
        with self._lock:
            notes = self._read()
            existing = {n["id"] for n in notes}
            added = []
            for item in starter:
                if item["id"] in existing:
                    continue
                note = self._make_note(item["id"], item["text"], classifier.predict(item["text"]))
                notes.append(note)
                added.append(note["id"])
            if added:
                self._write(notes)
        return {"added": added, "skipped": len(starter) - len(added), "total": len(notes)}
