"""Load the 12 sample notes (N001-N012) from the command line.

    python -m app.load_starter

Safe to run twice: notes whose ID already exists are skipped.
"""
from app.classifier import NoteClassifier
from app.store import NoteStore


def main():
    store = NoteStore()
    result = store.load_starter(NoteClassifier())
    print(f"Added {len(result['added'])} notes {result['added']}, "
          f"skipped {result['skipped']} already present. Total notes: {result['total']} ({store.path})")


if __name__ == "__main__":
    main()
