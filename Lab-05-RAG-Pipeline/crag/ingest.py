import argparse
import glob
import os

from crag import config
from crag.core import ingest_pdfs, list_sources, reset_index

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index all PDFs in DATA_DIR")
    parser.add_argument("--reset", action="store_true", help="delete the index first")
    args = parser.parse_args()

    if args.reset:
        reset_index()
        print("Index cleared.")

    pdfs = glob.glob(os.path.join(config.DATA_DIR, "**", "*.pdf"), recursive=True)
    if not pdfs:
        raise SystemExit(f"No PDFs found in '{config.DATA_DIR}'")

    print(f"Indexing {len(pdfs)} PDF(s)...")
    print(f"Added {ingest_pdfs(pdfs)} chunks.")
    print("Indexed sources:", ", ".join(list_sources()))