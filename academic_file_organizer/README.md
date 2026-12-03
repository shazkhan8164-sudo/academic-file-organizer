# Academic File Organizer

A local Python + Streamlit application that proposes course and document-type classifications from filenames, PDF/document content, and structural features. Confirmed examples persist across restarts. No source file is moved or renamed until you approve an exact move preview.

## macOS installation

Use Python 3.11 or 3.12. If `python3 --version` is not a suitable version, install one from python.org or your preferred package manager first. In Terminal, change into the extracted project folder:

```bash
cd ~/Downloads/academic_file_organizer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed in Terminal (usually http://localhost:8501). Press Ctrl-C to stop it. On the next launch, activate the environment again and run the last command. The initial model download needs an internet connection; the documents themselves are not sent to an external embedding API. After the model is cached, enable offline model loading in the sidebar. Model files are downloaded using Sentence Transformers/Hugging Face.

Optional OCR for scanned PDFs and images: install Tesseract (for example, `brew install tesseract` if you use Homebrew), then enable OCR in the sidebar. If PyMuPDF cannot find its language data, configure `TESSDATA_PREFIX` to the tessdata directory on your machine. OCR is off by default.

## First run

1. Work on a **copy of a small representative school folder** first, and keep a backup of important files. Close files in other apps and avoid editing or syncing them while moving files.
2. Set the source folder (e.g. Downloads or a copied school folder) and a separate output folder in the sidebar. A destination nested inside the source is also allowed and excluded from the scan. No files outside the specified roots should be moved.
3. In **Course profiles**, add your courses. The EPP and Statistics starter button is optional. Add course codes and aliases, and supply academic year and semester together if known. Otherwise the output uses `Unspecified Term`.
4. In **Scan and review**, select Analyze source folder. The first scan may take longer because it downloads the model and embeds documents; unchanged files are cached by content hash, filename, model, and OCR setting.
5. Inspect the proposed courses, types, filenames, scores, and evidence. Correct any wrong labels. Check Approve next to files you want to use. **Learn selected labels only** updates the local course memory without moving files, useful for a starter batch. Use **Reject selected original predictions** to record wrong course/type pairs without learning them. Unclassified or unchecked files remain where they are.
6. Rescan to see predictions using the newly confirmed examples. Use the `Possible group` column to identify candidate courses, add their actual names under Course profiles, and rescan or manually label the group.
7. When ready, click **Prepare exact move preview**. Verify every source and destination path, then approve that frozen plan. File names are preserved by default. Optional renaming uses recognized assignment/lecture numbers; you may edit any proposed name manually. The program will refuse name collisions instead of overwriting.
8. Use **History and undo** to restore a completed transaction. Enter the same roots used when it was moved. Undo refuses changed destination content or occupied original paths. Confirmed learning is retained after undo.

Example folder layout:

```text
School/
  2026-2027/
    Fall 2026/
      Economics for Public Policy/
        Assignments/
          epp_assignment09.pdf
      Statistics/
        Lectures/
          L20_Stats_F26.pdf
  Unspecified Term/
    Statistics/
      Problem Sets/
```

## How classification works

- **Deep learning:** `sentence-transformers/all-MiniLM-L6-v2` creates independent embeddings of normalized filenames, internal titles, and overlapping content chunks. Chunk vectors are pooled into one document vector. Up to 96 evenly spaced chunks are used for very long documents. The model runs locally.
- **Pattern learning:** case/punctuation normalization and numeric placeholders capture naming conventions such as `epp assignment#` and `ps# stats f#`. Confirmed examples supply learned patterns and nearest-neighbor labels. Explicit aliases and term markers add evidence.
- **Structural features:** document length, page count, image density, question numbering, mathematical symbols, repeated first lines and PDF block counts supplement embeddings. This is lightweight layout analysis, not visual template recognition or mathematical formula parsing.
- **Hybrid matching:** weighted filename embedding, learned pattern, internal title, content and structure similarity. The closest confirmed documents per course are compared. A separate document-type decision uses filename/internal heading cues and votes from neighbors. Conflicting content/alias signals and close scores are flagged. Scores are heuristic, not calibrated probabilities.
- **Persistent learning:** SQLite stores course labels, confirmed examples, extracted snippets, embeddings, feedback and move history. Only explicit confirmations become labeled examples. Rejections are remembered for the exact file hash and model. No neural weights are retrained; the expanding confirmed-example index is what learns. The database is also a simple local vector store queried in memory with NumPy. No separate Chroma service is necessary for hundreds of files.
- **Unknown groups:** DBSCAN clusters uncertain files by hybrid similarity. It proposes groups rather than inventing course names. Add confirmed course profiles yourself.
- **File safety:** SHA-256 detects exact duplicates within the scan and verifies transfers. Files are copied to an exclusive destination, checked, then the original is removed. The transfer is logged. There is no duplicate deletion action. The original filenames remain the default; file extensions are preserved. Symlink paths and directory escapes are refused. After an interrupted operation, inspect both logged paths and hashes manually; do not assume undo can automatically reconcile an interrupted transaction.

## Scope and limitations

- This version supports PDF, DOCX, PPTX, XLSX, plain text/Markdown, CSV, Python/R source, notebooks, and images (text via OCR). Older Office binary formats are not supported. It does not execute document macros, notebooks, or scripts.
- Accuracy depends on representative confirmed examples, particularly when course subject matter overlaps. It does not infer a reliable semester from file dates. Course folder names and term fields must be confirmed by the user. It does not automatically merge existing aliases or reconcile preexisting folder trees.
- Model weights and scoring thresholds are defined in `organizer.py`; the model itself is selectable from the UI. There is no fitted adaptive weighting, calibrated accuracy metric, automatic topic generation, continuous folder watcher, or near-duplicate detection in this initial version. Long-document text is sampled, and spreadsheet extraction is bounded. Layout is measured through numeric features rather than a vision model. Changing models requires confirming examples for the new model version.
- Exact duplicate labels share a hash; if the same content actually belongs to multiple courses, review and handle that exception manually. The destination folder should not be actively synced or edited during moves. Copy/verify/unlink preserves bytes and attempts to copy standard file metadata, but filesystem-specific metadata (e.g., macOS Finder tags) is not guaranteed. Back up important files before real moves.
- This application uses local storage at `~/.academic-file-organizer/knowledge.sqlite3`. It contains snippets and embeddings, which may be sensitive. Protect it as you would your academic files. Deleting it resets learned profiles and destroys undo history. The first scan writes this database and model cache, but does not move or rename source files.

## Source files

- `app.py`: local Streamlit UI and explicit move approval.
- `organizer.py`: extraction, embedding, classification, persistence, clustering, and reversible file operations.
- `requirements.txt`: dependencies (version ranges, not an exact lockfile).
- `tests/test_organizer.py`: isolated tests using temporary folders and a deterministic test encoder.

Run tests after installing dependencies:

```bash
python -m pytest -q
```

Validation at packaging: seven tests passed, including PDF extraction, pattern/content learning after reopening SQLite, rejection feedback, destination collisions, modified files, symlink/escape protection, and undo. Both Python files compile. The actual neural model, Streamlit UI, OCR and macOS-specific metadata behavior were not run in the packaging environment; validate them on your machine before processing real files.
