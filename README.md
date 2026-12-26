# ShelfRat

Describe what you feel like reading and get five books that match, from a catalog of about 10,000 titles. It runs on a small local model, with no paid API.

![Searching ShelfRat for "A lonely robot learning what it means to be human" and scrolling through the five books it finds](docs/demo.gif)

## Structure

| Path | Contents |
|---|---|
| `app/` | FastAPI app: search engine and API |
| `app/assets/` | Model, book catalog and embeddings used by the site |
| `frontend/` | The site (HTML, CSS and JavaScript) |
| `scripts/update_catalog.py` | Adds recent books from Open Library |
| `scripts/build_index.py` | Rebuilds `app/assets/` from the CSVs in `data/` |
| `notebooks/` | Data exploration |
| `data/` | Datasets, not versioned |
| `tests/` | API tests |

## Run locally

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. API docs are at `/docs` (local only).

Run the tests:

```powershell
.\venv\Scripts\python.exe -m pytest
```

## Update the catalog

This adds the most read books since 2010 from the free [Open Library](https://openlibrary.org) data, leaving out erotic titles:

```powershell
.\venv\Scripts\python.exe -m scripts.update_catalog
```

It downloads about 4 GB and deletes it at the end. A GPU helps but isn't required. The site only needs the files it writes to `app/assets/`, so commit those to publish the update.

To rebuild the original catalog, run the notebooks in this order: `exploring_data`, `vector_search`, `text_classification`, `sentiment_analysis`. Then:

```powershell
.\venv\Scripts\python.exe -m scripts.build_index
```

The model is [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) (int8 ONNX).
