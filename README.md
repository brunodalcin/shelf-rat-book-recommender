# ShelfRat

Describe what you feel like reading and get five books that match, from a catalog of about 10,000 titles. It runs on small local models, with no paid API.

This is a study project about **semantic search** and the retrieval side of **RAG** (retrieval-augmented generation): finding books by meaning instead of by matching keywords.

- **Retrieval:** two embedding models turn every book's title, authors and description into 384-dimension vectors ahead of time. Your request goes through the same models, and cosine similarity finds the closest books. A keyword search (BM25) adds the words they share, and the three scores count equally. Category and year work as filters, and mood reorders the best matches.
- **Requests in Portuguese:** the API accepts `"language": "pt"` and translates the request to English with a small local model before searching. The PT/EN button of the site switches the whole interface and the book descriptions.
- **No generation step:** RAG normally passes the retrieved text to an LLM to write an answer. Here the retrieved books are the answer, so there is no LLM and no invented title.
- **Architecture:** one **FastAPI** app serves both the API and a plain HTML, CSS and JavaScript site. The models run on the CPU with **ONNX Runtime**, and the vectors live in a **NumPy** file, since a catalog this size doesn't need a vector database.
- **Exploration:** the notebooks prototype the search with **LangChain** and **Chroma**, and score the emotions in each description with a **Hugging Face** model.

![Searching ShelfRat in English for a lonely robot, switching the site and the descriptions to Portuguese, and searching again in Portuguese](docs/demo.gif)

## Structure

| Path | Contents |
|---|---|
| `app/` | FastAPI app: search engine and API |
| `app/assets/` | Models, book catalog, embeddings and keyword index used by the site |
| `frontend/` | The site (HTML, CSS and JavaScript) |
| `scripts/update_catalog.py` | Adds recent books from Open Library |
| `scripts/build_index.py` | Rebuilds `app/assets/` from the CSVs in `data/` |
| `scripts/translate_descriptions.py` | Prepares the descriptions for translation and checks the results |
| `notebooks/` | Data exploration |
| `data/` | Datasets, not versioned |
| `tests/` | API, search and catalog tests |

## Models

The first version searched with a single model, all-MiniLM-L6-v2. It only understands English, so requests in Portuguese failed. The search now combines three scores and translates Portuguese first:

```mermaid
flowchart LR
    pt[Request in Portuguese] --> translator[opus-mt translator] --> en[Request in English]
    en --> minilm[all-MiniLM-L6-v2]
    en --> bge[bge-small-en-v1.5]
    en --> bm25[BM25 keywords]
    minilm & bge & bm25 --> sum[Sum of the three scores]
    sum --> filters[Category, year and mood] --> books[Five books]
```

| Part | Size | Use |
|---|---|---|
| [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) | 23 MB | Search by meaning |
| [bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5) | 34 MB | Search by meaning, with different mistakes from the first model |
| BM25 | 2 MB | Search by shared words, no model |
| [opus-mt-ROMANCE-en](https://huggingface.co/Xenova/opus-mt-ROMANCE-en) | 82 MB | Portuguese to English |

- **None of them is a chat LLM.** Two turn text into vectors and one only translates. The models are int8 ONNX files in `app/assets/`.
- **Ahead of time:** the vectors and keywords of all the books. **During the search:** only the request is translated and turned into vectors.
- **Short requests in Portuguese:** the translator gets some common words wrong without context ("robôs", "dinossauros", "receitas"). `app/glossary.py` translates requests with one of these words and adds the ones that a sentence of up to six words lost. In 24 new phrases written after the list, the results shared with the same search in English went from 60% to 80%.
- **Accents and names:** words typed without accents ("mansao") get them back from a list made from the translated descriptions, and author names and titles ("Harry Potter") are not translated.
- **Memory:** the models load once, and only four searches run at the same time, so that many simultaneous visitors fit in the 2 GB of the server.
- **Descriptions in Portuguese:** translated once by Claude agents (Sonnet, and Haiku for about a fifth of them) and saved in `descriptions_pt.json.gz`. The site only reads the file, and the search still uses the English texts.
- **Same scale:** each score is standardized before the sum, so that no search counts more than the others.

The mix was chosen with 112 random books and one request written for each, without the title. The right book came up in the first five results this often:

| Search | English | Portuguese |
|---|---|---|
| all-MiniLM-L6-v2 alone | 47% | 3% |
| Mix, with the translator for Portuguese | 60% | 59% |

Multilingual models (multilingual-e5-small, granite-embedding-97m and paraphrase-multilingual-MiniLM) would make the translator unnecessary, but they found fewer books than the translator with the English models. A reranker found a few more books, but added more than a second to each search.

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

New books show their description in English until it is translated. This writes the missing texts, with the rules to follow, to `data/translations/`:

```powershell
.\venv\Scripts\python.exe -m scripts.translate_descriptions split
```

After a person or an AI agent saves the translated files in `data/translations/done/`, this checks them and updates the site:

```powershell
.\venv\Scripts\python.exe -m scripts.translate_descriptions collect
```

To rebuild the original catalog, run the notebooks in this order: `exploring_data`, `vector_search`, `text_classification`, `sentiment_analysis`. Then:

```powershell
.\venv\Scripts\python.exe -m scripts.build_index
```
