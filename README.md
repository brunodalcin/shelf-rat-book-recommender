# ShelfRat

Describe what you feel like reading and get five books that match, from a catalog of about 10,000 titles. The search runs on small local models, with no paid API. For requests in Portuguese, an open model on a GPU server then writes why one of the books fits.

This is a study project about **semantic search** and **RAG** (retrieval-augmented generation): finding books by meaning instead of by matching keywords, and then having a model write about what was found.

- **Retrieval:** two embedding models turn every book's title, authors and description into 384-dimension vectors ahead of time. Your request goes through the same models, and cosine similarity finds the closest books. A keyword search (BM25) adds the words they share, and the three scores count equally. Category and year work as filters, and mood reorders the best matches.
- **Requests in Portuguese:** a small local model translates the request to English before searching. The PT/EN button of the site switches the whole interface and the book descriptions.
- **Books like another one:** in a request such as "something like Gone Girl", the search starts from the book itself.
- **Generation:** the books appear right away, and the reason comes after them. Qwen3.5 4B, on a GPU server at **Modal**, reads the five books and recommends one. The code checks that the text cites exactly one book from the list, with its title, and adds two other options. A second call to the model judges if the book fits, and a warning appears if it doesn't.
- **Without a reason:** the site shows only the books if the text fails the check, the server is off or the daily limit was reached. The same happens in requests in English, not evaluated yet, and for books like another one.
- **Quality:** in the last evaluation, an AI agent read 40 reasons and accepted 34. The check catches invented titles, but not every wrong statement about a book. **Langfuse** saves the prompt and the answer of each call to the model, without identifying the visitor, and the site says so next to the search.
- **Architecture:** one **FastAPI** app on Vercel serves both the API and a plain HTML, CSS and JavaScript site. The search models run on the CPU with **ONNX Runtime**, and the vectors live in a **NumPy** file, since a catalog this size doesn't need a vector database.
- **Exploration:** the notebooks prototype the search with **LangChain** and **Chroma**, and score the emotions in each description with a **Hugging Face** model.

![Searching ShelfRat in English for a lonely robot, switching the site and the descriptions to Portuguese, and searching again in Portuguese](docs/demo.gif)

## Structure

| Path | Contents |
|---|---|
| `app/` | FastAPI app: search engine and API |
| `app/assets/` | Models, book catalog, embeddings and keyword index used by the site |
| `frontend/` | The site (HTML, CSS and JavaScript) |
| `deploy/modal_app.py` | Runs the model that writes the reasons on Modal, with a daily limit |
| `scripts/update_catalog.py` | Adds recent books from Open Library |
| `scripts/build_index.py` | Rebuilds `app/assets/` from the CSVs in `data/` |
| `scripts/title_corrections.json` | Wrong titles of the sources, with the right one; apply with `python -m scripts.fix_titles` |
| `scripts/evaluate.py` | Measures how often the search finds the right book, and its speed |
| `scripts/evaluate_answers.py` | Measures how often the reason passes the check, and saves the texts for a person to read |
| `scripts/translate_descriptions.py` | Prepares the descriptions for translation and checks the results |
| `scripts/portuguese_titles.py` | Finds the Brazilian titles of the books in Wikidata and adds the ones in `titles_pt_extra.json` |
| `evals/` | Requests used by the evaluations |
| `notebooks/` | Data exploration |
| `data/` | Datasets, not versioned |
| `tests/` | Tests of the API, the search, the catalog, the reasons and the model server |

## Models

The first version searched with a single model, all-MiniLM-L6-v2. It only understands English, so requests in Portuguese failed. The search now combines three scores and translates Portuguese first:

```mermaid
flowchart LR
    pt[Request in Portuguese] --> translator[opus-mt translator] --> en[Request in English]
    en --> minilm[all-MiniLM-L6-v2]
    en --> bge[bge-small-en-v1.5]
    en --> bm25[BM25 keywords]
    pt --> bm25
    minilm & bge & bm25 --> sum[Sum of the three scores]
    sum --> filters[Category, year and mood] --> books[Five books]
    books -- request in Portuguese --> qwen[Qwen3.5 4B on Modal] --> reason[Reason for one book]
```

| Part | Size | Use |
|---|---|---|
| [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2) | 23 MB | Search by meaning |
| [bge-small-en-v1.5](https://huggingface.co/Xenova/bge-small-en-v1.5) | 34 MB | Search by meaning, with different mistakes from the first model |
| BM25 | 5 MB | Search by shared words, no model, in the English and the Portuguese descriptions |
| [opus-mt-ROMANCE-en](https://huggingface.co/Xenova/opus-mt-ROMANCE-en) | 82 MB | Portuguese to English |
| [Qwen3.5 4B](https://ollama.com/library/qwen3.5) | On the GPU server | Writes the reason and judges if the book fits |

- **None of the models of the search is a chat LLM.** Two turn text into vectors and one only translates. The models are int8 ONNX files in `app/assets/`.
- **Ahead of time:** the vectors and keywords of all the books. **During the search:** only the request is translated and turned into vectors.
- **Short requests in Portuguese:** the translator gets some common words wrong without context ("robôs", "dinossauros", "receitas"). `app/glossary.py` translates requests with one of these words and adds the ones that a sentence of up to six words lost. In 24 new phrases written after the list, the results shared with the same search in English went from 60% to 80%.
- **Accents and names:** words typed without accents ("mansao") get them back from a list made from the translated descriptions, and author names and titles ("Harry Potter") are not translated.
- **Memory:** the models load once, and only four searches run at the same time, so that many simultaneous visitors fit in the 2 GB of the server.
- **Descriptions in Portuguese:** translated once by Claude agents (Sonnet, and Haiku for about a fifth of them) and saved in `descriptions_pt.json.gz`. The two models search the English texts, and the keywords search both languages.
- **Same scale:** each score is standardized before the sum, so that no search counts more than the others.

The first mix was chosen with 112 random books and one request written for each, without the title. The right book came up in the first five results this often:

| Search | English | Portuguese |
|---|---|---|
| all-MiniLM-L6-v2 alone | 47% | 3% |
| Mix, with the translator for Portuguese | 60% | 59% |

Multilingual models (multilingual-e5-small, granite-embedding-97m and paraphrase-multilingual-MiniLM) would make the translator unnecessary, but they found fewer books than the translator with the English models. A reranker found a few more books, but added more than a second to each search.

### Second round: Portuguese requests

A larger evaluation has 399 random books, each with a request in English and the same one in Portuguese, written by AI agents that were told not to use the title, author or character names. 200 books (`dev`) served to compare ideas, and the other 199 (`test`) only to measure the result:

| Requests in Portuguese (`test`) | Before | After |
|---|---|---|
| Right book in first place | 68.3% | 76.4% |
| Right book in the first five | 83.9% | 89.4% |
| Median time of a search | 558 ms | 302 ms |
| 95th percentile | 732 ms | 394 ms |

The times are from one laptop CPU, with one search at a time. English did not change: 91.9% in the first five, in about 17 ms.

- **Keywords in Portuguese:** the original request also searches the translated descriptions, which makes up for translation mistakes ("astronauta" became "sundial").
- **Faster translator:** it converted its whole vocabulary from int8 to decimals again for every word it wrote. Now it does so once, when loading. In a check with 20 requests, the translations were identical.
- **Tried and left out:** other weights for the scores, one vector per part of the description, and a linear layer trained with 2,400 requests for 1,200 other books. The last one helped each model alone, but added at most about 1 point to the mix.

These numbers can't be compared with the table above, which used other requests. To repeat the evaluation:

```powershell
.\venv\Scripts\python.exe -m scripts.evaluate test
```

## Run locally

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. API docs are at `/docs` (local only).

This shows only the books. For the reasons, follow the steps in `deploy/modal_app.py` and set `MODAL_LLM_URL`, `MODAL_LLM_KEY` and `MODAL_LLM_SECRET`. The server costs money while it runs.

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
