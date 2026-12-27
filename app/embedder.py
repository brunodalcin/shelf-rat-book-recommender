"""Turns text into vectors with small ONNX models. No API key, no GPU, no PyTorch."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ASSETS_DIR = Path(__file__).parent / "assets"
MAX_TOKENS = 256


class Embedder:
    def __init__(
        self, folder: str, first_token: bool = False, query_prefix: str = "", threads: int = 1
    ):
        """first_token: the model summarizes the text in its first token, not in the average."""
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(ASSETS_DIR / folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_file(str(ASSETS_DIR / folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self._tokenizer.enable_padding()
        self._first_token = first_token
        self._query_prefix = query_prefix

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length vector per text."""
        encodings = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        tokens = self._session.run(
            None,
            {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
        )[0]

        if self._first_token:
            vectors = tokens[:, 0]
        else:
            # average the token vectors, ignoring padding
            weights = mask[:, :, None].astype(np.float32)
            vectors = (tokens * weights).sum(axis=1) / weights.sum(axis=1)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([self._query_prefix + query])[0]


def load_minilm(threads: int = 1) -> Embedder:
    return Embedder("model", threads=threads)


def load_bge(threads: int = 1) -> Embedder:
    return Embedder(
        "bge-small",
        first_token=True,
        query_prefix="Represent this sentence for searching relevant passages: ",
        threads=threads,
    )


# each file holds the vectors of every book, made by the model that reads the requests
VECTOR_FILES = {"embeddings.npy": load_minilm, "embeddings_bge.npy": load_bge}
