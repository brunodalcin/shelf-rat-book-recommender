"""Translates requests from Portuguese to English, the language of the book descriptions."""

import re
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from app.embedder import ASSETS_DIR
from app.glossary import add_missing_terms, look_up, replace_romance
from app.storage import read_json

MODEL_DIR = ASSETS_DIR / "translator"
LAYERS = 6
HEADS = 8
HEAD_SIZE = 64
END = 0
START = 65000  # also the padding token, which is never a valid answer

# common words that exist in only one of the two languages
PORTUGUESE_WORDS = set(
    "o os um uma uns umas e é de da das dos em na nas nos para pra por pela pelo com sem que não "
    "se ao à sobre como quando onde seu sua seus suas livro livros história historia tipo".split()
)
ENGLISH_WORDS = set(
    "the an and of to in is are with without for from about his her their who what how when where "
    "that this book books story".split()
)


def is_english(text: str) -> bool:
    """One Portuguese word is enough to translate, since requests may quote English titles."""
    words = set(re.findall(r"\w+", text.lower()))
    return bool(words & ENGLISH_WORDS) and not words & PORTUGUESE_WORDS


class Translator:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        # convert the vocabulary to decimals once, when loading, and not again for every word
        options.add_session_config_entry("session.disable_quant_qdq", "1")
        # keep one copy of it in memory instead of two
        options.add_session_config_entry("session.disable_prepacking", "1")
        self._encoder, self._decoder = (
            ort.InferenceSession(
                str(MODEL_DIR / f"{part}.onnx"), options, providers=["CPUExecutionProvider"]
            )
            for part in ("encoder", "decoder")
        )
        self._tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self._memory_names = [
            f"{layer}.{side}.{kind}"
            for layer in range(LAYERS)
            for side in ("decoder", "encoder")
            for kind in ("key", "value")
        ]
        self._accents = read_json(ASSETS_DIR / "accents_pt.json.gz")
        # people repeat searches while they change the filters
        self.translate = lru_cache(maxsize=1024)(self._translate)

    def _translate(self, text: str) -> str:
        if is_english(text):
            return text
        if term := look_up(text):
            return term
        text = self._restore_accents(text)
        if len(text.split()) == 1:
            # phones capitalize the first word, and alone it often becomes a wrong name
            text = text.lower()
        return add_missing_terms(text, self._run_model(replace_romance(text)))

    def _restore_accents(self, text: str) -> str:
        """People often type "mansao", but the model only knows "mansão"."""

        def restore(match: re.Match) -> str:
            word = match[0]
            accented = self._accents.get(word.lower(), word)
            return accented.capitalize() if word[0].isupper() else accented

        return re.sub(r"\w+", restore, text)

    def _run_model(self, text: str) -> str:
        ids = np.array([self._tokenizer.encode(text).ids], dtype=np.int64)
        mask = np.ones_like(ids)
        encoded = self._encoder.run(None, {"input_ids": ids, "attention_mask": mask})[0]

        # the decoder writes one token at a time and remembers what it already calculated
        empty = np.zeros((1, HEADS, 0, HEAD_SIZE), dtype=np.float32)
        memory = {name: empty for name in self._memory_names}
        written = []
        token = START
        for step in range(2 * ids.shape[1] + 10):
            logits, *updated = self._decoder.run(
                None,
                {
                    "input_ids": np.array([[token]], dtype=np.int64),
                    "encoder_attention_mask": mask,
                    "encoder_hidden_states": encoded,
                    "use_cache_branch": np.array([step > 0]),
                    **{f"past_key_values.{name}": value for name, value in memory.items()},
                },
            )
            for name, value in zip(self._memory_names, updated):
                # the part about the original text only comes in the first step
                if step == 0 or ".decoder." in name:
                    memory[name] = value

            logits[0, -1, START] = -np.inf
            token = int(logits[0, -1].argmax())
            if token == END:
                break
            written.append(token)
        return self._tokenizer.decode(written).strip()
