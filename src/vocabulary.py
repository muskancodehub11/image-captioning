"""
vocabulary.py - converts words <-> numbers and builds the GloVe embedding matrix.

A neural network only understands numbers, so every word gets an integer id.
Special ids are fixed:  <pad>=0  <start>=1  <end>=2  <unk>=3
"""
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from src import config
from src.utils import load_json, save_json


class Vocabulary:
    def __init__(self, word2idx: Dict[str, int]):
        self.word2idx = dict(word2idx)
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    # ---- basic info ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self.word2idx)

    @property
    def pad_idx(self) -> int:
        return self.word2idx[config.PAD_TOKEN]

    @property
    def start_idx(self) -> int:
        return self.word2idx[config.START_TOKEN]

    @property
    def end_idx(self) -> int:
        return self.word2idx[config.END_TOKEN]

    @property
    def unk_idx(self) -> int:
        return self.word2idx[config.UNK_TOKEN]

    # ---- building -----------------------------------------------------------
    @classmethod
    def build(cls, clean_captions: Iterable[str],
              min_freq: int = config.MIN_WORD_FREQ) -> Tuple["Vocabulary", Counter]:
        """
        Build the vocabulary from CLEANED captions (give it TRAIN captions only,
        otherwise information from validation/test leaks into the model).
        Words that appear fewer than `min_freq` times are dropped (they become <unk>).
        """
        counter = Counter()
        for cap in clean_captions:
            counter.update(cap.split())

        word2idx = {tok: i for i, tok in enumerate(config.SPECIAL_TOKENS)}
        # sort by (-frequency, word) so the order is identical on every run
        for word, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
            if freq >= min_freq and word not in word2idx:
                word2idx[word] = len(word2idx)
        return cls(word2idx), counter

    # ---- text <-> ids -------------------------------------------------------
    def encode(self, clean_caption: str, max_len: int = config.MAX_CAPTION_LEN) -> List[int]:
        """'a dog runs' -> [<start>, a, dog, runs, <end>] as integer ids."""
        words = clean_caption.split()[:max_len]
        ids = [self.word2idx.get(w, self.unk_idx) for w in words]
        return [self.start_idx] + ids + [self.end_idx]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        """Ids -> text. Stops at <end>; drops <pad>/<start>/<unk> when skip_special=True."""
        words = []
        for i in ids:
            i = int(i)
            if i == self.end_idx:
                break
            if skip_special and i in (self.pad_idx, self.start_idx, self.unk_idx):
                continue
            words.append(self.idx2word.get(i, config.UNK_TOKEN))
        return " ".join(words)

    # ---- saving / loading ---------------------------------------------------
    def save(self, path: Path = config.VOCAB_PATH, extra: dict = None) -> None:
        payload = {
            "vocab_size": len(self),
            "special_tokens": config.SPECIAL_TOKENS,
            "word2idx": self.word2idx,
            "idx2word": {str(i): w for i, w in self.idx2word.items()},
        }
        if extra:
            payload.update(extra)
        save_json(payload, path)

    @classmethod
    def load(cls, path: Path = config.VOCAB_PATH) -> "Vocabulary":
        return cls(load_json(path)["word2idx"])


# ----------------------------------------------------------------------------
# GloVe
# ----------------------------------------------------------------------------
def load_glove_vectors(glove_path: Path, needed_words: set,
                       dim: int = config.EMBEDDING_DIM) -> Dict[str, np.ndarray]:
    """
    Read the GloVe text file line by line. Each line looks like:
        dog 0.12 -0.45 0.33 ... (300 numbers)
    To save memory we only keep the vectors of words that are in OUR vocabulary.
    """
    glove_path = Path(glove_path)
    if not glove_path.exists():
        raise FileNotFoundError(
            f"GloVe file not found: {glove_path}\n"
            "Run:  python -m src.download_glove   (see README.md)"
        )
    vectors = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            word, _, rest = line.partition(" ")
            if word in needed_words:
                vec = np.asarray(rest.split(), dtype=np.float32)
                if vec.shape[0] == dim:
                    vectors[word] = vec
    return vectors


def build_embedding_matrix(vocab: Vocabulary, glove_path: Path = config.GLOVE_FILE,
                           dim: int = config.EMBEDDING_DIM,
                           seed: int = config.SEED) -> Tuple[np.ndarray, dict]:
    """
    Build a matrix of shape (vocab_size, dim). Row i = vector of the word with id i.
    This guarantees vocabulary ids and embedding rows are aligned.

    Initialisation rules
      <pad>          : all zeros (it carries no meaning)
      <unk>          : average of all found GloVe vectors ("an average word")
      <start>,<end>  : small random vectors (not real words, GloVe has nothing for them)
      word in GloVe  : its pretrained GloVe vector
      word not found : small random vector (same fixed seed -> reproducible)
    """
    rng = np.random.RandomState(seed)
    glove = load_glove_vectors(glove_path, set(vocab.word2idx), dim)

    matrix = np.zeros((len(vocab), dim), dtype=np.float32)
    found, missing = 0, []
    special = set(config.SPECIAL_TOKENS)

    for idx in range(len(vocab)):
        word = vocab.idx2word[idx]
        if word in special:
            continue
        if word in glove:
            matrix[idx] = glove[word]
            found += 1
        else:
            matrix[idx] = rng.normal(0.0, 0.1, dim)
            missing.append(word)

    # specials
    matrix[vocab.pad_idx] = 0.0
    matrix[vocab.start_idx] = rng.normal(0.0, 0.1, dim)
    matrix[vocab.end_idx] = rng.normal(0.0, 0.1, dim)
    matrix[vocab.unk_idx] = (np.mean(list(glove.values()), axis=0)
                             if glove else rng.normal(0.0, 0.1, dim))

    n_real = len(vocab) - len(special)
    stats = {
        "words_in_vocab_excluding_special": n_real,
        "found_in_glove": found,
        "missing_from_glove": len(missing),
        "coverage_percent": round(100.0 * found / max(n_real, 1), 2),
        "missing_examples": missing[:15],
    }
    return matrix, stats
