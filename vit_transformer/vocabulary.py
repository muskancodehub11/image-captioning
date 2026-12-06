"""
vocabulary.py (Part 2) - word <-> id conversion.
Loads Part 1's vocab.json UNCHANGED, so both models share the same 2,652 ids.
No GloVe here: the Transformer learns its own word embeddings.
"""
from typing import Iterable, List

from vit_transformer import config
from vit_transformer.utils import load_json


class Vocabulary:
    def __init__(self, word2idx: dict):
        self.word2idx = dict(word2idx)
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        # the special ids must be exactly what config says, otherwise stop immediately
        assert self.word2idx[config.PAD_TOKEN] == config.PAD_IDX
        assert self.word2idx[config.START_TOKEN] == config.START_IDX
        assert self.word2idx[config.END_TOKEN] == config.END_IDX
        assert self.word2idx[config.UNK_TOKEN] == config.UNK_IDX

    def __len__(self) -> int:
        return len(self.word2idx)

    @classmethod
    def load(cls, path=config.VOCAB_PATH) -> "Vocabulary":
        return cls(load_json(path)["word2idx"])

    def encode(self, clean_caption: str, max_len: int = config.MAX_CAPTION_LEN) -> List[int]:
        """'a dog runs' -> [<start>, a, dog, runs, <end>] as ids (same rule as Part 1)."""
        words = clean_caption.split()[:max_len]
        ids = [self.word2idx.get(w, config.UNK_IDX) for w in words]
        return [config.START_IDX] + ids + [config.END_IDX]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        """ids -> text. Stops at <end>; drops <pad>/<start>/<unk> (same rule as Part 1)."""
        words = []
        for i in ids:
            i = int(i)
            if i == config.END_IDX:
                break
            if skip_special and i in (config.PAD_IDX, config.START_IDX, config.UNK_IDX):
                continue
            words.append(self.idx2word.get(i, config.UNK_TOKEN))
        return " ".join(words)