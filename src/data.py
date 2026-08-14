"""Data loading for protein-ft.

Loads the FLIP GB1 "sampled" split via `AI4Protein/FLIP_GB1_sampled` on the
Hugging Face `datasets` hub -- verified working against the live hub in this
session: 6,988 train / 1,745 validation / 1,745 test sequences, columns
`aa_seq` (amino acid sequence) and `label` (fitness score, float). The
validation split is FLIP's own, not a random carve-out -- see README for why
that matters (GB1's combinatorial variant space makes naive random splitting
trivially memorizable).

Thermostability loader for the secondary task is not implemented yet.
"""

from __future__ import annotations

from typing import Tuple

from transformers import PreTrainedTokenizerBase


def load_flip_gb1(tokenizer: PreTrainedTokenizerBase, max_length: int = 64) -> Tuple[dict, dict, dict]:
    """Returns (train, validation, test), each a dict of
    {"input_ids", "attention_mask", "labels"} as lists, ready for batching."""
    from datasets import load_dataset

    ds = load_dataset("AI4Protein/FLIP_GB1_sampled")

    def encode_split(split) -> dict:
        enc = tokenizer(
            list(split["aa_seq"]),
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors=None,
        )
        enc["labels"] = list(split["label"])
        return enc

    return encode_split(ds["train"]), encode_split(ds["validation"]), encode_split(ds["test"])
