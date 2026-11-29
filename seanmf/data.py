"""Text preparation and the original vocabulary/token-ID file formats."""

from collections import Counter
from pathlib import Path
import re

import numpy as np


# A deliberately small English list. Use remove_stop_words=False for other
# languages or tokenized=True to retain an existing preprocessing pipeline.
STOP_WORDS = frozenset(
    "a an and are as at be been being but by can could did do does for from "
    "had has have he her hers him his how i if in into is it its me my of on "
    "or our ours she so than that the their theirs them then there these they "
    "this those to too us was we were what when where which who will with "
    "would you your yours".split()
)
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)


def positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def prepare_documents(documents, *, min_count=1, max_features=2000,
                      tokenized=False, remove_stop_words=True):
    """Return token-ID documents, alphabetic vocabulary, and token counts.

    min_count is inclusive. Empty documents retain their position in the output.
    tokenized=True uses whitespace splitting without changing case or punctuation.
    """
    positive_integer(min_count, "min_count")
    positive_integer(max_features, "max_features")
    if isinstance(documents, str):
        raise ValueError("documents must be an iterable of strings, one per document")
    rows = []
    for document in documents:
        if not isinstance(document, str):
            raise ValueError("each document must be a string")
        tokens = document.split() if tokenized else WORD.findall(document.lower())
        if not tokenized and remove_stop_words:
            tokens = [word for word in tokens if word not in STOP_WORDS]
        rows.append(tokens)
    if not rows:
        raise ValueError("the input contains no documents; provide one document per line")
    counts = Counter(word for row in rows for word in row)
    candidates = sorted(
        (word for word, count in counts.items() if count >= min_count),
        key=lambda word: (-counts[word], word),
    )[:max_features]
    vocabulary = sorted(candidates)
    if not vocabulary:
        raise ValueError("no words remain; add text, lower min_count, or keep stop words")
    word_ids = {word: i for i, word in enumerate(vocabulary)}
    docs = [[word_ids[word] for word in row if word in word_ids] for row in rows]
    return docs, vocabulary, [counts[word] for word in vocabulary]


def read_text(path):
    """Read UTF-8 text without dropping a final line lacking a newline."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [line.rstrip("\r\n") for line in stream]


def read_docs(path):
    docs = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = [int(token) for token in line.split()]
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: expected integer token IDs") from exc
            docs.append(row)
    return docs


def read_vocab(path):
    vocabulary = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                raise ValueError(f"{path}:{number}: vocabulary entries cannot be blank")
            vocabulary.append(fields[0])
    if not vocabulary or len(set(vocabulary)) != len(vocabulary):
        raise ValueError("vocabulary must contain unique words and cannot be empty")
    return vocabulary


def write_prepared(docs, vocabulary, counts, corpus_file, vocab_file):
    corpus_file, vocab_file = Path(corpus_file), Path(vocab_file)
    if corpus_file.resolve() == vocab_file.resolve():
        raise ValueError("corpus and vocabulary must use different output files")
    corpus_file.parent.mkdir(parents=True, exist_ok=True)
    vocab_file.parent.mkdir(parents=True, exist_ok=True)
    corpus_file.write_text(
        "".join(" ".join(map(str, row)) + "\n" for row in docs), encoding="utf-8"
    )
    vocab_file.write_text(
        "".join(f"{word} {count}\n" for word, count in zip(vocabulary, counts)),
        encoding="utf-8",
    )


def validate_docs(docs, n_terms):
    if not docs or not n_terms:
        raise ValueError("the corpus and vocabulary must not be empty")
    has_tokens = False
    for number, row in enumerate(docs, 1):
        for index in row:
            if not isinstance(index, (int, np.integer)) or not 0 <= index < n_terms:
                raise ValueError(f"document {number}: token IDs must be between 0 and {n_terms - 1}")
            has_tokens = True
    if not has_tokens:
        raise ValueError("the corpus contains no known words")


def term_document_matrix(docs, n_terms):
    validate_docs(docs, n_terms)
    matrix = np.zeros((n_terms, len(docs)), dtype=float)
    for column, row in enumerate(docs):
        if row:
            ids, counts = np.unique(row, return_counts=True)
            matrix[ids, column] = counts
    return matrix


def cooccurrence(docs, n_terms, *, include_self=True):
    matrix = np.zeros((n_terms, n_terms), dtype=float)
    for row in docs:
        if row:
            ids, counts = np.unique(row, return_counts=True)
            matrix[np.ix_(ids, ids)] += np.outer(counts, counts)
    if not include_self:
        np.fill_diagonal(matrix, 0)
    return matrix


def positive_pmi(matrix):
    """PPMI with zero rows/columns kept finite (unused vocabulary is valid)."""
    marginal = matrix.sum(axis=1)
    denominator = np.outer(marginal, marginal)
    ratio = np.ones_like(matrix, dtype=float)
    np.divide(matrix * matrix.sum(), denominator, out=ratio, where=denominator > 0)
    np.maximum(ratio, 1, out=ratio)
    return np.log(ratio)


def calculate_PMI(matrix, indices):
    """Average pairwise PMI, retaining the original zero-cooccurrence convention."""
    indices = list(indices)
    if len(indices) < 2:
        return 0.0
    total = matrix.sum()
    marginal = matrix.sum(axis=1)
    scores = []
    for i, first in enumerate(indices):
        for second in indices[:i]:
            count = matrix[first, second]
            scores.append(float(np.log(count * total / marginal[first] / marginal[second]))
                          if count > 0 else 0.0)
    return float(np.mean(scores))
