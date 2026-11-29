"""A small text-first API around the original SeaNMF/NMF solvers."""

import json
from pathlib import Path

import numpy as np

from .data import (
    cooccurrence, positive_integer, positive_pmi, prepare_documents,
    term_document_matrix, write_prepared,
)
from .model import NMF, SeaNMFL1


class SeaNMF:
    """Fit topics from an iterable of documents using NumPy alone.

    fit_transform returns unnormalized document-topic weights (documents × topics).
    components_ contains topic-word weights (topics × vocabulary). Fitting again
    replaces the model; inference for unseen documents is not implemented.
    """

    def __init__(self, n_topics=10, *, model="seanmf", max_iter=100,
                 max_err=1e-3, alpha=0.1, beta=0.0, random_state=0,
                 min_count=1, max_features=2000, tokenized=False,
                 remove_stop_words=True, verbose=False):
        self.n_topics = positive_integer(n_topics, "n_topics")
        self.max_iter = positive_integer(max_iter, "max_iter")
        self.min_count = positive_integer(min_count, "min_count")
        self.max_features = positive_integer(max_features, "max_features")
        if model not in {"seanmf", "nmf"}:
            raise ValueError("model must be 'seanmf' or 'nmf'")
        for name, value in (("alpha", alpha), ("beta", beta), ("max_err", max_err)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if random_state is not None:
            if (isinstance(random_state, bool)
                    or not isinstance(random_state, (int, np.integer))
                    or not 0 <= random_state <= 2**32 - 1):
                raise ValueError("random_state must be None or an integer between 0 and 4294967295")
            random_state = int(random_state)
        self.model = model
        self.max_err, self.alpha, self.beta = max_err, alpha, beta
        self.random_state = random_state
        self.tokenized, self.remove_stop_words = tokenized, remove_stop_words
        self.verbose = verbose

    def fit(self, documents):
        docs, vocabulary, counts = prepare_documents(
            documents, min_count=self.min_count, max_features=self.max_features,
            tokenized=self.tokenized, remove_stop_words=self.remove_stop_words,
        )
        return self.fit_prepared(docs, vocabulary, counts=counts)

    def fit_transform(self, documents):
        """Fit the model and return one topic-weight row per input document."""
        return self.fit(documents).document_topics_

    def fit_prepared(self, docs, vocabulary, *, counts=None):
        """Fit already-tokenized integer documents using the given vocabulary order."""
        vocabulary = list(vocabulary)
        if (not vocabulary or any(not isinstance(word, str) or not word or
                any(char.isspace() for char in word) for word in vocabulary)
                or len(set(vocabulary)) != len(vocabulary)):
            raise ValueError("vocabulary must contain unique, nonempty words without whitespace")
        docs = [list(row) for row in docs]
        matrix = term_document_matrix(docs, len(vocabulary))
        if counts is None:
            counts = matrix.sum(axis=1).astype(int).tolist()
        if len(counts) != len(vocabulary):
            raise ValueError("counts must have one value per vocabulary entry")
        options = dict(n_topic=self.n_topics, max_iter=self.max_iter,
                       max_err=self.max_err, random_state=self.random_state,
                       verbose=self.verbose)
        if self.model == "seanmf":
            context = positive_pmi(cooccurrence(docs, len(vocabulary)))
            solver = SeaNMFL1(matrix, context, alpha=self.alpha, beta=self.beta, **options)
            word_topics, context_topics, document_topics = solver.get_lowrank_matrix()
        else:
            solver = NMF(matrix, **options)
            word_topics, document_topics = solver.get_lowrank_matrix()
            context_topics = None
        arrays = [word_topics, document_topics]
        if context_topics is not None:
            arrays.append(context_topics)
        if not all(np.isfinite(array).all() for array in arrays):
            raise ValueError("training produced non-finite weights; check inputs and parameters")
        self.vocabulary_ = vocabulary
        self.components_ = word_topics.T
        self.document_topics_ = document_topics
        self.context_topics_ = context_topics
        self._docs, self._counts = docs, list(counts)
        return self

    def _require_fitted(self):
        if not hasattr(self, "components_"):
            raise ValueError("fit the model before requesting topics or saving results")

    def get_topics(self, n_words=10):
        """Return a list of word lists, ordered by decreasing weight per topic."""
        self._require_fitted()
        positive_integer(n_words, "n_words")
        return [[self.vocabulary_[index] for index in weights.argsort()[::-1][:n_words]]
                for weights in self.components_]

    def save(self, output_dir="results", *, n_words=10):
        """Save matrices, vocabulary, prepared corpus, topic words, and run settings."""
        self._require_fitted()
        topics = self.get_topics(n_words)
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        write_prepared(self._docs, self.vocabulary_, self._counts,
                       output / "doc_term_mat.txt", output / "vocab.txt")
        np.savetxt(output / "W.txt", self.components_.T)
        np.savetxt(output / "H.txt", self.document_topics_)
        if self.context_topics_ is not None:
            np.savetxt(output / "Wc.txt", self.context_topics_)
        elif (output / "Wc.txt").exists():
            # A directory reused for NMF must not retain an old SeaNMF context.
            (output / "Wc.txt").unlink()
        topic_records = [{"topic": i + 1, "words": words} for i, words in enumerate(topics)]
        (output / "topics.json").write_text(
            json.dumps(topic_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (output / "topics.txt").write_text(
            "".join(f"Topic {i + 1}: {' '.join(words)}\n" for i, words in enumerate(topics)),
            encoding="utf-8",
        )
        from . import __version__
        metadata = {
            "version": __version__, "model": self.model, "n_topics": self.n_topics,
            "n_documents": len(self._docs), "n_terms": len(self.vocabulary_),
            "max_iter": self.max_iter, "max_err": self.max_err, "alpha": self.alpha,
            "beta": self.beta, "random_state": self.random_state,
            "min_count": self.min_count, "max_features": self.max_features,
            "tokenized": self.tokenized, "remove_stop_words": self.remove_stop_words,
        }
        (output / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        return output
