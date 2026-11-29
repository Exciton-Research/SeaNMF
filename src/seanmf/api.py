"""A small text-first API around the original SeaNMF/NMF solvers."""

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from ._output import RESULT_FILES, staged_output
from ._validation import nonnegative_float, positive_integer, seed
from ._version import __version__
from .data import (
    cooccurrence,
    positive_pmi,
    prepare_documents,
    term_document_matrix,
    write_prepared,
)
from .model import NMF, SeaNMFL1


class SeaNMF:
    """Fit topics from an iterable of documents using NumPy alone.

    fit_transform returns unnormalized document-topic weights (documents × topics).
    components_ contains topic-word weights (topics × vocabulary). Fitting again
    replaces the model; inference for unseen documents is not implemented.
    """

    def __init__(
        self,
        n_topics: int = 10,
        *,
        model: str = "seanmf",
        max_iter: int = 100,
        max_err: float = 1e-3,
        alpha: float = 0.1,
        beta: float = 0.0,
        random_state: int | None = 0,
        min_count: int = 1,
        max_features: int = 2000,
        tokenized: bool = False,
        remove_stop_words: bool = True,
        verbose: bool = False,
    ):
        self.n_topics = positive_integer(n_topics, "n_topics")
        self.max_iter = positive_integer(max_iter, "max_iter")
        self.min_count = positive_integer(min_count, "min_count")
        self.max_features = positive_integer(max_features, "max_features")
        if model not in {"seanmf", "nmf"}:
            raise ValueError("model must be 'seanmf' or 'nmf'")
        self.model = model
        self.max_err = nonnegative_float(max_err, "max_err")
        self.alpha = nonnegative_float(alpha, "alpha")
        self.beta = nonnegative_float(beta, "beta")
        self.random_state = seed(random_state)
        self.tokenized, self.remove_stop_words = tokenized, remove_stop_words
        self.verbose = verbose

    def fit(self, documents: Iterable[str]) -> "SeaNMF":
        """Fit one topic model; preserve the input order, including empty documents."""
        docs, vocabulary, counts = prepare_documents(
            documents,
            min_count=self.min_count,
            max_features=self.max_features,
            tokenized=self.tokenized,
            remove_stop_words=self.remove_stop_words,
        )
        self.fit_prepared(docs, vocabulary, counts=counts)
        self.preprocessing_ = {
            "min_count": self.min_count,
            "max_features": self.max_features,
            "tokenized": self.tokenized,
            "remove_stop_words": self.remove_stop_words and not self.tokenized,
        }
        return self

    def fit_transform(self, documents: Iterable[str]) -> np.ndarray:
        """Fit the model and return one topic-weight row per input document."""
        return self.fit(documents).document_topics_

    def fit_prepared(
        self,
        docs: Iterable[Sequence[int]],
        vocabulary: Sequence[str],
        *,
        counts: Sequence[int] | None = None,
    ) -> "SeaNMF":
        """Fit already-tokenized integer documents using the given vocabulary order."""
        vocabulary = list(vocabulary)
        if (
            not vocabulary
            or any(
                not isinstance(word, str) or not word or any(char.isspace() for char in word)
                for word in vocabulary
            )
            or len(set(vocabulary)) != len(vocabulary)
        ):
            raise ValueError("vocabulary must contain unique, nonempty words without whitespace")
        docs = [list(row) for row in docs]
        matrix = term_document_matrix(docs, len(vocabulary))
        if counts is None:
            counts = matrix.sum(axis=1).astype(int).tolist()
        if len(counts) != len(vocabulary):
            raise ValueError("counts must have one value per vocabulary entry")
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 0
            for value in counts
        ):
            raise ValueError("counts must contain nonnegative integers")
        options = dict(
            n_topic=self.n_topics,
            max_iter=self.max_iter,
            max_err=self.max_err,
            random_state=self.random_state,
            verbose=self.verbose,
        )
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
        self.n_iter_ = solver.n_iter_
        self.loss_ = float(solver.nmf_loss())
        self.preprocessing_ = None
        self._docs, self._counts = docs, list(counts)
        return self

    def _require_fitted(self):
        if not hasattr(self, "components_"):
            raise ValueError("fit the model before requesting topics or saving results")

    def get_topics(self, n_words: int = 10) -> list[list[str]]:
        """Return a list of word lists, ordered by decreasing weight per topic."""
        self._require_fitted()
        positive_integer(n_words, "n_words")
        return [
            [self.vocabulary_[index] for index in weights.argsort()[::-1][:n_words]]
            for weights in self.components_
        ]

    def save(
        self, output_dir: str | Path = "results", *, n_words: int = 10, overwrite: bool = False
    ) -> Path:
        """Save results, refusing to replace generated files unless overwrite=True."""
        self._require_fitted()
        topics = self.get_topics(n_words)
        output = Path(output_dir)
        remove = ("Wc.txt",) if self.context_topics_ is None else ()
        with staged_output(output, RESULT_FILES, overwrite=overwrite, remove=remove) as staging:
            self._write_results(staging, topics)
        return output

    def _write_results(self, output, topics):
        write_prepared(
            self._docs,
            self.vocabulary_,
            self._counts,
            output / "doc_term_mat.txt",
            output / "vocab.txt",
        )
        np.savetxt(output / "W.txt", self.components_.T)
        np.savetxt(output / "H.txt", self.document_topics_)
        if self.context_topics_ is not None:
            np.savetxt(output / "Wc.txt", self.context_topics_)
        topic_records = [{"topic": i + 1, "words": words} for i, words in enumerate(topics)]
        (output / "topics.json").write_text(
            json.dumps(topic_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (output / "topics.txt").write_text(
            "".join(f"Topic {i + 1}: {' '.join(words)}\n" for i, words in enumerate(topics)),
            encoding="utf-8",
        )
        metadata = {
            "version": __version__,
            "model": self.model,
            "n_topics": self.n_topics,
            "n_documents": len(self._docs),
            "n_terms": len(self.vocabulary_),
            "max_iter": self.max_iter,
            "max_err": self.max_err,
            "alpha": self.alpha,
            "beta": self.beta,
            "random_state": self.random_state,
            "preprocessing": self.preprocessing_,
            "n_iter": self.n_iter_,
            "loss": self.loss_,
        }
        (output / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
