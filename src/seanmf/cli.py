"""Command-line workflows for text preparation, training, and topic inspection."""

import argparse
import logging
import sys
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import __version__
from ._output import PREPARED_FILES, RESULT_FILES, check_output, staged_output
from .api import SeaNMF
from .data import (
    calculate_PMI,
    cooccurrence,
    prepare_documents,
    read_docs,
    read_text,
    read_vocab,
    validate_docs,
    write_prepared,
)


def _positive(value):
    try:
        number = int(value)
        if number > 0:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("must be a positive integer")


def _boolean(value):
    if value.lower() in {"true", "1", "yes"}:
        return True
    if value.lower() in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("use true or false")


def _text_options(parser):
    parser.add_argument(
        "--min-count",
        type=_positive,
        default=1,
        help="minimum token frequency, inclusive (default: 1)",
    )
    parser.add_argument(
        "--max-features",
        type=_positive,
        default=2000,
        help="maximum vocabulary size (default: 2000)",
    )
    parser.add_argument(
        "--tokenized",
        action="store_true",
        help="split on whitespace; preserve case, punctuation, and stop words",
    )
    parser.add_argument(
        "--keep-stop-words",
        action="store_true",
        help="disable the built-in English stop-word filter",
    )


def _training_options(parser):
    parser.add_argument(
        "--model",
        type=str.lower,
        choices=("seanmf", "nmf"),
        default="seanmf",
        help="factorization method (default: seanmf)",
    )
    parser.add_argument(
        "--topics",
        "--n-topics",
        "--n_topics",
        dest="n_topics",
        type=_positive,
        default=10,
        help="number of topics (default: 10)",
    )
    parser.add_argument(
        "--max-iter",
        "--max_iter",
        type=_positive,
        default=100,
        help="maximum solver iterations (default: 100)",
    )
    parser.add_argument(
        "--max-err",
        "--max_err",
        type=float,
        default=1e-3,
        help="absolute loss decrease stopping threshold (default: 0.001)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help="SeaNMF context reconstruction weight (default: 0.1)",
    )
    parser.add_argument(
        "--beta", type=float, default=0.0, help="SeaNMF sparsity penalty weight (default: 0)"
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument(
        "--fix-seed", "--fix_seed", type=_boolean, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--top-words",
        type=_positive,
        default=10,
        help="words to display and save per topic (default: 10)",
    )
    parser.add_argument("--verbose", action="store_true", help="show solver iterations")


def _estimator(args, *, text=False):
    options = dict(
        n_topics=args.n_topics,
        model=args.model,
        max_iter=args.max_iter,
        max_err=args.max_err,
        alpha=args.alpha,
        beta=args.beta,
        verbose=args.verbose,
        random_state=args.seed if args.fix_seed is None else (0 if args.fix_seed else None),
    )
    if text:
        options.update(
            min_count=args.min_count,
            max_features=args.max_features,
            tokenized=args.tokenized,
            remove_stop_words=not args.keep_stop_words,
        )
    return SeaNMF(**options)


def _save_and_print(estimator, args):
    output = estimator.save(args.output, n_words=args.top_words, overwrite=args.overwrite)
    print(
        f"Trained {estimator.model}: {estimator.document_topics_.shape[0]} documents, "
        f"{len(estimator.vocabulary_)} words, {estimator.n_topics} topics"
    )
    for i, words in enumerate(estimator.get_topics(args.top_words), 1):
        print(f"Topic {i}: {' '.join(words)}")
    print(f"Results saved to {output.resolve()}")


def show_topics(parameter_file, vocab_file, *, top_words=10, corpus_file=None):
    """Display W.txt, optionally with the original pairwise PMI evaluation."""
    vocabulary = read_vocab(vocab_file)
    weights = np.loadtxt(parameter_file, ndmin=2)
    if weights.shape[0] != len(vocabulary) or weights.shape[1] == 0:
        raise ValueError("W.txt must have one row per vocabulary word and one column per topic")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("topic weights must be finite and nonnegative")
    top_indices = [column.argsort()[::-1][:top_words] for column in weights.T]
    scores = None
    if corpus_file is not None:
        docs = read_docs(corpus_file)
        validate_docs(docs, len(vocabulary))
        matrix = cooccurrence(docs, len(vocabulary), include_self=False)
        scores = [calculate_PMI(matrix, indices) for indices in top_indices]
        print(f"Average PMI={np.mean(scores)}")
    for i, indices in enumerate(top_indices):
        score = f" (PMI={scores[i]:.4f})" if scores is not None else ""
        print(f"Topic {i + 1}{score}: {' '.join(vocabulary[index] for index in indices)}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="seanmf", description="Find topics in short texts. Start with: seanmf demo"
    )
    parser.add_argument("--version", action="version", version=f"seanmf {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    run = commands.add_parser("run", help="prepare text, train, and save topics in one step")
    run.add_argument("text_file", type=Path, help="UTF-8 file, one document per line")
    run.add_argument("--output", "-o", type=Path, default=Path("results"))
    run.add_argument("--overwrite", action="store_true", help="replace existing generated results")
    _text_options(run)
    _training_options(run)

    demo = commands.add_parser("demo", help="run a small bundled example; no download needed")
    demo.add_argument("--output", "-o", type=Path, default=Path("seanmf-demo"))
    demo.add_argument("--overwrite", action="store_true", help="replace existing generated results")
    _text_options(demo)
    _training_options(demo)
    demo.set_defaults(n_topics=3)

    prepare = commands.add_parser("prepare", help="create vocabulary and token-ID documents")
    prepare.add_argument("text_file", type=Path)
    prepare.add_argument("--output", "-o", type=Path, default=Path("results"))
    prepare.add_argument("--overwrite", action="store_true", help="replace existing prepared files")
    _text_options(prepare)

    train = commands.add_parser("train", help="train on existing token-ID and vocabulary files")
    train.add_argument("--corpus-file", "--corpus_file", type=Path, required=True)
    train.add_argument("--vocab-file", "--vocab_file", type=Path, required=True)
    train.add_argument("--output", "-o", type=Path, default=Path("results"))
    train.add_argument(
        "--overwrite", action="store_true", help="replace existing generated results"
    )
    _training_options(train)

    topics = commands.add_parser("topics", help="display topics from a saved results directory")
    topics.add_argument("results", nargs="?", type=Path, default=Path("results"))
    topics.add_argument("--top-words", type=_positive, default=10)
    topics.add_argument("--pmi", action="store_true", help="also calculate pairwise PMI")
    return parser


@contextmanager
def _solver_logging(verbose):
    """Route CLI progress to stderr without configuring the root logger."""
    if not verbose:
        yield
        return
    logger = logging.getLogger("seanmf")
    previous_level, previous_propagate = logger.level, logger.propagate
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate


def _execute(args):
    if args.command in {"run", "demo", "train"}:
        check_output(args.output, RESULT_FILES, overwrite=args.overwrite)
    if args.command in {"run", "demo"}:
        estimator = _estimator(args, text=True)
        documents = (
            files("seanmf").joinpath("demo.txt").read_text(encoding="utf-8").splitlines()
            if args.command == "demo"
            else read_text(args.text_file)
        )
        estimator.fit(documents)
        _save_and_print(estimator, args)
    elif args.command == "prepare":
        check_output(args.output, PREPARED_FILES, overwrite=args.overwrite)
        docs, vocabulary, counts = prepare_documents(
            read_text(args.text_file),
            min_count=args.min_count,
            max_features=args.max_features,
            tokenized=args.tokenized,
            remove_stop_words=not args.keep_stop_words,
        )
        with staged_output(args.output, PREPARED_FILES, overwrite=args.overwrite) as staging:
            write_prepared(
                docs, vocabulary, counts, staging / "doc_term_mat.txt", staging / "vocab.txt"
            )
        print(
            f"Prepared {len(docs)} documents and {len(vocabulary)} words in {args.output.resolve()}"
        )
    elif args.command == "train":
        estimator = _estimator(args)
        estimator.fit_prepared(read_docs(args.corpus_file), read_vocab(args.vocab_file))
        _save_and_print(estimator, args)
    elif args.command == "topics":
        show_topics(
            args.results / "W.txt",
            args.results / "vocab.txt",
            top_words=args.top_words,
            corpus_file=args.results / "doc_term_mat.txt" if args.pmi else None,
        )


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        with _solver_logging(getattr(args, "verbose", False)):
            _execute(args)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    except MemoryError:
        parser.error("not enough memory; reduce --max-features or use a smaller corpus")
    except KeyboardInterrupt:
        print("seanmf: interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
