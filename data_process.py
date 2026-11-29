"""Compatibility entry point for pre-tokenized input and original file formats."""

import argparse

from seanmf.data import prepare_documents, read_text, write_prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text_file", default="data/data.txt")
    parser.add_argument("--corpus_file", default="data/doc_term_mat.txt")
    parser.add_argument("--vocab_file", default="data/vocab.txt")
    parser.add_argument("--vocab_max_size", type=int, default=10000)
    parser.add_argument(
        "--vocab_min_count",
        type=int,
        default=3,
        help="keep words occurring strictly more than this count (legacy behavior)",
    )
    args = parser.parse_args(argv)
    try:
        if args.vocab_min_count < 0:
            raise ValueError("vocab_min_count must be nonnegative")
        docs, vocabulary, counts = prepare_documents(
            read_text(args.text_file),
            min_count=args.vocab_min_count + 1,
            max_features=args.vocab_max_size,
            tokenized=True,
        )
        write_prepared(docs, vocabulary, counts, args.corpus_file, args.vocab_file)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Prepared {len(docs)} documents and {len(vocabulary)} words")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
