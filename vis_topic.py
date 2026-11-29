"""Compatibility entry point for topic display and pairwise PMI evaluation."""

import argparse

from seanmf.cli import show_topics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus_file", default="data/doc_term_mat.txt")
    parser.add_argument("--vocab_file", default="data/vocab.txt")
    parser.add_argument("--par_file", default="seanmf_results/W.txt")
    args = parser.parse_args(argv)
    try:
        show_topics(args.par_file, args.vocab_file, corpus_file=args.corpus_file)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
