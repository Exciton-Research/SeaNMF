# SeaNMF

Find topics in short texts with semantic-assisted nonnegative matrix factorization.
Give SeaNMF a text file with one document per line; it prepares the text, trains
the model, and saves readable topics in one command.

## Install and try it

Requires **Python 3.10 or newer**. NumPy is the only runtime dependency and is
installed automatically. No GPU, language model, or tokenizer download is needed.

Create an isolated environment, activate it, and install:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install "git+https://github.com/Exciton-Research/SeaNMF.git"
seanmf demo
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` for activation. On systems
where the Python command is `python3`, use that instead. On Debian or Ubuntu, a
missing `venv`/`ensurepip` module may require the matching `python3-venv` system
package first. Installing from GitHub requires Git.

If you already downloaded or cloned the repository, run this inside it instead
of the GitHub install command:

```sh
python -m pip install .
seanmf demo
```

The bundled demo runs offline after installation and writes to `seanmf-demo/`.
It produces topics like these:

```text
Topic 1: football team coach match goal ...
Topic 2: space satellite rocket moon stars ...
Topic 3: fresh pasta tomato kitchen sauce ...
```

Use `python -m seanmf` anywhere you would use `seanmf` if the command is not on
your PATH. On systems where the Python command is `python3`, use that instead.

## Run on your text

Save UTF-8 text as `documents.txt`, **one document per line**:

```text
The spacecraft launched a satellite into orbit.
The football team won the match with a late goal.
The chef cooked fresh pasta with tomato sauce.
```

Use enough documents for the topics you want to discover, then run:

```sh
seanmf run documents.txt --topics 3 --output results
```

By default, SeaNMF lowercases text, extracts Unicode words, removes a small
built-in list of English stop words, and keeps up to 2,000 words. No files or
source code need editing. To use an existing whitespace-tokenized corpus with
your own preprocessing, add `--tokenized`; this preserves case, punctuation, and
stop words. For other languages, `--keep-stop-words` disables the English filter.
Languages that require word segmentation should use an external tokenizer and
`--tokenized`.

Useful options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--topics` | `10` | Number of topics (`demo` defaults to 3) |
| `--top-words` | `10` | Words displayed and saved per topic |
| `--min-count` | `1` | Keep words appearing at least this many times |
| `--max-features` | `2000` | Limit vocabulary size |
| `--max-iter` | `100` | Maximum training iterations |
| `--seed` | `0` | Reproducible random initialization |
| `--model` | `seanmf` | Choose `seanmf` or ordinary `nmf` |
| `--verbose` | off | Print solver iterations |
| `--overwrite` | off | Explicitly replace existing generated files |

For example:

```sh
seanmf run documents.txt --topics 5 --min-count 2 --max-iter 200
seanmf topics results
seanmf topics results --top-words 5 --pmi
seanmf run --help
```

Results include:

| File | Contents |
| --- | --- |
| `topics.txt`, `topics.json` | Top words for each topic |
| `W.txt` | Word-topic weights: vocabulary × topics |
| `H.txt` | Document-topic weights: documents × topics |
| `Wc.txt` | Context-word weights, for SeaNMF only |
| `vocab.txt` | Vocabulary in matrix row order, with token counts |
| `doc_term_mat.txt` | Token-ID documents; repeated IDs retain word counts |
| `metadata.json` | Model settings and corpus dimensions |

Weights are nonnegative and are not probabilities. Blank lines keep their
document positions. Existing results are protected by default. Use a different
`--output` to keep separate runs, or add `--overwrite` to replace generated files.
Unrelated files in the directory are retained. Files are serialized in a staging
directory before replacement; concurrent runs should use separate output paths.

The original solvers use dense matrices. SeaNMF's word-context matrix grows
quadratically with vocabulary size; a single 2,000 × 2,000 float64 matrix uses
about 32 MB, and training needs several matrices. Reduce `--max-features` for
limited memory or use a smaller corpus. This implementation is intended for
small to medium corpora.

## Use from Python

```python
from seanmf import SeaNMF

documents = [
    "space satellite rocket moon",
    "rocket astronauts orbit satellite",
    "football team match goal",
    "football coach team stadium",
]

model = SeaNMF(n_topics=2, random_state=0)
document_topics = model.fit_transform(documents)
print(model.get_topics(n_words=4))
model.save("results")
```

`document_topics` has shape `(n_documents, n_topics)`, `model.components_` has
shape `(n_topics, n_words)`, and `model.vocabulary_` gives the word order.
`model.n_iter_` reports completed iterations and `model.loss_` gives the final
objective value. `fit()` returns the fitted model. Use
`model.save("results", overwrite=True)` to replace a previous run. The package
trains on the supplied corpus;
inference for new documents is not implemented.

The original low-level `SeaNMFL1` and `NMF` classes remain available from
`seanmf` and `seanmf.model` for callers who already have matrices.
Initial factor arrays are copied and validated. Seeded initialization retains
the original solver's random sequence without changing NumPy's global state.
Library progress uses the `seanmf.model` logger when `verbose=True`; configure
logging in your application to display it. The CLI's `--verbose` sends progress
to stderr. Importing the package does not configure the root logger.

## Prepared data and original scripts

To prepare once and train separately:

```sh
seanmf prepare documents.txt --output prepared
seanmf train --corpus-file prepared/doc_term_mat.txt --vocab-file prepared/vocab.txt --topics 3 --output results
```

Prepared corpus files contain zero-based vocabulary IDs separated by whitespace,
one document per line. Vocabulary files contain one word per line, optionally
followed by its count. Every ID must refer to a vocabulary row.

The original repository scripts still work after installation, including their
underscore-style arguments:

```sh
python data_process.py --text_file data/data.txt
python train.py --n_topics 20 --output results --overwrite
python vis_topic.py --par_file results/W.txt
```

`data_process.py` retains the original **strictly greater than** frequency
threshold (`--vocab_min_count 3` keeps counts of 4 or more). The new CLI's
`--min-count` is inclusive. Importing the scripts no longer starts training or
parses command-line arguments.

## Local development and validation

The package uses a `src/` layout: install it before running tests or the original
scripts. In an activated virtual environment:

```sh
python -m pip install -e ".[dev]"
python -m ruff check .
python -m ruff format --check .
python -m unittest discover -s tests -v
```

Build distributable artifacts with the standard Python packaging tools described
in the [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/):

```sh
python -m build
python -m twine check dist/seanmf-0.2.1*
python scripts/check_install.py dist/seanmf-0.2.1-py3-none-any.whl
```

The install check creates a temporary virtual environment, installs the wheel
and its dependencies, and verifies the API, console command, bundled demo, and
`python -m seanmf` from outside the checkout. It also checks that package metadata
and the runtime version agree. Use `--wheelhouse DIR` for offline dependencies.
These checks run locally; the repository does not use workflow files.

The version is defined once in `src/seanmf/_version.py`. The distribution includes
the demo and type information; research datasets and saved matrices stay outside
the installed package.

## Paper and license

Tian Shi, Kyeongpil Kang, Jaegul Choo, and Chandan K. Reddy.
"Short-Text Topic Modeling via Non-negative Matrix Factorization Enriched with
Local Word-Context Correlations." WWW 2018, Lyon, France.
[Paper](http://dmkd.cs.vt.edu/papers/WWW18.pdf).

Licensed under [GPL v3](LICENSE).
