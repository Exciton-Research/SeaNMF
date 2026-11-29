"""Regression checks for text preparation, model use, and public CLI workflows."""

import importlib
import io
import json
import logging
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from seanmf import NMF, SeaNMF, SeaNMFL1
from seanmf.cli import main, show_topics
from seanmf.data import (
    calculate_PMI,
    cooccurrence,
    positive_pmi,
    prepare_documents,
    read_docs,
    read_text,
    read_vocab,
    write_prepared,
)

DOCUMENTS = [
    "space rocket moon satellite",
    "astronauts rocket space moon",
    "football team goal match",
    "football coach team stadium",
]


class DataTests(unittest.TestCase):
    def test_utf8_last_line_and_blank_document_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            text = folder / "input.txt"
            text.write_text("\ufeffCafé café!\n\nRocket", encoding="utf-8")
            docs, vocab, counts = prepare_documents(read_text(text))
            self.assertEqual(vocab, ["café", "rocket"])
            self.assertEqual(docs, [[0, 0], [], [1]])
            write_prepared(docs, vocab, counts, folder / "docs", folder / "vocab")
            self.assertEqual(read_docs(folder / "docs"), docs)
            self.assertEqual(read_vocab(folder / "vocab"), vocab)
            (folder / "docs").write_text("0 1", encoding="utf-8")
            (folder / "vocab").write_text("café 2\nrocket 1", encoding="utf-8")
            self.assertEqual(read_docs(folder / "docs"), [[0, 1]])
            self.assertEqual(read_vocab(folder / "vocab"), vocab)

    def test_vocabulary_filter_is_inclusive_and_deterministic(self):
        docs, vocab, counts = prepare_documents(
            ["beta alpha beta alpha gamma", "gamma delta"], min_count=2, max_features=2
        )
        self.assertEqual(vocab, ["alpha", "beta"])
        self.assertEqual(counts, [2, 2])
        self.assertEqual(docs[1], [])

    def test_tokenized_mode_preserves_existing_preprocessing(self):
        _, vocab, _ = prepare_documents(["The TAG_1 tag!"], tokenized=True)
        self.assertEqual(vocab, ["TAG_1", "The", "tag!"])
        _, vocab, _ = prepare_documents(["The rocket"], remove_stop_words=False)
        self.assertEqual(vocab, ["rocket", "the"])

    def test_cooccurrence_matches_original_counting_including_repeats(self):
        docs = [[0, 0, 1], [1, 2], []]
        expected = np.zeros((4, 4))
        for row in docs:
            for first in row:
                for second in row:
                    expected[first, second] += 1
        actual = cooccurrence(docs, 4)
        np.testing.assert_array_equal(actual, expected)
        expected_ppmi = np.zeros_like(expected)
        for first in range(4):
            for second in range(4):
                if expected[first, second] > 0:
                    expected_ppmi[first, second] = max(
                        0,
                        np.log(
                            expected[first, second]
                            * expected.sum()
                            / expected[first].sum()
                            / expected[:, second].sum()
                        ),
                    )
        with np.errstate(all="raise"):
            np.testing.assert_allclose(positive_pmi(actual), expected_ppmi)
            self.assertTrue(np.isfinite(positive_pmi(np.zeros((2, 2)))).all())
            self.assertEqual(calculate_PMI(actual, [0]), 0)

    def test_empty_or_invalid_input_is_actionable(self):
        for documents in ([], [""], ["the and to"], ["123!"], "one document", [None]):
            with self.subTest(documents=documents), self.assertRaises(ValueError):
                prepare_documents(documents)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "docs"
            path.write_text("1 no\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integer token IDs"):
                read_docs(path)


class ModelTests(unittest.TestCase):
    def test_both_solvers_are_finite_reproducible_and_preserve_random_state(self):
        for algorithm in ("seanmf", "nmf"):
            with self.subTest(model=algorithm):
                np.random.seed(123)
                expected_next = np.random.random(4)
                np.random.seed(123)
                model = SeaNMF(n_topics=2, model=algorithm, max_iter=30)
                weights = model.fit_transform([*DOCUMENTS, ""])
                np.testing.assert_array_equal(np.random.random(4), expected_next)
                repeated = SeaNMF(n_topics=2, model=algorithm, max_iter=30)
                np.testing.assert_array_equal(weights, repeated.fit_transform([*DOCUMENTS, ""]))
                self.assertEqual(weights.shape, (5, 2))
                self.assertEqual(model.components_.shape, (2, len(model.vocabulary_)))
                self.assertTrue(np.isfinite(weights).all())
                self.assertTrue((weights >= 0).all())
                self.assertTrue((model.components_ >= 0).all())

    def test_more_iterations_reduce_reconstruction_loss(self):
        for algorithm in ("seanmf", "nmf"):
            with self.subTest(model=algorithm):
                one = SeaNMF(n_topics=2, model=algorithm, max_iter=1).fit(DOCUMENTS)
                many = SeaNMF(n_topics=2, model=algorithm, max_iter=30).fit(DOCUMENTS)
                vocabulary = one.vocabulary_
                matrix = np.array(
                    [[doc.lower().split().count(word) for word in vocabulary] for doc in DOCUMENTS]
                )
                initial = np.linalg.norm(matrix - one.document_topics_ @ one.components_)
                final = np.linalg.norm(matrix - many.document_topics_ @ many.components_)
                self.assertLess(final, initial)

    def test_single_word_single_topic_and_unused_vocabulary(self):
        with np.errstate(all="raise"):
            model = SeaNMF(n_topics=1).fit_prepared([[0], []], ["rocket", "unused"])
        self.assertEqual(model.document_topics_.shape, (2, 1))
        self.assertTrue(np.isfinite(model.components_).all())
        with tempfile.TemporaryDirectory() as folder:
            SeaNMF(n_topics=1).fit(["rocket"]).save(folder)
            output = io.StringIO()
            with redirect_stdout(output):
                show_topics(
                    Path(folder) / "W.txt",
                    Path(folder) / "vocab.txt",
                    corpus_file=Path(folder) / "doc_term_mat.txt",
                )
            self.assertIn("Topic 1", output.getvalue())
            self.assertIn("PMI=0.0000", output.getvalue())

    def test_save_outputs_and_prepared_training_roundtrip(self):
        model = SeaNMF(n_topics=2).fit(DOCUMENTS)
        with tempfile.TemporaryDirectory() as folder:
            output = model.save(folder, n_words=3)
            self.assertEqual(len(json.loads((output / "topics.json").read_text())), 2)
            self.assertEqual(json.loads((output / "metadata.json").read_text())["n_documents"], 4)
            np.testing.assert_allclose(np.loadtxt(output / "H.txt"), model.document_topics_)
            np.testing.assert_allclose(np.loadtxt(output / "W.txt"), model.components_.T)
            repeated = SeaNMF(n_topics=2).fit_prepared(
                read_docs(output / "doc_term_mat.txt"), read_vocab(output / "vocab.txt")
            )
            np.testing.assert_array_equal(repeated.components_, model.components_)
            self.assertTrue((output / "Wc.txt").exists())
            SeaNMF(n_topics=2, model="nmf").fit(DOCUMENTS).save(output, overwrite=True)
            self.assertFalse((output / "Wc.txt").exists())

    def test_validation_before_training(self):
        for options in (
            {"n_topics": 0},
            {"n_topics": True},
            {"max_iter": -1},
            {"max_err": float("nan")},
            {"alpha": -1},
            {"beta": float("inf")},
            {"random_state": -1},
            {"random_state": 2**32},
            {"min_count": 0},
            {"max_features": 0},
            {"model": "other"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SeaNMF(**options)
        for docs in ([[2]], [[-1]], [[]], []):
            with self.subTest(docs=docs), self.assertRaises(ValueError):
                SeaNMF().fit_prepared(docs, ["a", "b"])
        with self.assertRaisesRegex(ValueError, "fit the model"):
            SeaNMF().get_topics()

    def test_saved_results_are_protected_and_unrelated_files_survive_overwrite(self):
        model = SeaNMF(n_topics=2).fit(DOCUMENTS)
        with tempfile.TemporaryDirectory() as folder:
            output = model.save(folder)
            note = output / "notes.txt"
            note.write_text("keep this", encoding="utf-8")
            original = {path.name: path.read_bytes() for path in output.iterdir()}
            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                SeaNMF(n_topics=1).fit(DOCUMENTS).save(output)
            self.assertEqual(original, {path.name: path.read_bytes() for path in output.iterdir()})
            SeaNMF(n_topics=1).fit(DOCUMENTS).save(output, overwrite=True)
            self.assertEqual(note.read_text(encoding="utf-8"), "keep this")
            self.assertEqual(json.loads((output / "metadata.json").read_text())["n_topics"], 1)

    def test_serialization_failure_does_not_modify_existing_results(self):
        model = SeaNMF(n_topics=2).fit(DOCUMENTS)
        with tempfile.TemporaryDirectory() as folder:
            output = model.save(folder)
            original = {path.name: path.read_bytes() for path in output.iterdir()}
            existing_staging = set(output.parent.glob(".seanmf-*"))
            with patch("seanmf.api.json.dumps", side_effect=ValueError("serialization failed")):
                with self.assertRaisesRegex(ValueError, "serialization failed"):
                    model.save(output, overwrite=True)
            self.assertEqual(original, {path.name: path.read_bytes() for path in output.iterdir()})
            self.assertEqual(set(output.parent.glob(".seanmf-*")), existing_staging)

    def test_output_directory_collision_is_detected_before_any_replacement(self):
        model = SeaNMF(n_topics=2).fit(DOCUMENTS)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "W.txt").write_text("existing", encoding="utf-8")
            (output / "metadata.json").mkdir()
            with self.assertRaises(IsADirectoryError):
                model.save(output, overwrite=True)
            self.assertEqual((output / "W.txt").read_text(), "existing")

    def test_prepared_metadata_does_not_claim_text_preprocessing(self):
        model = SeaNMF(n_topics=1).fit_prepared([[0, 1]], ["Moon", "Rocket"])
        with tempfile.TemporaryDirectory() as folder:
            model.save(folder)
            metadata = json.loads((Path(folder) / "metadata.json").read_text())
            self.assertIsNone(metadata["preprocessing"])
            self.assertGreater(metadata["n_iter"], 0)
            self.assertTrue(np.isfinite(metadata["loss"]))

    def test_library_progress_uses_logging_and_keeps_root_configuration(self):
        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        stdout = io.StringIO()
        with redirect_stdout(stdout), self.assertLogs("seanmf.model", level="INFO") as logs:
            SeaNMF(n_topics=2, verbose=True).fit(DOCUMENTS)
        self.assertEqual(stdout.getvalue(), "")
        self.assertTrue(any("Step=" in message for message in logs.output))
        self.assertEqual(root.handlers, handlers)
        self.assertEqual(root.level, level)

    def test_lowlevel_initialization_does_not_modify_caller_arrays(self):
        matrix = np.array([[2.0, 1.0], [1.0, 3.0]])
        context = np.eye(2)
        word = np.array([[1.0, 2.0], [3.0, 4.0]])
        document = np.array([[4.0, 3.0], [2.0, 1.0]])
        copies = [array.copy() for array in (matrix, context, word, document)]
        NMF(matrix, IW=word, IH=document, rand_init=False, n_topic=2, max_iter=2)
        SeaNMFL1(
            matrix, context, IW1=word, IW2=word, IH=document, rand_init=False, n_topic=2, max_iter=2
        )
        for actual, original in zip((matrix, context, word, document), copies, strict=True):
            np.testing.assert_array_equal(actual, original)

    def test_lowlevel_invalid_inputs_have_clear_errors(self):
        for invalid in ([], [1, 2], [[-1]], [[float("nan")]]):
            with self.subTest(matrix=invalid), self.assertRaises(ValueError):
                NMF(invalid)
        with self.assertRaisesRegex(ValueError, "shape"):
            SeaNMFL1(np.ones((2, 3)), np.ones((3, 3)))
        with self.assertRaisesRegex(ValueError, "zero columns"):
            NMF(
                np.ones((2, 2)), IW=np.zeros((2, 1)), IH=np.ones((2, 1)), n_topic=1, rand_init=False
            )


class CLITests(unittest.TestCase):
    def invoke(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(list(map(str, args))), 0)
        return output.getvalue()

    def test_demo_and_topic_inspection(self):
        with tempfile.TemporaryDirectory() as folder:
            output = self.invoke("demo", "--output", folder)
            self.assertIn("18 documents", output)
            self.assertIn("Topic 3", self.invoke("topics", folder, "--pmi"))
            self.assertEqual(len(list(Path(folder).glob("*.txt"))), 6)

    def test_text_run_and_prepare_train_agree(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            text = folder / "text.txt"
            text.write_text("\n".join(DOCUMENTS), encoding="utf-8")
            self.invoke("run", text, "--topics", 2, "--output", folder / "direct")
            self.invoke("prepare", text, "--output", folder / "prepared")
            self.invoke(
                "train",
                "--corpus_file",
                folder / "prepared/doc_term_mat.txt",
                "--vocab_file",
                folder / "prepared/vocab.txt",
                "--n_topics",
                2,
                "--fix_seed",
                "True",
                "--output",
                folder / "trained",
            )
            np.testing.assert_array_equal(
                np.loadtxt(folder / "direct/W.txt"), np.loadtxt(folder / "trained/W.txt")
            )

    def test_cli_errors_do_not_emit_tracebacks_or_partial_results(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            text = folder / "empty.txt"
            text.write_text("the and to", encoding="utf-8")
            for arguments in (
                ["run", str(text)],
                ["run", str(folder / "missing")],
                ["demo", "--topics", "0"],
                ["demo", "--alpha", "nan"],
            ):
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    main([*arguments, "--output", str(folder / "out")])
                self.assertEqual(error.exception.code, 2)
                self.assertNotIn("Traceback", stderr.getvalue())
                self.assertFalse((folder / "out").exists())

    def test_legacy_scripts_are_import_safe(self):
        process = subprocess.run(
            [sys.executable, "-c", "import train, data_process, vis_topic, model, utils"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout, "")

    def test_legacy_preprocessing_retains_strict_threshold(self):
        legacy = importlib.import_module("data_process")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            text = folder / "input"
            text.write_text("Keep Keep Keep Drop Drop", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                legacy.main(
                    [
                        "--text_file",
                        str(text),
                        "--vocab_min_count",
                        "2",
                        "--corpus_file",
                        str(folder / "corpus"),
                        "--vocab_file",
                        str(folder / "vocab"),
                    ]
                )
            self.assertEqual(read_vocab(folder / "vocab"), ["Keep"])

    def test_cli_refuses_existing_results_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            self.invoke("demo", "--output", folder)
            with patch("seanmf.cli.SeaNMF.fit") as fit:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    main(["demo", "--output", folder])
                self.assertEqual(error.exception.code, 2)
                fit.assert_not_called()
            self.invoke("demo", "--output", folder, "--overwrite")

    def test_prepare_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            text = folder / "text"
            text.write_text("rocket moon", encoding="utf-8")
            self.invoke("prepare", text, "--output", folder / "prepared")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["prepare", str(text), "--output", str(folder / "prepared")])
            self.invoke("prepare", text, "--output", folder / "prepared", "--overwrite")

    def test_verbose_cli_writes_progress_to_stderr_and_restores_logging(self):
        logger = logging.getLogger("seanmf")
        handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()) as stderr:
            output = self.invoke("demo", "--output", folder, "--verbose")
        self.assertIn("Step=", stderr.getvalue())
        self.assertNotIn("Step=", output)
        self.assertEqual(logger.handlers, handlers)
        self.assertEqual(logger.level, level)
        self.assertEqual(logger.propagate, propagate)

    def test_keyboard_interrupt_has_no_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch("seanmf.cli.SeaNMF.fit", side_effect=KeyboardInterrupt):
                with redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(main(["demo", "--output", folder]), 130)
            self.assertIn("interrupted", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
