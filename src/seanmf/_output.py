"""Stage generated files and require explicit permission to replace prior results."""

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

PREPARED_FILES = ("doc_term_mat.txt", "vocab.txt")
RESULT_FILES = (
    *PREPARED_FILES,
    "W.txt",
    "H.txt",
    "Wc.txt",
    "topics.txt",
    "topics.json",
    "metadata.json",
)


def check_output(output: str | Path, names: Sequence[str], *, overwrite: bool = False) -> Path:
    output = Path(output)
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"output is not a directory: {output}")
    for name in names:
        if (output / name).is_dir():
            raise IsADirectoryError(f"expected an output file, found a directory: {output / name}")
    collisions = [name for name in names if (output / name).exists()]
    if collisions and not overwrite:
        raise FileExistsError(
            f"output already contains generated files: {output}; "
            "choose another directory or explicitly enable overwrite "
            "(--overwrite in the CLI, overwrite=True in Python)"
        )
    return output


@contextmanager
def staged_output(
    output: str | Path, names: Sequence[str], *, overwrite: bool = False, remove: Sequence[str] = ()
) -> Iterator[Path]:
    """Finish serialization before replacing files; retain unrelated user files.

    Each file replacement is atomic on the same filesystem. The directory as a
    whole is not transactional, so concurrent writers must use separate paths.
    """
    output = check_output(output, names, overwrite=overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".seanmf-", dir=output.parent) as folder:
        staging = Path(folder)
        yield staging
        check_output(output, names, overwrite=overwrite)
        output.mkdir(parents=True, exist_ok=True)
        for name in names:
            if (staging / name).exists():
                os.replace(staging / name, output / name)
        for name in remove:
            (output / name).unlink(missing_ok=True)
