"""Check a built wheel in a disposable environment, outside the source tree.

Run after installing .[dev]:
    python scripts/check_install.py dist/seanmf-0.2.1-py3-none-any.whl
Add --wheelhouse DIR to install dependencies from local wheels without a network.
"""

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--wheelhouse", type=Path)
    args = parser.parse_args()
    wheel = args.wheel.resolve(strict=True)
    with ZipFile(wheel) as archive:
        names = set(archive.namelist())
        for required in ("seanmf/__init__.py", "seanmf/demo.txt", "seanmf/py.typed"):
            if required not in names:
                parser.error(f"wheel is missing {required}")
        if any(
            name.startswith(("tests/", "data/", "seanmf_results/", "__pycache__/"))
            or name.endswith((".pyc", ".pyo"))
            for name in names
        ):
            parser.error("wheel contains test data or generated files")
    environment = {
        key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}
    }
    with TemporaryDirectory(prefix="seanmf-install-") as folder:
        working = Path(folder)
        target = working / "environment"
        # The controlling pip installs into the target, so ensurepip is not
        # required on systems whose Python omits it.
        venv.EnvBuilder(with_pip=False).create(target)
        scripts = target / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")

        def run(*command):
            subprocess.run(list(map(str, command)), cwd=working, env=environment, check=True)

        installation = [sys.executable, "-m", "pip", "--python", str(python), "install"]
        if args.wheelhouse:
            installation += [
                "--no-index",
                "--find-links",
                str(args.wheelhouse.resolve(strict=True)),
            ]
        run(*installation, wheel)
        run(sys.executable, "-m", "pip", "--python", python, "check")
        run(
            python,
            "-I",
            "-c",
            (
                "from pathlib import Path; import sys; "
                "from importlib.metadata import version; import seanmf; "
                "assert Path(seanmf.__file__).is_relative_to(Path(sys.prefix)); "
                "assert seanmf.__version__ == version('seanmf'); "
                "model = seanmf.SeaNMF(n_topics=1, max_iter=2); "
                "assert model.fit_transform(['rocket moon', 'space moon']).shape == (2, 1)"
            ),
        )
        console = scripts / ("seanmf.exe" if os.name == "nt" else "seanmf")
        run(console, "--version")
        run(console, "demo", "--output", working / "results")
        run(python, "-I", "-m", "seanmf", "topics", working / "results", "--pmi")
    print("Installed wheel check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
