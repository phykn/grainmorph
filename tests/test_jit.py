import os
import subprocess
import sys

from grainmorph.jit import jit


def test_compiles_when_the_cache_has_no_place():
    def double(x):
        return 2 * x

    # Numba finds no folder to cache a function that comes from no file.
    double.__code__ = double.__code__.replace(co_filename="<nowhere>")

    assert jit(double)(21) == 42


def test_import_loads_neither_numba_nor_matplotlib():
    code = "import sys, grainmorph; print({'numba', 'matplotlib'} & set(sys.modules))"
    env = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.stdout.strip() == "set()", result.stderr
