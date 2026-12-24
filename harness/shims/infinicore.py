"""Compatibility shim exposing `infinilm._core` as `infinicore`.

Some upstream scripts (e.g. examples/bench.py) still `import infinicore`
although the standalone extension was removed. Putting this directory on
PYTHONPATH lets those scripts work unchanged without modifying the repo.
"""

import sys

import infinilm._core as _core

sys.modules[__name__] = _core
