"""Make the repository importable no matter how pytest is invoked.

``pytest`` (the console script) puts the *test file's* directory on
``sys.path``, not the repository root — so ``import src`` fails unless the root
is added explicitly. Several test modules do that themselves, which is why the
suite passed for months; the one that did not broke CI with
``ModuleNotFoundError: No module named 'src'`` while passing locally under
``python -m pytest`` (where the root *is* on the path).

Putting it here fixes every invocation at once and removes the per-file copies,
so nobody has to remember which files carry the incantation.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
