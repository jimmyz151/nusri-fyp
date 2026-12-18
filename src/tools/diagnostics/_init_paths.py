"""Path shim for scripts under ``src/tools/diagnostics/``.

Adds ``src/`` to ``sys.path`` so diagnostic scripts can run directly as
``$PY src/tools/diagnostics/<script>.py`` and still import ``tools``,
``config``, ``nets``, ``dataset``, and ``utils``.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os.path as osp
import sys


def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)


this_dir = osp.dirname(__file__)
lib_path = osp.abspath(osp.join(this_dir, '..', '..'))
add_path(lib_path)
