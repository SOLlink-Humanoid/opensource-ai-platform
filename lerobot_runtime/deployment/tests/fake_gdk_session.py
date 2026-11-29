#!/usr/bin/env python3
"""Run the policy session against the fake GDK (same CLI as the real one)."""
import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
for _path in (_TESTS_DIR, _TESTS_DIR.parent / "main", _TESTS_DIR.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import fake_agibot_gdk

sys.modules["agibot_gdk"] = fake_agibot_gdk

from policy_session_agibot_g2 import main

if __name__ == "__main__":
    raise SystemExit(main())
