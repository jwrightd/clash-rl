"""The simulator's data must agree with the sourced reference tables."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_sim_data_matches_reference_tables():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_reference.py")],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert re.search(r"\b0 failed\b", out.stdout), "reference tables fail their own validation"
    m = re.search(r"compared (\d+) simulator values: (\d+) match, (\d+) MISMATCH", out.stdout)
    assert m, out.stdout[-2000:]
    assert int(m.group(1)) > 200
    assert int(m.group(3)) == 0, out.stdout[-4000:]
