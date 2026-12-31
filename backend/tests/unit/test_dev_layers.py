import json
import os

import numpy as np

from alpineroute.api.layers import _ramp

TOKENS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "frontend", "src", "design", "tokens.json")


def test_ramp_suit_la_legende():
    with open(TOKENS, encoding="utf-8") as f:
        overlay = json.load(f)["overlay"]
    rgba = _ramp(np.array([[0.0, 0.5, 1.0, np.nan]]), np.array([[True, True, True, False]]))[0]
    got = ["#%02x%02x%02x" % tuple(px[:3]) for px in rgba[:3]]
    assert got == [overlay["scaleLow"], overlay["scaleMid"], overlay["scaleHigh"]]
    assert rgba[3][3] == 0      # hors donnees : transparent
