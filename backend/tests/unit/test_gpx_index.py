# index des traces du depot : pas de trace sans origine ni licence
import datetime
import json
import pathlib

import pytest

GPX = pathlib.Path(__file__).parents[3] / "data" / "gpx"
ORIGIN = ("author", "added", "source", "license")


def missing(entry):
    return [k for k in ORIGIN if not str(entry.get(k) or "").strip()]


def test_every_trace_has_its_origin():
    entries = json.loads((GPX / "index.json").read_text(encoding="utf-8"))
    assert {e["gpx_file"]: missing(e) for e in entries if missing(e)} == {}
    for e in entries:
        assert e["license"] == "CC-BY-SA-4.0"        # celle de data/gpx/LICENSE
        datetime.date.fromisoformat(e["added"])
    indexed = {e["gpx_file"] for e in entries}
    assert indexed == {p.relative_to(GPX).as_posix() for p in GPX.rglob("*.gpx")}


@pytest.mark.parametrize("field", ORIGIN)
def test_a_missing_field_is_seen(field):
    entry = dict.fromkeys(ORIGIN, "x")
    assert missing({**entry, field: " "}) == [field]
