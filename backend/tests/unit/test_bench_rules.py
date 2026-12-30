# comparaison des trois regles : reprise apres une panne, tableau, test des signes
import json

import pytest

from bench import rules


def _row(cid, frechet, passe=False, out=False, classe="alpinisme", terrain="sentier"):
    return dict(id=cid, classe=classe, frechet_m=frechet, len_route_m=1000 + frechet, passe=passe, hors_profil=out,
                terrain=terrain, invariants=[], calcul_s=1.0)


def test_out_of_profile_is_not_a_success():
    t = rules.table({"arbitre": [_row("a", 10, True), _row("b", 10, True, out=True), {"id": "c", "erreur": "x"}]})["arbitre"]
    assert (t["total"]["n"], t["total"]["passes"], t["errors"]) == (2, 1, 1)
    assert t["sentier"]["low"] < 0.5 < t["sentier"]["high"]


def test_signs_count_only_real_moves():
    before = [_row("a", 100), _row("b", 100), _row("c", 100), _row("d", 100)]
    s = rules.signs(before, [_row("a", 20), _row("b", 100), _row("c", 130), _row("d", 300)])
    assert (s["better"], s["worse"], s["changed"]) == (["a"], ["d"], 3) and s["p"] == 1.0


def test_journal_resumes_only_with_the_same_code(tmp_path):
    path = str(tmp_path / "j.jsonl")
    assert rules._journal(path, {"code": "a"}) == {}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"regle": "avant", "id": "x"}) + "\n" + '{"regle": "avant", "id": "coupe')     # panne en ecrivant
    assert list(rules._journal(path, {"code": "a"})) == [("avant", "x")]
    with pytest.raises(SystemExit):
        rules._journal(path, {"code": "b"})
