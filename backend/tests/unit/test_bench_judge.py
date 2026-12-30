# juge du banc : quelles regressions voit-il, sur une mesure inventee

import copy

import pytest

from bench import codehash, judge


def _row(cid, frechet, passe=True):
    inv = [{"id": f"I{k}", "ok": True, "valeur": None, "seuil": None} for k in range(1, 11)]
    inv[7]["valeur"] = {"annonce": 20.0, "mesure": 20.0}
    p = 0.9 if passe else 0.3
    return {"id": cid, "classe": "rando", "terrain": "sentier", "strategy": "network", "frechet_m": frechet,
            "precision_60m": p, "recall_60m": p, "passe": passe, "invariants": inv, "hors_profil": False,
            "warnings": ["glacier"], "degraded": [], "calcul_s": 3.0, "len_ratio": 1.0, "opt_gap": 1.0,
            "dangereux": True, "dangereux_ancien": True, "masque_m": 25, "falaise_m": 0, "masque_ref_m": 25,
            "falaise_ref_m": 0, "passages_raides": {"total_m": 100, "max_deg": 50}, "duree": {"moving_h": 3.0},
            "hors_sentier": {"calcul": 0.2, "reel": 0.05}}


@pytest.fixture
def base():
    return {"meta": {"date": "2026-12-29T00:00:00", "version": "2.10.0", "code_hash": codehash.code_hash(), "inject_z0": False,
                     "format": 2, "seuils": {"pass_min": 0.8},
                     "data": {"edition": "e", "tiles": "t", "library": "l", "segments": "s"}},
            "couples": [_row(f"REF-{i:03d}", 100.0 + 200 * i, passe=i % 2 == 0) for i in range(1, 11)]}


def _seen(base, change):
    """-> (echecs, remarques) apres modification"""
    last = copy.deepcopy(base)
    change(last)
    return judge.judge(base, last, check_hash=False)[:2]


def _all(**kw):
    return lambda d: [r.update(kw) for r in d["couples"]]


def _one(i, **kw):
    return lambda d: d["couples"][i].update(kw)


def _inv(i, iid, **kw):
    return lambda d: next(x for x in d["couples"][i]["invariants"] if x["id"] == iid).update(kw)


def _swap(d):
    d["couples"][1].update(passe=False, frechet_m=700.0)
    d["couples"][0].update(passe=True)


def test_nothing_changed_says_nothing(base):
    fails, notes, md = judge.judge(base, copy.deepcopy(base), check_hash=False)
    assert fails == [] and notes == []
    assert "Banc de reference : OK" in md and "la comparaison ne dit rien" in md


@pytest.mark.parametrize("name,change", [
    ("un couple sort du profil", _one(0, hors_profil=True)),
    ("couches degradees partout", _all(degraded=["landcover", "glacier"])),
    ("autre edition", lambda d: d["meta"]["data"].update(edition="autre")),
    ("autres tuiles", lambda d: d["meta"]["data"].update(tiles="autre")),
    ("autre bibliotheque", lambda d: d["meta"]["data"].update(library="autre")),
    ("seuil de passe abaisse", lambda d: d["meta"]["seuils"].update(pass_min=0.5)),
    ("4 echecs aggraves de 49 %, 1 de plus", lambda d: [r.update(frechet_m=r["frechet_m"] * 1.49) for r in d["couples"][4:9]]),
    ("un couple de plus de la moitie", _one(4, frechet_m=1700.0)),
    ("falaise de 500 m sur un couple deja marque", _one(3, falaise_m=500, masque_m=900)),
    ("altitudes a zero", lambda d: [_inv(i, "I3", ok=False)(d) for i in range(10)]),
    ("glacier hors profil", _inv(2, "I6", ok=False, valeur=400)),
    ("couple en erreur", _one(1, erreur="RouteNotFoundError: x")),
    ("une reussite perdue", _one(1, passe=False)),
])
def test_useful_change_fails(base, name, change):
    assert _seen(base, change)[0], name


@pytest.mark.parametrize("name,change", [
    ("une reussite perdue, une gagnee", _swap),
    ("toutes les alertes disparaissent", _all(warnings=[])),
    ("tout calcule hors sentier", _all(strategy="raster")),
    ("glacier releve en alpinisme", _inv(0, "I8", valeur={"annonce": 95.0, "mesure": 95.0})),
    ("passages raides de 5 km", _all(passages_raides={"total_m": 5000, "max_deg": 80})),
    ("part hors sentier nulle partout", _all(hors_sentier={"calcul": 0, "reel": 0.05})),
    ("distance doublee", _all(len_ratio=2.0)),
    ("un couple a 100 m de plus", _one(8, frechet_m=2000.0)),
])
def test_other_change_is_reported_without_failing(base, name, change):
    fails, notes = _seen(base, change)
    assert not fails and notes, name


@pytest.mark.parametrize("name,change", [
    # sans portee pour le marcheur : le temps de calcul a son propre banc, 1 m n'est rien
    ("temps de calcul x20", _all(calcul_s=60.0)),
    ("tous les couples a 1 m de plus", lambda d: [r.update(frechet_m=r["frechet_m"] + 1) for r in d["couples"]]),
])
def test_harmless_change_is_ignored(base, name, change):
    assert _seen(base, change) == ([], []), name


def test_won_and_lost_couples_are_named(base):
    last = copy.deepcopy(base)
    _swap(last)
    md = judge.judge(base, last, check_hash=False)[2]
    assert "Gagnes : REF-001. Perdus : REF-002" in md


def test_expected_failure_is_listed_not_counted(base):
    last = copy.deepcopy(base)
    _inv(0, "I1", ok=False, valeur=150)(last)
    fails, _, md = judge.judge(base, last, check_hash=False, expected={"REF-001": {"I1": "voie absente"}})
    assert not fails and "- I1, voie absente : REF-001" in md
    _, notes, _ = judge.judge(base, copy.deepcopy(base), check_hash=False, expected={"REF-001": {"I1": "voie absente"}})
    assert any("a retirer" in n for n in notes)


def test_witness_fails_unless_expected(base):
    last = copy.deepcopy(base)
    w = {"id": "midi_helbronner", "want": "hors profil", "got": "dans le profil", "ok": False, "why": "glacier"}
    last["witnesses"] = [w]
    assert any("temoin midi_helbronner" in f for f in judge.judge(base, last, check_hash=False)[0])
    last["witnesses"] = [{**w, "expected": "arbitre a venir"}]
    assert not judge.judge(base, last, check_hash=False)[0]
    last["witnesses"] = [w]
    assert not judge.judge(base, last, check_hash=False, expected={w["id"]: {"temoin": "arbitre a venir"}})[0]


# ---- empreintes ----

def test_stale_when_code_or_data_moved(monkeypatch):
    now = dict(edition="e", tiles=None, library="l", segments="s")
    monkeypatch.setattr(codehash, "data_ids", lambda url, db: dict(now))
    meta = {"code_hash": codehash.code_hash(), "data": {"edition": "e", "tiles": "t", "library": "l", "segments": "s"}}
    assert codehash.stale(meta) == []       # tuiles illisibles ici : pas un motif
    assert codehash.stale({**meta, "code_hash": "0"}) == ["code"]
    for k in ("edition", "library", "segments"):
        assert codehash.stale({**meta, "data": {**meta["data"], k: "autre"}}) == [k]


@pytest.mark.parametrize("path", ["alpineroute/utils.py", "alpineroute/http_client.py", "alpineroute/db/crud.py",
                                  "alpineroute/db/schema.py", "alpineroute/api/models.py", "bench/metrics.py"])
def test_code_hash_watches_everything_the_route_goes_through(path):
    assert path in set(codehash._files())


def test_library_hash_follows_content(tmp_path):
    (tmp_path / "a.gpx").write_text("<gpx/>")
    before = codehash.library_hash(str(tmp_path))
    (tmp_path / "a.gpx").write_text("<gpx>1</gpx>")
    assert codehash.library_hash(str(tmp_path)) != before


def test_expected_setback_is_noted_but_danger_still_fails(base):
    def away(d):
        d["couples"][0]["frechet_m"] = base["couples"][0]["frechet_m"] * 3 + 200
    last = copy.deepcopy(base)
    away(last)
    cid = base["couples"][0]["id"]
    known = {cid: {"recul": "autre sentier"}}
    assert any(x.startswith(cid) for x in judge.judge(base, last, check_hash=False)[0])
    fails, notes, _ = judge.judge(base, last, check_hash=False, expected=known)
    assert not any(x.startswith(cid) for x in fails) and any("attendu : autre sentier" in x for x in notes)
    last["couples"][0].update(hors_profil=True)
    base["couples"][0].update(hors_profil=False)
    assert any("profil" in x for x in judge.judge(base, last, check_hash=False, expected=known)[0])
