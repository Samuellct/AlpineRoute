# juge du banc (CI, sans reseau) : validite, ressemblance, trajets temoins, puis comparaison a la reference
#   python -m bench.judge [--baseline f] [--latest f] [--skip-hash]
# reference : la mesure de la derniere version publiee (tag git), ou baseline.json si elle n'est pas comparable
# echec : mesure perimee, autres donnees que la reference, controle de validite ou temoin en echec non attendu,
# couple qui ne calcule plus, qui sort du profil ou devient dangereux, passes en baisse, test des signes.
# le reste se signale sans faire echouer

import argparse
import json
import os
import statistics
import subprocess
import sys

from scipy.stats import binomtest

from bench.codehash import BACKEND, stale
from bench.criteria import CLIFF_RUN_M, MASK_RUN_M, failures, strata_summary, wilson_lower, worse_than_human

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
EXPECTED = os.path.join(HERE, "refset", "expected.json")
COUPLE_TOL = 1.5
MOVE_M = 50.0           # ecart de Frechet qui compte, dans un sens ou dans l'autre
ALPHA = 0.05


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _ok(row):
    return row is not None and "erreur" not in row


def _fmt(v, nd=0):
    return "-" if v is None else f"{v:.{nd}f}"


def _pct(v):
    return "-" if v is None else f"{100 * v:.0f} %"


def _get(row, *keys):
    for k in keys:
        row = (row or {}).get(k)
    return row


def _dangerous_more(b, l):
    return ((l.get("masque_m") or 0) > (b.get("masque_m") or 0) + MASK_RUN_M
            or (l.get("falaise_m") or 0) >= (b.get("falaise_m") or 0) + CLIFF_RUN_M)


def _inv_value(row, iid, key=None):
    v = next((i["valeur"] for i in row.get("invariants", []) if i["id"] == iid), None)
    return v.get(key) if key and isinstance(v, dict) else v


def _compare(b, l):
    """Un couple, de la reference a la mesure. -> (echecs, remarques)"""
    fails, notes = [], []
    fb, fl = b["frechet_m"], l["frechet_m"]
    if fl - fb > MOVE_M:
        (fails if fl > COUPLE_TOL * fb else notes).append(f"Frechet {fb:.0f} -> {fl:.0f} m")
    if l.get("hors_profil") and not b.get("hors_profil"):
        fails.append("n'a plus d'itineraire dans le profil")
    if l.get("dangereux") and _dangerous_more(b, l):
        fails.append(f"plus dangereux : {b.get('masque_m')} -> {l.get('masque_m')} m trop raides, "
                     f"falaise {b.get('falaise_m')} -> {l.get('falaise_m')} m")
    lost = sorted(set(l.get("degraded") or []) - set(b.get("degraded") or []))
    if lost:
        fails.append("calcule sans " + ", ".join(lost))
    gone = sorted(set(b.get("warnings") or []) - set(l.get("warnings") or []))
    if gone:
        notes.append("alerte disparue : " + ", ".join(gone))
    if b.get("strategy") != l.get("strategy"):
        notes.append(f"strategie {b.get('strategy')} -> {l.get('strategy')}")
    for name, was, now, tol in (
            ("glacier (%)", _inv_value(b, "I8", "mesure"), _inv_value(l, "I8", "mesure"), 10),
            ("passages raides (m)", _get(b, "passages_raides", "total_m"), _get(l, "passages_raides", "total_m"), 200),
            ("part hors sentier", _get(b, "hors_sentier", "calcul"), _get(l, "hors_sentier", "calcul"), 0.1),
            ("longueur / trace", b.get("len_ratio"), l.get("len_ratio"), 0.1),
            ("duree (h)", _get(b, "duree", "moving_h"), _get(l, "duree", "moving_h"), 0.5)):
        if was is not None and now is not None and abs(now - was) > tol:
            notes.append(f"{name} {was:.2f} -> {now:.2f}")
    return fails, notes


def _validity(rows, expected):
    """-> (echecs, remarques, tableau). Zero echec, sauf ceux ecrits d'avance dans expected.json"""
    fails, notes = [], []
    lines = ["### Validite", "", "Zero echec attendu, quelle que soit la version d'avant.", "",
             "| controle | couples | echecs | dont attendus |", "|---|---|---|---|"]
    names = {"I1": "continuite", "I2": "bouts", "I3": "altitudes", "I4": "denivele", "I5": "pente hors sentier",
             "I6": "glacier hors profil", "I7": "detour", "I8": "part de glacier annoncee", "I9": "distance annoncee",
             "I10": "cotation et via ferrata hors profil", "I11": "cotation relue sur OSM", "I12": "altitude ou origine absente"}
    count = {k: [0, 0, 0] for k in names}
    for r in rows:
        known = expected.get(r["id"], {})
        for i in r.get("invariants", []):
            if i["ok"] is None:
                continue
            c = count[i["id"]]
            c[0] += 1
            if i["ok"]:
                if i["id"] == "I11" and i["valeur"]:
                    notes.append(f"{r['id']} {i['valeur']} m sur un sentier au-dela du profil")
                if i["id"] in known:
                    notes.append(f"{r['id']} {i['id']} passe maintenant : a retirer de expected.json")
                continue
            c[1] += 1
            if i["id"] in known:
                c[2] += 1
            else:
                fails.append(f"{r['id']} {names[i['id']]} : {i['valeur']} (seuil {i['seuil']})")
    lines += [f"| {k} {names[k]} | {n} | {ko} | {att} |" for k, (n, ko, att) in count.items() if n]
    here, waiting = {r["id"] for r in rows}, {}
    for cid, d in sorted(expected.items()):
        for k, why in d.items():
            if cid in here:
                waiting.setdefault((k, why), []).append(cid)
    if waiting:
        lines += ["", "Echecs attendus :", ""] + [f"- {k}, {why} : {', '.join(v)}" for (k, why), v in sorted(waiting.items())]
    old = sum(1 for r in rows if r.get("dangereux_ancien"))
    new = [r["id"] for r in rows if r.get("dangereux")]
    lines += ["", f"Dangereux : {len(new)} couple(s), dont {sum(worse_than_human(r) for r in rows)} plus que la trace humaine "
                  f"({', '.join(new) or '-'}). Ancien drapeau, sentiers compris : {old}."]
    return fails, notes, lines


def _likeness(rows, human):
    lines = ["### Ressemblance", "",
             "Reussite : 80 % du trace et de la trace humaine a moins de 60 m l'un de l'autre. "
             "Humains : meme mesure entre deux traces reelles.", "",
             "| terrain | couples | reussites | intervalle | hors profil | humains | seuil | temps / trace | ouvrable |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, c in strata_summary(rows, human).items():
        ci = c["human_ci95"]
        high = 1 - wilson_lower(c["n"] - c["passes"], c["n"])
        verdict = "oui" if c["ouvrable"] else "non (" + " ; ".join(c["raisons"]) + ")"
        lines.append(f"| {name} | {c['n']} | {c['passes']} | {_pct(c['wilson'])} a {_pct(high)} | {c['passes_hors_profil']} | "
                     f"{_pct(c['human'])}" + (f" ({_pct(ci[0])} a {_pct(ci[1])})" if ci else "") +
                     f" | {_pct(c['threshold'])}{' *' if c['weak_threshold'] else ''} | "
                     f"{_fmt(c['opt_gap_median'], 2)} | {verdict} |")
    lines += ["", "\\* taux humain trop incertain : ce seuil ne filtre presque rien."]
    return lines


def judge(base, last, check_hash=True, expected=None, human=None):
    """-> (echecs, remarques, markdown)"""
    fails, notes = [], []
    expected, human = expected or {}, human or {}
    mb, ml = base["meta"], last["meta"]
    if check_hash and (old := stale(ml)):
        fails.append(f"mesure perimee ({', '.join(old)}) : relancer `python -m bench.run_refset`")
    if ml.get("inject_z0"):
        fails.append("resultats produits avec --inject-z0 (regression volontaire)")
    for k, v in (mb.get("data") or {}).items():
        if v != (ml.get("data") or {}).get(k):
            fails.append(f"donnees differentes de la reference ({k}) : refaire la reference sur les memes donnees")
    if mb.get("seuils") != ml.get("seuils"):
        fails.append("seuils differents de la reference")

    B = {r["id"]: r for r in base["couples"]}
    L = {r["id"]: r for r in last["couples"]}
    won, lost, moves, table = [], [], [], []
    for cid in sorted(set(B) | set(L)):
        b, l = B.get(cid), L.get(cid)
        if l is None:
            fails.append(f"{cid} absent des resultats")
            continue
        if not _ok(l):
            if _ok(b):
                fails.append(f"{cid} ne calcule plus : {l['erreur']}")
            table.append(f"| {cid} | {l['classe']} | - | erreur | - | - | - | {l['erreur'][:60]} |")
            continue
        if _ok(b):
            f, n = _compare(b, l)
            if f and (why := expected.get(cid, {}).get("recul")):      # recul voulu, ecrit d'avance avec sa raison
                n, f = n + [f"{x} (attendu : {why})" for x in f if x.startswith("Frechet")], [x for x in f if not x.startswith("Frechet")]
            fails += [f"{cid} {x}" for x in f]
            notes += [f"{cid} {x}" for x in n]
            moves.append(l["frechet_m"] - b["frechet_m"])
            if l["passe"] != b["passe"]:
                (won if l["passe"] else lost).append(cid)
        strat = (l.get("strategy") or "-") + (" (hors profil)" if l.get("hors_profil") else "")
        table.append(f"| {cid} | {l['classe']} | {l.get('terrain') or '-'} | {strat} | "
                     f"{_fmt(b.get('frechet_m') if _ok(b) else None)} -> {_fmt(l['frechet_m'])} | "
                     f"{_fmt(l['precision_60m'], 2)} / {_fmt(l['recall_60m'], 2)} | {'oui' if l['passe'] else 'non'} | "
                     f"{', '.join(failures(l)) or '-'} |")
    if len(lost) > len(won):
        fails.append(f"plus de couples perdus que gagnes : {', '.join(lost)}")
    worse, better = sum(m > MOVE_M for m in moves), sum(m < -MOVE_M for m in moves)
    pval = binomtest(worse, worse + better, alternative="greater").pvalue if worse + better else None
    if pval is not None and pval < ALPHA:
        fails.append(f"test des signes : {worse} couples plus loin de la trace, {better} plus pres (p = {pval:.3f})")

    rows = [r for r in L.values() if _ok(r)]
    f, n, validity = _validity(rows, expected)
    fails += f
    notes += n
    # un temoin peut aussi etre attendu en echec dans expected.json, sans refaire la mesure
    told = [{"expected": expected[w["id"]]["temoin"], **w} if "temoin" in expected.get(w["id"], {}) else w
            for w in last.get("witnesses") or []]
    for w in told:
        if not w["ok"] and w.get("hint"):
            notes.append(f"temoin {w['id']} (avis indicatif) : {w['why']}")
        elif not w["ok"] and not w.get("expected"):
            fails.append(f"temoin {w['id']} : {w['why']}")
        elif w["ok"] and w.get("expected"):
            notes.append(f"temoin {w['id']} passe maintenant : a retirer des echecs attendus")

    med = [statistics.median(r["frechet_m"] for r in q) if q else None for q in ([r for r in B.values() if _ok(r)], rows)]
    head = [f"## Banc de reference : {'ECHEC' if fails else 'OK'}", "",
            f"Mesure du {ml['date']} (v{ml.get('version')}), {len(L)} couples, contre la v{mb.get('version')}. "
            f"Reussites {sum(r['passe'] for r in B.values() if _ok(r))} -> {sum(r['passe'] for r in rows)}. "
            f"Gagnes : {', '.join(won) or 'aucun'}. Perdus : {', '.join(lost) or 'aucun'}. "
            f"Plus loin de la trace de plus de {MOVE_M:.0f} m : {worse}, plus pres : {better}. "
            f"Frechet median {_fmt(med[0])} -> {_fmt(med[1])} m.", ""]
    if mb.get("code_hash") == ml.get("code_hash"):
        head += ["La reference et la mesure viennent du meme code : la comparaison ne dit rien, seule la validite compte.", ""]
    for title, items in (("Echecs", fails), ("A regarder", notes)):
        if items:
            head += [f"**{title}**", ""] + [f"- {x}" for x in items] + [""]
    if last.get("witnesses"):
        validity += ["", "### Trajets temoins", "", "| trajet | attendu | obtenu | verdict |", "|---|---|---|---|"]
        validity += [f"| {w['id']} | {w['want']} | {w['got']} | "
                     f"{'ok' if w['ok'] else 'echec attendu : ' + w['expected'] if w.get('expected') else 'indicatif, ' + w['why'] if w.get('hint') else 'ECHEC'} |"
                     for w in told]
    md = head + validity + [""] + _likeness(rows, human) + [
        "", "### Couple par couple", "",
        "| couple | classe | terrain | strategie | Frechet m (ref -> actuel) | P60 / R60 | passe | validite |",
        "|---|---|---|---|---|---|---|---|"] + table
    return fails, notes, "\n".join(md) + "\n"


def published():
    """latest.json de la derniere version publiee, None si le tag manque ici."""
    import tomllib
    with open(os.path.join(BACKEND, "pyproject.toml"), "rb") as f:
        tag = "v" + tomllib.load(f)["project"]["version"]
    try:
        r = subprocess.run(["git", "show", f"{tag}:backend/bench/results/latest.json"], cwd=BACKEND, capture_output=True)
    except OSError:     # pas de git ici
        return None
    if r.returncode:
        return None
    out = json.loads(r.stdout.decode("utf-8"))
    out["meta"]["version"] = tag[1:]
    return out


def reference(last, path=None):
    """La version publiee si elle a ete mesuree pareil et sur les memes donnees, sinon baseline.json."""
    if path is None:
        pub = published()
        if pub and all(pub["meta"].get(k) == last["meta"].get(k) for k in ("format", "data", "seuils")):
            return pub
    return _load(path or os.path.join(RESULTS, "baseline.json"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", help="reference explicite, sinon la derniere version publiee")
    ap.add_argument("--latest", default=os.path.join(RESULTS, "latest.json"))
    ap.add_argument("--skip-hash", action="store_true", help="ne pas verifier les empreintes")
    a = ap.parse_args(argv)
    last = _load(a.latest)
    fails, _, md = judge(reference(last, a.baseline), last, check_hash=not a.skip_hash, expected=_load(EXPECTED),
                         human=_load(os.path.join(RESULTS, "human.json"))["strata"])
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md)
    print(md)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
