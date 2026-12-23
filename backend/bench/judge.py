# juge du banc (CI, sans reseau) : compare latest.json a baseline.json, publie le tableau
#   python -m bench.judge [--baseline f] [--latest f] [--skip-hash]
# echec si : mesure perimee (code de calcul change depuis), couple qui ne calcule plus,
# invariant qui tombe, moins de passes, frechet median +15 %, un couple +50 %,
# ou wilcoxon (signe, unilateral) qui dit pire a 5 %

import argparse
import json
import os
import statistics
import sys

from scipy.stats import wilcoxon

from bench.codehash import code_hash
from bench.criteria import class_summary, MIN_COUPLES, WILSON_MIN

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
MEDIAN_TOL = 1.15
COUPLE_TOL = 1.5
COUPLE_FLOOR_M = 10.0   # sous 10 m l'ecart relatif ne veut rien dire
ALPHA = 0.05


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _ok(row):
    return row is not None and "erreur" not in row


def _inv_fail(row):
    return [i["id"] for i in row.get("invariants", []) if i["ok"] is False]


def _fmt(v, nd=0):
    return "-" if v is None else f"{v:.{nd}f}"


def judge(base, last, check_hash=True):
    """-> (liste d'echecs, markdown)"""
    fails = []
    if check_hash and last["meta"]["code_hash"] != code_hash():
        fails.append("mesure perimee : le code de calcul a change depuis le dernier banc, "
                     "relancer `python -m bench.run_refset`")
    if last["meta"].get("inject_z0"):
        fails.append("resultats produits avec --inject-z0 (regression volontaire)")

    B = {r["id"]: r for r in base["couples"]}
    L = {r["id"]: r for r in last["couples"]}
    lines = ["| couple | classe | strategie | Frechet m (ref -> actuel) | P60 | R60 | passe | dangereux | invariants en echec |",
             "|---|---|---|---|---|---|---|---|---|"]
    pairs = []
    for cid in sorted(set(B) | set(L)):
        b, l = B.get(cid), L.get(cid)
        if l is None:
            fails.append(f"{cid} absent des resultats")
            continue
        if not _ok(l):
            if _ok(b):
                fails.append(f"{cid} ne calcule plus : {l['erreur']}")
            lines.append(f"| {cid} | {l['classe']} | erreur | - | - | - | - | - | {l['erreur'][:60]} |")
            continue
        fb = b.get("frechet_m") if _ok(b) else None
        fl = l["frechet_m"]
        if fb is not None:
            pairs.append((fb, fl))
            if fl > COUPLE_TOL * max(fb, COUPLE_FLOOR_M):
                fails.append(f"{cid} Frechet {fb:.0f} -> {fl:.0f} m (> +{COUPLE_TOL - 1:.0%})")
            tombes = sorted(set(_inv_fail(l)) - set(_inv_fail(b)))
            if tombes:
                fails.append(f"{cid} invariant(s) tombe(s) : {', '.join(tombes)}")
            if l.get("dangereux") and not b.get("dangereux"):
                fails.append(f"{cid} devient dangereux (masque {l.get('masque_m')} m, falaise {l.get('falaise_m')} m)")
        strat = l.get("strategy") or "-"
        if l.get("hors_profil"):
            strat += " (hors profil)"
        lines.append(f"| {cid} | {l['classe']} | {strat} | {_fmt(fb)} -> {_fmt(fl)} | "
                     f"{_fmt(l['precision_60m'], 2)} | {_fmt(l['recall_60m'], 2)} | "
                     f"{'oui' if l['passe'] else 'non'} | {'oui' if l.get('dangereux') else 'non'} | "
                     f"{', '.join(_inv_fail(l)) or '-'} |")

    nb = sum(1 for r in B.values() if _ok(r) and r["passe"])
    nl = sum(1 for r in L.values() if _ok(r) and r["passe"])
    if nl < nb:
        fails.append(f"passes {nb} -> {nl}")
    if pairs:
        mb = statistics.median(p[0] for p in pairs)
        ml = statistics.median(p[1] for p in pairs)
        if ml > MEDIAN_TOL * mb:
            fails.append(f"Frechet median {mb:.0f} -> {ml:.0f} m (> +{MEDIAN_TOL - 1:.0%})")
        diffs = [p[1] - p[0] for p in pairs]
        pval = None
        if any(d != 0 for d in diffs):
            pval = float(wilcoxon([p[1] for p in pairs], [p[0] for p in pairs],
                                  alternative="greater", zero_method="wilcox").pvalue)
            if pval < ALPHA:
                fails.append(f"Wilcoxon : Frechet plus grand a p = {pval:.3f}")
    else:
        mb = ml = pval = None

    # par classe : critere d'ouverture (wilson >= 0.70 sur 30+ couples, pire cas, dangereux)
    cls = ["", f"Ouverture d'une classe : au moins {MIN_COUPLES} couples, borne de Wilson >= {WILSON_MIN}, "
               "aucun echec dangereux, pire cas tenu.", "",
           "| classe | couples | passes | Wilson | Frechet median m | dangereux | pire cas max m | ouvrable |",
           "|---|---|---|---|---|---|---|---|"]
    summ = class_summary(list(L.values()))
    for k, c in summ.items():
        okr = [r for r in L.values() if r["classe"] == k and _ok(r)]
        med = statistics.median(r["frechet_m"] for r in okr) if okr else None
        verdict = "oui" if c["ouvrable"] else "non (" + "; ".join(c["raisons"]) + ")"
        cls.append(f"| {k} | {c['n']} | {c['passes']} | {c['wilson']:.2f} | {_fmt(med)} | {c['dangereux']} | "
                   f"{_fmt(c['pire_cas_max_m'])} | {verdict} |")

    head = [f"## Banc de reference : {'ECHEC' if fails else 'OK'}", "",
            f"Mesure du {last['meta']['date']}, {len(L)} couples, passes {nb} -> {nl}, "
            f"Frechet median {_fmt(mb)} -> {_fmt(ml)} m, Wilcoxon p = {_fmt(pval, 3)}.", ""]
    head += [f"- {f}" for f in fails] + ([""] if fails else [])
    return fails, "\n".join(head + lines + cls) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=os.path.join(RESULTS, "baseline.json"))
    ap.add_argument("--latest", default=os.path.join(RESULTS, "latest.json"))
    ap.add_argument("--skip-hash", action="store_true", help="ne pas verifier l'empreinte du code")
    a = ap.parse_args(argv)
    fails, md = judge(_load(a.baseline), _load(a.latest), check_hash=not a.skip_hash)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md)
    print(md)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
