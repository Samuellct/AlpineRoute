# trois regles de choix sur les memes couples et les memes donnees : la version publiee avant l'arbitre, l'arbitre,
# et l'arbitre avec le hors sentier toujours compare en alpinisme
#   python -m bench.rules --previous <backend de l'ancienne version> --out essai.json      # repetition, sur le coeur
#   python -m bench.rules --previous <...> --open-sealed-control                           # une seule fois par version
#   python -m bench.rules --report results/control.json
# chaque ligne est ecrite des qu'elle sort : une panne reprend ou elle en etait, avec le meme code et rien d'autre

import argparse
import datetime as dt
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from scipy.stats import binomtest

from bench import geo, run_refset
from bench.codehash import BACKEND, BENCH_VALHALLA, _digest, code_hash, data_ids
from bench.criteria import STRATA, failures, wilson_lower, worse_than_human

RULES = ("avant", "arbitre", "arbitre et hors sentier")
MOVE_M = 50.0
TARGET = {"sentier": 0.5, "mixte": 0.4, "hors sentier": 0.3}    # cible de la version 4, fixee avant la lecture
SEALED = os.path.join(run_refset.RESULTS, "control.json")


def _init(tree, always):
    """Un processus par regle : son code, son reglage, sa copie de la base."""
    os.environ["ALPINEROUTE_OFFTRAIL_ALWAYS"] = "1" if always else "0"
    os.environ["ALPINEROUTE_DATA_DIR"] = os.path.join(os.path.dirname(BACKEND), "data")
    sys.path.insert(0, tree)
    run_refset._worker_init()
    import alpineroute
    assert os.path.realpath(os.path.dirname(os.path.dirname(alpineroute.__file__))) == os.path.realpath(tree)


def _tree_hash(tree):
    names = [os.path.relpath(os.path.join(d, n), tree).replace(os.sep, "/") for d, _, files in os.walk(os.path.join(tree, "alpineroute"))
             for n in files if n.endswith(".py")]
    return _digest(tree, names)


def _journal(path, meta):
    """Lignes deja calculees, {(regle, couple): ligne}. Refuse un journal d'un autre code ou d'autres donnees."""
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta) + "\n")
        return {}
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if not text.endswith("\n"):     # derniere ligne coupee par la panne
        text = text[:text.rfind("\n") + 1]
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    head, *rows = [json.loads(x) for x in text.splitlines()]
    if head != meta:
        sys.exit("journal d'un autre code ou d'autres donnees : reprendre dessus melangerait deux mesures")
    return {(r["regle"], r["id"]): r for r in rows}


def run(couples, previous, journal, jobs):
    todo = sorted(couples, key=lambda c: -c["ref_len_m"])
    data = data_ids(BENCH_VALHALLA, run_refset.DB)
    if data["tiles"] is None:
        sys.exit("le moteur du banc ne repond pas")
    meta = dict(version=run_refset._version(), code=code_hash(), avant=_tree_hash(previous), data=data, n=len(couples))
    done = _journal(journal, meta)
    with open(journal, "a", encoding="utf-8") as log:
        for rule, tree in zip(RULES, (previous, BACKEND, BACKEND)):
            always = rule == RULES[2]
            left = [c for c in todo if (rule, c["id"]) not in done]
            if always:      # en randonnee ce reglage ne change rien : meme ligne
                for c in left:
                    if c["classe"] != "alpinisme":
                        done[rule, c["id"]] = {**done[RULES[1], c["id"]], "regle": rule}
                left = [c for c in left if c["classe"] == "alpinisme"]
            if not left:
                continue
            with ProcessPoolExecutor(jobs, initializer=_init, initargs=(tree, always)) as ex:
                for i, job in enumerate(as_completed([ex.submit(run_refset._safe, (c, False)) for c in left]), 1):
                    row = {"regle": rule, **job.result()}
                    done[rule, row["id"]] = row
                    log.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
                    log.flush()
                    print(f"{rule} [{i}/{len(left)}] {row['id'] if len(couples) < 100 else ''} {row.get('calcul_s')} s", flush=True)
    if meta["code"] != code_hash():
        sys.exit("le code a change pendant la passe : journal a jeter")
    return meta, {rule: [done[rule, c["id"]] for c in sorted(couples, key=lambda c: c["id"])] for rule in RULES}


# --- lecture ---

def signs(before, after):
    """Couples dont le trace change : plus pres de la trace humaine, plus loin (de plus de MOVE_M), et p des deux cotes."""
    a = {r["id"]: r for r in before if "erreur" not in r}
    better, worse, changed = [], [], 0
    for r in after:
        if "erreur" in r or r["id"] not in a:
            continue
        d = r["frechet_m"] - a[r["id"]]["frechet_m"]
        changed += abs(d) > 1 or abs(r["len_route_m"] - a[r["id"]]["len_route_m"]) > 5
        if abs(d) > MOVE_M:
            (worse if d > 0 else better).append(r["id"])
    n = len(better) + len(worse)
    return dict(changed=changed, better=better, worse=worse, p=round(binomtest(len(better), n).pvalue, 3) if n else None)


def table(rules):
    """{regle: lignes} -> {regle: {terrain ou total: n, reussites, borne basse, borne haute, ...}}. Hors profil = pas une reussite."""
    out = {}
    for rule, rows in rules.items():
        out[rule] = {}
        for name in (*STRATA, "total"):
            rs = [r for r in rows if "erreur" not in r and (name == "total" or r.get("terrain") == name)]
            k, n = sum(bool(r["passe"]) and not r["hors_profil"] for r in rs), len(rs)
            out[rule][name] = dict(n=n, passes=k, low=round(wilson_lower(k, n), 3), high=round(1 - wilson_lower(n - k, n), 3),
                                   invalid=sum(bool(failures(r)) for r in rs), danger=sum(worse_than_human(r) for r in rs))
        out[rule]["errors"] = sum("erreur" in r for r in rows)
        out[rule]["seconds"] = round(sum(r.get("calcul_s") or 0 for r in rows) / max(len(rows), 1), 1)
    return out


def report(d):
    t = table(d["rules"])
    lines = [f"Mesure du {d['meta']['date']}, {d['meta']['n']} couples. Reussites, intervalle a 95 %.", "",
             "| terrain | cible | " + " | ".join(d["rules"]) + " |", "|---|---|" + "---|" * len(d["rules"])]
    for name in (*STRATA, "total"):
        goal = f"{100 * TARGET[name]:.0f} %" if name in TARGET else "-"
        lines.append(f"| {name} | {goal} | " + " | ".join(
            f"{c['passes']} / {c['n']} ({100 * c['passes'] / max(c['n'], 1):.0f} %, {100 * c['low']:.0f} a {100 * c['high']:.0f})"
            for c in (t[r][name] for r in t)) + " |")
    for label, key in (("controles de validite en echec", "invalid"), ("plus dangereux que l'humain", "danger")):
        lines.append(f"| {label} | 0 | " + " | ".join(str(t[r]["total"][key]) for r in t) + " |")
    lines.append("| ne calcule pas | 0 | " + " | ".join(str(t[r]["errors"]) for r in t) + " |")
    lines.append("| secondes par calcul | - | " + " | ".join(str(t[r]["seconds"]) for r in t) + " |")
    names = list(d["rules"])
    for a, b in zip(names[:-1], names[1:]):
        s = signs(d["rules"][a], d["rules"][b])
        lines += ["", f"De « {a} » a « {b} » : {s['changed']} traces changent, {len(s['better'])} plus pres de la trace humaine "
                      f"de plus de {MOVE_M:.0f} m, {len(s['worse'])} plus loin (test des signes, p = {s['p']})."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--previous", help="dossier backend de la version publiee avant l'arbitre")
    ap.add_argument("--open-sealed-control", action="store_true", help="jeu de controle, une seule fois par version")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--journal", help="defaut : a cote de --out")
    ap.add_argument("--report")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args(argv)
    if a.report:
        with open(a.report, encoding="utf-8") as f:
            print(report(json.load(f)))
        return
    if not a.previous or not (a.out or a.open_sealed_control):
        sys.exit("--previous, et --out ou --open-sealed-control")
    if a.open_sealed_control:
        couples, out = run_refset._control_couples()
    else:
        couples, out = [c for c in geo.load_couples() if c["coeur"] and (not a.ids or c["id"] in a.ids)], a.out
    meta, rules = run(couples, os.path.abspath(a.previous), a.journal or out + ".journal", a.jobs)
    d = dict(meta={**meta, "date": dt.datetime.now().isoformat(timespec="seconds")}, rules=rules)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, ensure_ascii=False, indent=1, default=float)
    print(report(d))


if __name__ == "__main__":
    main()
