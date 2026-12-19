"""eval.py : recalcule tous les chiffres du rapport à partir de results.csv.

Utilisation (depuis la racine du dépôt) :
    python eval/eval.py

Entrées :
    data/jeu_de_test.json            les 41 cas figés (question, reponse_attendue, fiches_attendues)
    eval/results.csv                 une ligne par essai : niveau, cas, essai, reponse,
                                     fiches_trouvees, correct, tokens, latence (+ outils)
    S'il n'existe pas encore, results.csv est créé en fusionnant data/results_niveau0..3.csv.

Sorties :
    eval/tableau_final.csv           un niveau par ligne, une métrique par colonne
    eval/cas_par_cas.csv             correct (pass^3) de chaque cas à chaque niveau
    affichage des cas améliorés / dégradés d'un niveau à l'autre
"""
import json
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
DATA, EVAL = RACINE / "data", RACINE / "eval"
NOMS = {0: "0 · LLM seul", 1: "1 · RAG hybride", 2: "2 · Agent (4 outils)", 3: "3 · Agent + reranking"}


def charger():
    jeu = json.load(open(DATA / "jeu_de_test.json", encoding="utf-8"))
    fichier = EVAL / "results.csv"
    if not fichier.exists():
        morceaux = [pd.read_csv(f) for f in sorted(DATA.glob("results_niveau*.csv"))]
        if not morceaux:
            raise SystemExit("Aucun fichier results.csv ni data/results_niveauN.csv trouvé.")
        pd.concat(morceaux, ignore_index=True).to_csv(fichier, index=False)
        print(f"results.csv créé à partir de {len(morceaux)} fichiers")
    df = pd.read_csv(fichier)
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    return jeu, df


def recall5(ligne, attendues):
    att = attendues[ligne["cas"]]
    if ligne["niveau"] == 0 or not att or pd.isna(ligne["fiches_trouvees"]):
        return float("nan")
    return int(bool(att & set(str(ligne["fiches_trouvees"]).split(";"))))


def main():
    jeu, df = charger()
    attendues = {c["id"]: set(c["fiches_attendues"]) for c in jeu}
    sans_reponse = {c["id"] for c in jeu if not c["fiches_attendues"]}

    df["recall5"] = df.apply(recall5, axis=1, attendues=attendues)
    par_cas = df.groupby(["niveau", "cas"])["correct"].min()   # 1 seulement si les 3 essais sont justes
    g = df.groupby("niveau")

    tableau = pd.DataFrame({
        "essais": g.size(),
        "exactitude": g["correct"].mean().round(2),
        "pass^3": par_cas.groupby("niveau").mean().round(2),
        "recall@5": g["recall5"].mean().round(2),
        "abstention correcte": df[df["cas"].isin(sans_reponse)].groupby("niveau")["correct"].mean().round(2),
        "tokens moyens": g["tokens"].mean().round(0),
        "latence moyenne (s)": g["latence"].mean().round(2),
    })
    tableau.index = [NOMS.get(n, n) for n in tableau.index]
    tableau.to_csv(EVAL / "tableau_final.csv")
    par_cas.unstack(0).to_csv(EVAL / "cas_par_cas.csv")

    print(f"\n{len(jeu)} cas, {len(df)} essais, {df['correct'].isna().sum()} essais non jugés\n")
    print(tableau.to_string())

    niveaux = sorted(df["niveau"].unique())
    print("\nComparaison cas par cas (pass^3) :")
    for avant_n, apres_n in zip(niveaux, niveaux[1:]):
        avant, apres = par_cas.loc[avant_n], par_cas.loc[apres_n]
        ameliores = list(apres[(avant == 0) & (apres == 1)].index)
        degrades = list(apres[(avant == 1) & (apres == 0)].index)
        print(f"  Niveau {avant_n} → {apres_n} : {len(ameliores)} améliorés {ameliores}")
        print(f"  {'':16} {len(degrades)} dégradés  {degrades}")

    if "outils" in df.columns:
        print("\nOutils appelés (niveaux 2 et 3) :")
        outils = df[df["niveau"] >= 2].assign(outils=df["outils"].fillna("").str.split(";")).explode("outils")
        print(outils.replace({"outils": {"": "aucun"}}).groupby(["niveau", "outils"]).size().unstack(0).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
