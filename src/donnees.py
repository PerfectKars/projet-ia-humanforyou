"""Lecture et nettoyage des données : tout ce qui ne dépend pas d'un apprentissage.

Rien ici n'apprend à partir des données (pas de médiane, de moyenne ni d'encodage appris) :
ces étapes sont dans `preparation.py`, après le découpage entraînement/test.
"""
import zipfile

import pandas as pd

DOSSIER = "data"
# colonnes sans information : une seule valeur (constantes) ou presque (arrivee_moy, duree_std)
COLONNES_INUTILES = ["EmployeeCount", "Over18", "StandardHours", "arrivee_moy", "duree_std"]
NB_EMPLOYES = 1470   # le jeu contient 1470 employés copiés 3 fois


def lire_tables(dossier=DOSSIER):
    """Les trois tableaux RH : général, évaluation du manager, enquête de satisfaction."""
    return (pd.read_csv(f"{dossier}/general_data.csv"),
            pd.read_csv(f"{dossier}/manager_survey_data.csv"),
            pd.read_csv(f"{dossier}/employee_survey_data.csv"))


def assembler_rh(g, m, e):
    """Associe les trois tableaux RH sur EmployeeID."""
    return g.merge(m, on="EmployeeID").merge(e, on="EmployeeID")


def lire_badgeuses(dossier=DOSSIER, dates=True):
    """Heures d'arrivée et de départ (une ligne par employé, une colonne par jour)."""
    zipfile.ZipFile(f"{dossier}/in_out_time.zip").extractall(f"{dossier}/badgeuses")
    i = pd.read_csv(f"{dossier}/badgeuses/in_time.csv", index_col=0)
    o = pd.read_csv(f"{dossier}/badgeuses/out_time.csv", index_col=0)
    if dates:
        i, o = i.apply(pd.to_datetime), o.apply(pd.to_datetime)
    return i, o


def heures_travaillees(i, o):
    """Retire les jours fériés (vides pour tout le monde) et calcule les heures de présence par jour."""
    feries = i.columns[i.isna().all()]
    i, o = i.drop(columns=feries), o.drop(columns=feries)
    h = (o - i).apply(lambda c: c.dt.total_seconds() / 3600)
    return i, o, h


def indicateurs_badgeuses(i, h):
    """Un indicateur par employé (axis=1 : calcul sur la ligne, donc sur les jours)."""
    badge = pd.DataFrame({
        "duree_moy": h.mean(axis=1),
        "jours_plus_8h": (h > 8).sum(axis=1),
        "pct_plus_9h": (h > 9).sum(axis=1) / h.notna().sum(axis=1),
        "duree_std": h.std(axis=1),
        "jours_absents": h.isna().sum(axis=1),
        "arrivee_moy": i.apply(lambda c: c.dt.hour + c.dt.minute / 60).mean(axis=1),
    })
    badge.index.name = "EmployeeID"
    return badge


def ajouter_groupe(df):
    """groupe : numéro de l'employé d'origine (1 à 1470), commun aux 3 copies."""
    df["groupe"] = (df["EmployeeID"] - 1) % NB_EMPLOYES + 1
    return df


def retirer_colonnes_inutiles(df):
    return df.drop(columns=COLONNES_INUTILES)


def ajouter_cible(df):
    """Cible en 0/1 : 1 = parti, 0 = resté."""
    df["y"] = (df["Attrition"] == "Yes").astype(int)
    return df


def charger_donnees(dossier=DOSSIER):
    """Tableau final (une ligne par employé et par copie), comme construit pas à pas dans le notebook."""
    rh = assembler_rh(*lire_tables(dossier))
    i, o = lire_badgeuses(dossier)
    i, o, h = heures_travaillees(i, o)
    df = rh.merge(indicateurs_badgeuses(i, h).reset_index(), on="EmployeeID")
    return ajouter_cible(retirer_colonnes_inutiles(ajouter_groupe(df)))
