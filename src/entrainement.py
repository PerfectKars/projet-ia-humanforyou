"""Reconstruit le modèle de l'application sans le notebook : python -m src.entrainement"""
from .donnees import charger_donnees
from .modeles import GRILLE_REGRESSION, pipeline_regression, rechercher, sauvegarder, scores
from .preparation import decouper, separer_entrees_cible


def main():
    X, y, groupes = separer_entrees_cible(charger_donnees())
    train, test = decouper(X, y, groupes)
    recherche = rechercher(pipeline_regression(X), GRILLE_REGRESSION,
                           X.iloc[train], y.iloc[train], groupes.iloc[train])
    print("C retenu :", recherche.best_params_["modele__C"])
    print(scores(recherche.best_estimator_, X.iloc[test], y.iloc[test]))
    sauvegarder(recherche.best_estimator_, X.iloc[train])


if __name__ == "__main__":
    main()
