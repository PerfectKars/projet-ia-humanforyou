"""Modèles, grilles de réglages, métriques et sauvegarde.

Chaque modèle est la dernière étape du même pipeline de préparation : ils partagent donc
le même découpage et le même traitement des colonnes.
"""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .preparation import GRAINE, preparation, validation_croisee

FICHIER_MODELE = "modele/modele_attrition.joblib"
SEUIL = 0.5

GRILLE_ARBRE = {"modele__max_depth": [2, 3, 4, 5, 6, 8, 10, None], "modele__min_samples_leaf": [3, 15, 30, 60]}
GRILLE_FORET = {"modele__max_depth": [4, 6, 8, None], "modele__min_samples_leaf": [3, 15, 30, 60]}
GRILLE_REGRESSION = {"modele__C": [0.001, 0.01, 0.1, 1, 10]}


def pipeline_regression(X):
    return Pipeline([("prep", preparation(X, standardiser=True)),
                     ("modele", LogisticRegression(class_weight="balanced", max_iter=1000))])


def pipeline_arbre(X, **options):
    options = {"class_weight": "balanced", "random_state": GRAINE} | options
    return Pipeline([("prep", preparation(X, standardiser=False)), ("modele", DecisionTreeClassifier(**options))])


def pipeline_foret(X, **options):
    options = {"n_estimators": 200, "class_weight": "balanced", "random_state": GRAINE} | options
    return Pipeline([("prep", preparation(X, standardiser=False)), ("modele", RandomForestClassifier(**options))])


def rechercher(pipeline, grille, X_train, y_train, groupes_train, **options):
    """GridSearchCV avec le découpage par groupe, sur l'entraînement seulement."""
    return GridSearchCV(pipeline, grille, scoring="roc_auc", cv=validation_croisee(), **options
                        ).fit(X_train, y_train, groups=groupes_train)


def scores(modele, X_eval, y_eval):
    prediction = modele.predict(X_eval)              # 0 ou 1
    note = modele.predict_proba(X_eval)[:, 1]        # score de 0 à 1 pour « part »
    return pd.Series({
        "rappel": recall_score(y_eval, prediction),
        "précision": precision_score(y_eval, prediction, zero_division=0),
        "F1": f1_score(y_eval, prediction),
        "F2": fbeta_score(y_eval, prediction, beta=2),   # beta=2 : le rappel compte 2 fois plus
        "F1 macro": f1_score(y_eval, prediction, average="macro"),
        "AUC": roc_auc_score(y_eval, note),
        "exactitude": accuracy_score(y_eval, prediction),
    }).round(3)


def probas_cv(modele, X_train, y_train, groupes_train):
    """Score prédit pour chaque employé d'entraînement quand il était dans la partie « validation »."""
    return cross_val_predict(modele, X_train, y_train, groups=groupes_train, cv=validation_croisee(),
                             method="predict_proba")[:, 1]


def metriques(y_vrai, proba, seuil):
    prediction = (proba >= seuil).astype(int)   # alerte si le score dépasse le seuil
    return {"seuil": round(seuil, 2),
            "précision": precision_score(y_vrai, prediction, zero_division=0),
            "rappel": recall_score(y_vrai, prediction),
            "F1": f1_score(y_vrai, prediction),
            "F2": fbeta_score(y_vrai, prediction, beta=2),
            "F1 macro": f1_score(y_vrai, prediction, average="macro"),
            "AUC": roc_auc_score(y_vrai, proba)}


def sauvegarder(modele, X_train, fichier=FICHIER_MODELE, seuil=SEUIL):
    """Enregistre le pipeline pour app.py. Médianes et bornes viennent de l'entraînement seulement."""
    import os
    os.makedirs(os.path.dirname(fichier), exist_ok=True)
    joblib.dump({
        "modele": modele,                                       # pipeline complet : préparation + régression
        "colonnes": list(X_train.columns),                      # les variables, dans l'ordre attendu
        "medianes": X_train.median(numeric_only=True).to_dict(),   # valeurs par défaut (badgeuses d'un nouvel arrivant)
        "bornes": {k: (X_train[k].min(), X_train[k].max()) for k in X_train.select_dtypes("number")},
        "seuil": seuil,
    }, fichier)
