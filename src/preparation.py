"""Choix des entrées du modèle, découpage entraînement/test et transformation des colonnes.

Le découpage est fait ici, une seule fois. Tout ce qui apprend sur les données (médiane, échelle,
encodage) est dans un `Pipeline` : il est donc ajusté sur l'entraînement seulement.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

GRAINE = 42
CIBLE_ET_ID = ["y", "Attrition", "EmployeeID", "groupe"]   # la réponse et les identifiants
SENSIBLES = ["Age", "Gender", "MaritalStatus"]             # choix éthique : le modèle ne les voit pas
REDONDANTES = ["duree_moy", "pct_plus_9h"]                 # presque les mêmes informations que jours_plus_8h
NOMINALES = ["Department", "EducationField", "JobRole"]
ORDRE_VOYAGES = [["Non-Travel", "Travel_Rarely", "Travel_Frequently"]]


def separer_entrees_cible(df):
    """X (entrées du modèle), y (1 = parti), groupes (employé d'origine, pour ne pas séparer ses 3 copies)."""
    X = df.drop(columns=CIBLE_ET_ID + SENSIBLES + REDONDANTES)
    return X, df["y"], df["groupe"]


def validation_croisee():
    """5 parts stratifiées et groupées : les 3 copies d'un employé restent ensemble."""
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=GRAINE)


def decouper(X, y, groupes):
    """La 1re part sert de test (20 %), les 4 autres d'entraînement (80 %). Renvoie les positions."""
    return next(validation_croisee().split(X, y, groupes))


def colonnes_numeriques(X):
    return [c for c in X.columns if c not in NOMINALES + ["BusinessTravel"]]


def preparation(X, standardiser):
    """Transformation des colonnes ; les noms de colonnes viennent de X, rien n'est appris ici."""
    etapes = [("trous", SimpleImputer(strategy="median"))]
    if standardiser:
        etapes.append(("echelle", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(etapes), colonnes_numeriques(X)),
        ("voyage", OrdinalEncoder(categories=ORDRE_VOYAGES), ["BusinessTravel"]),
        ("texte", OneHotEncoder(handle_unknown="ignore"), NOMINALES),
    ], verbose_feature_names_out=False)
