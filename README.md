# Projet IA – HumanForYou

Projet CESI A3 (Machine Learning) : comprendre et prédire le départ des employés (attrition).

- `livrable_notebook_groupe_6.ipynb` : description des fichiers et des types de variables, découverte, fusion, badgeuses (6 indicateurs dont nombre de jours au-delà de 8 h), nettoyage (dont doublons cachés : 1470 employés copiés 3 fois), analyse exploratoire, puis modélisation (bibliographie, régression logistique et arbre de décision, forêt aléatoire comme repère, facteurs de départ et score par employé). Installation : `pip install -r requirements.txt` (la version de `scikit-learn` est fixée, sinon les résultats changent).

## Application web (démo)

`app.py` : score de risque de départ d'un employé (saisie à la main ou import CSV), avec les principales raisons.

Le modèle `modele/modele_attrition.joblib` est dans le dépôt : il n'y a rien à entraîner avant de lancer l'application. Il faut Python (3.11 ou plus conseillé) et git.

### Windows (PowerShell)

```powershell
git clone https://github.com/PerfectKars/projet-ia-humanforyou.git
cd projet-ia-humanforyou
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Linux et macOS

```bash
git clone https://github.com/PerfectKars/projet-ia-humanforyou.git
cd projet-ia-humanforyou
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre dans le navigateur sur http://localhost:8501 (à ouvrir à la main sinon).

### En cas de problème

- `python` introuvable sous Windows : essayer `py`, et cocher « Add Python to PATH » à l'installation de Python.
- Erreur « l'exécution de scripts est désactivée » sur `Activate.ps1` : taper `Set-ExecutionPolicy -Scope Process RemoteSigned`, ou utiliser l'invite de commandes avec `.venv\Scripts\activate.bat`.
- « Modèle introuvable » : recréer le fichier avec `python -m src.entrainement`.
- Le modèle ne se charge pas : la version de `scikit-learn` doit être celle de `requirements.txt` (1.9.1). Ne pas l'installer à part.

## Dossiers

- `src/` : le code appelé par le notebook et par l'app. `donnees.py` (lecture, badgeuses, nettoyage sans apprentissage), `preparation.py` (variables retenues, découpage entraînement/test par groupe, transformation des colonnes dans un `Pipeline`), `modeles.py` (modèles, réglages, métriques, sauvegarde), `entrainement.py` (reconstruit le modèle sans le notebook). Le découpage est fait une seule fois et tout ce qui apprend sur les données est dans le `Pipeline`, donc ajusté sur l'entraînement seulement.
- `modele/` : modèle sauvegardé par le notebook, lu par `app.py`.
- `data/` : les 3 CSV du sujet et `in_out_time.zip` (badgeuses). Le notebook décompresse le zip dans `data/badgeuses/` (ignoré par git).
- `docs/` : guides de référence sur l’éthique de l’IA (Union européenne et Inde).
- `livrables/` : les livrables en PDF, et leurs sources Word dans `livrables/sources/`.
