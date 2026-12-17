# Projet IA – HumanForYou

Projet CESI A3 (Machine Learning) : comprendre et prédire le départ des employés (attrition).

- `livrable_notebook_groupe_6.ipynb` : description des fichiers et des types de variables, découverte, fusion, badgeuses (6 indicateurs dont nombre de jours au-delà de 8 h), nettoyage (dont doublons cachés : 1470 employés copiés 3 fois), analyse exploratoire, puis modélisation (bibliographie, régression logistique et arbre de décision, forêt aléatoire comme repère, facteurs de départ et score par employé). Installation : `pip install -r requirements.txt` (la version de `scikit-learn` est fixée, sinon les résultats changent).

## Application web (démo)

`app.py` : score de risque de départ d'un employé (saisie à la main ou import CSV), avec les principales raisons.

```
pip install -r requirements.txt
# exécuter la cellule de sauvegarde à la fin du notebook, ou : python -m src.entrainement
# (crée modele/modele_attrition.joblib)
streamlit run app.py
```

## Dossiers

- `src/` : le code appelé par le notebook et par l'app. `donnees.py` (lecture, badgeuses, nettoyage sans apprentissage), `preparation.py` (variables retenues, découpage entraînement/test par groupe, transformation des colonnes dans un `Pipeline`), `modeles.py` (modèles, réglages, métriques, sauvegarde), `entrainement.py` (reconstruit le modèle sans le notebook). Le découpage est fait une seule fois et tout ce qui apprend sur les données est dans le `Pipeline`, donc ajusté sur l'entraînement seulement.
- `modele/` : modèle sauvegardé par le notebook, lu par `app.py`.
- `data/` : les 3 CSV du sujet et `in_out_time.zip` (badgeuses). Le notebook décompresse le zip dans `data/badgeuses/` (ignoré par git).
- `docs/` : `sujet.htm` (page du sujet), `notes_suivi.txt` (notes du suivi avec la prof), `questions_check_1.md` et `questions_check_2.md` (questions et réponses des points de suivi), `guide_ethique_UE.pdf` (base du livrable éthique).
