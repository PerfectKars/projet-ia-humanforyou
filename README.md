# Projet IA – HumanForYou

Projet CESI A3 (Machine Learning) : comprendre et prédire le départ des employés (attrition).

- `HumanForYou.ipynb` : description des fichiers et des types de variables, découverte, fusion, badgeuses (6 indicateurs dont nombre de jours au-delà de 8 h), nettoyage (dont doublons cachés : 1470 employés copiés 3 fois), analyse exploratoire, puis modélisation (bibliographie, régression logistique et arbre de décision, forêt aléatoire comme repère, facteurs de départ et score par employé). Installation : `pip install -r requirements.txt` (la version de `scikit-learn` est fixée, sinon les résultats changent).

## Application web (démo)

`app.py` : score de risque de départ d'un employé (saisie à la main ou import CSV), avec les principales raisons.

```
pip install -r requirements.txt
# exécuter la cellule de sauvegarde à la fin du notebook (crée modele/modele_attrition.joblib)
streamlit run app.py
```

## Dossiers

- `modele/` : modèle sauvegardé par le notebook, lu par `app.py`.
- `data/` : les 3 CSV du sujet et `in_out_time.zip` (badgeuses). Le notebook décompresse le zip dans `data/badgeuses/` (ignoré par git).
- `docs/` : `sujet.htm` (page du sujet), `notes_suivi.txt` (notes du suivi avec la prof), `questions_check_1.md` et `questions_check_2.md` (questions et réponses des points de suivi), `guide_ethique_UE.pdf` (base du livrable éthique).
