# Pistes bonus – Projet HumanForYou

Ajouts possibles **après** les étapes indispensables (EDA → modèles → évaluation → facteurs → propositions).
Uniquement des choses **non vues en workshop** (EDA, régression, descente de gradient), utiles pour le projet et sans aller trop loin.

**Importance : 1 = à faire en priorité … 5 = seulement s'il reste du temps.**

| Imp. | Piste | Ce que c'est | Pourquoi c'est utile ici | Effort |
|---|---|---|---|---|
| **1** | **Découpage par groupe** (`StratifiedGroupKFold`) + comparaison des 3 versions de données | Garder les 3 copies d'un employé du même côté train/test ; comparer naïf / groupe / 1470 uniques | Sans ça, les scores sont faux (AUC 0,998 au lieu de ~0,7). Demandé par la prof | Faible (code déjà testé) |
| **1** | **Choix du seuil de décision** (`precision_recall_curve`) | Par défaut, le modèle dit « part » si la probabilité > 0,5 ; on choisit un autre seuil selon le besoin RH | Avec 16 % de départs, 0,5 rate beaucoup de départs. Relie directement la matrice de confusion au besoin du client (question 8 de la prof) | Faible |
| **2** | **Audit d'équité** (performances par genre, tranche d'âge, statut marital) | Calculer rappel / précision séparément pour chaque groupe | Répond à « comment s'assurer que le modèle n'est pas biaisé ? » (question 3 de la prof) ; argument fort pour la personne éthique | Faible |
| **2** | **Importance par permutation** (`permutation_importance`) | Mélanger une variable et mesurer la perte de score : plus le score chute, plus la variable compte | Répond à « qu'est-ce qui influence les départs ? » pour **tous** les modèles, même les boîtes noires (Random Forest) | Faible |
| **2** | **Âge en tranches** | Remplacer `Age` par des catégories (< 30, 30-40, 40-50, > 50) | Suggéré par la prof ; moins discriminant qu'un âge exact, et plus lisible pour le directeur | Faible |
| **3** | **Modèle avec / sans variables sensibles** | Entraîner le même modèle avec puis sans `Gender`, `Age`, `MaritalStatus` | Montre le « coût » en performance d'un modèle plus éthique ; décision justifiée chiffres à l'appui | Faible |
| **3** | **SHAP** (bibliothèque `shap`) | Explique chaque prédiction : quelles variables ont poussé vers « part » ou « reste », et de combien | Rend un Random Forest / Gradient Boosting explicable (question 5 interprétable vs performant) | Moyen |
| **3** | **Courbe de validation d'un hyperparamètre** (`validation_curve`) | Graphique du score en fonction d'un réglage (ex. profondeur de l'arbre) | Illustre « faire varier les hyperparamètres » et le sur-apprentissage, très visuel à l'oral | Faible |
| **4** | **Clustering de profils** (K-means ou `GaussianMixture` = EM) | Regrouper les employés en profils sans utiliser la cible, puis regarder le taux de départ par profil | Mentionné par la prof (« EM c'est mieux ») ; donne des profils à présenter au directeur ; qualité mesurée par silhouette / Davies-Bouldin (objectifs du bloc) | Moyen |
| **4** | **Calibration des probabilités** (`CalibratedClassifierCV`, courbe de calibration) | Vérifier qu'une probabilité de 30 % correspond vraiment à ~30 % de départs | Utile si les RH lisent un « score de risque » ; fiabilité = exigence de robustesse | Moyen |
| **4** | **`tqdm`** | Barre de progression sur les boucles longues | Suggéré par la prof ; confort, aucun impact sur les résultats | Très faible |
| **5** | **Mesure du coût énergétique** (temps de calcul, `codecarbon`) | Mesurer le temps / l'énergie d'un GridSearch | Argument pour l'exigence « bien-être environnemental » de l'éthique | Faible |
| **5** | **Rééchantillonnage SMOTE** (`imbalanced-learn`) | Créer des départs « synthétiques » pour équilibrer les classes | À comparer avec `class_weight` ; souvent peu de gain, mais montre une réflexion sur le déséquilibre | Moyen |

## Ce qu'on ne fait **pas** (trop loin pour le projet)
- Réseaux de neurones / deep learning : pas adaptés à 1470 employés tabulaires, inexplicables.
- Modèles de survie (prédire *quand* un employé part) : intéressant mais hors du sujet (cible oui/non).
- Déploiement (API, application) : non demandé.

## Ordre conseillé
1. D'abord les indispensables : EDA → 2 algorithmes maîtrisés + 1 plus complexe → matrice de confusion, rappel, F1, AUC → facteurs (`coef_`) → propositions.
2. Puis les pistes **1** (elles changent la validité des résultats).
3. Puis les **2** (éthique et « qu'est-ce qui influence »).
4. Le reste selon le temps.
