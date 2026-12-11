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

## Mis de côté du notebook (à reprendre dans le livrable éthique)

### Biais identifiés
Points de vigilance repérés pendant la préparation (détaillés dans le document éthique).

| Biais | Où | Explication | Ce qu'on fait |
|---|---|---|---|
| **Désirabilité sociale** | Enquête employés | Remplie au travail, devant le manager : les notes de satisfaction ont pu être embellies | Signalé ; proposition : enquêtes anonymes, sans le manager |
| **Non-réponse** | Enquête employés | Facultative : ne pas répondre pourrait être un signe de mal-être | Vérifié : pas d'écart net (12 % contre 16 % de départs) → médiane justifiée |
| **Subjectivité du manager** | `JobInvolvement`, `PerformanceRating` | Notes données par une seule personne : favoritisme, sévérité variable | Interprétées avec prudence |
| **Mesure imparfaite** | Badgeuses | Le badge mesure la présence sur le site, pas le travail réel (pauses, télétravail, déplacements) | On parle de « présence », jamais de « travail » |
| **Déséquilibre des classes** | Cible | 16 % de départs : un modèle tend à toujours prédire « reste » | Rappel, F1, AUC, découpage stratifié, pondération des classes |
| **Variables sensibles et proxys** | `Gender`, `Age`, `MaritalStatus` | Risque de discrimination ; même retirées, d'autres variables les révèlent (ex. `TotalWorkingYears` ↔ `Age`) | Comparer les modèles avec et sans ; vérifier les performances par sous-groupe |
| **Corrélation ≠ causalité** | Toute l'analyse | Un lien statistique ne prouve pas qu'une variable *provoque* le départ | Dire « est associé à », pas « provoque » |
| **Prophétie autoréalisatrice** | Usage du modèle | Un employé étiqueté « à risque » pourrait être moins bien traité et finir par partir | Le modèle aide les RH, ne décide pas ; actions collectives, pas de ciblage individuel |
| **Limites des données** | Jeu de données | Données 2015-2016 et générées (pas de vrais employés) | Conclusions présentées comme des pistes, pas des certitudes |

### Audit d'équité
Le modèle n'a pas vu l'âge, le sexe ni le statut marital. Traite-t-il quand même certains groupes différemment ? Pour avoir assez de monde par groupe, chaque employé est noté par un modèle qui ne l'a pas vu pendant l'apprentissage (validation croisée sur tout le jeu).

Ce code réutilise les variables du notebook (à exécuter après la modélisation).

```python
from sklearn.model_selection import cross_val_predict

prediction = pd.Series(cross_val_predict(regression, X, y, groups=groupes, cv=validation), index=df.index)
tranches = pd.cut(df["Age"], [17, 29, 39, 49, 60], labels=["18-29", "30-39", "40-49", "50-60"])

lignes = []
for variable, valeurs in [("sexe", df["Gender"]), ("statut marital", df["MaritalStatus"]), ("âge", tranches)]:
    for v in sorted(valeurs.unique()):
        g_ = valeurs == v
        vrai, pred = y[g_], prediction[g_]
        lignes.append({"variable": variable, "groupe": v, "employés": groupes[g_].nunique(),
                       "départs réels": vrai.mean(), "alertes": pred.mean(),
                       "rappel": recall_score(vrai, pred), "précision": precision_score(vrai, pred),
                       "fausses alertes": pred[vrai == 0].mean()})   # FP / (FP + VN)
pd.DataFrame(lignes).round(2)
```

→ Le traitement n'est **pas** identique partout :
- **Sexe** : rappel identique (69 %) et fausses alertes quasi égales.
- **Statut marital** : les départs des mariés sont moins bien repérés (59 %, contre 74 % pour les célibataires et 78 % pour les divorcés).
- **Âge** : les 18-29 ans reçoivent plus d'alertes (50 %) et de fausses alertes (39 %) ; chez les 50-60 ans, un départ sur deux est raté (rappel 51 %, fausses alertes 18 %).

Les 18-29 ans partent réellement plus (28 %), ce qui explique une partie des alertes, pas toute la différence d'erreurs. L'âge pèse encore sur le résultat à travers d'autres variables : retirer une colonne ne rend pas le modèle neutre. Les RH doivent le savoir en lisant les scores, et l'audit est à refaire à chaque mise à jour.

```python
# Que gagnerait-on en donnant les variables sensibles au modèle ?
from sklearn.base import clone

X_avec = df.drop(columns=cible_et_id + redondantes)
reg_avec = clone(regression)   # clone : même modèle et mêmes réglages, pas encore entraîné
reg_avec.set_params(prep=preparation(True, num=numeriques + ["Age"], texte=nominales + ["Gender", "MaritalStatus"]))

for nom, modele, entree in [("sans", regression, X), ("avec", reg_avec, X_avec)]:
    auc = cross_val_score(modele, entree, y, groups=groupes, cv=validation, scoring="roc_auc").mean()
    print(f"{nom} les variables sensibles : AUC {auc:.3f}")
print("corrélation Age / TotalWorkingYears :", round(df["Age"].corr(df["TotalWorkingYears"]), 2))
```

→ Ajouter les 3 variables sensibles ne ferait gagner que 0,02 d'AUC (0,775 → 0,796). Ce gain est trop faible pour justifier qu'une personne soit signalée à cause de son âge ou de sa situation familiale : **on les laisse de côté**. La corrélation de 0,68 entre `Age` et `TotalWorkingYears` montre que l'âge reste en partie visible.
