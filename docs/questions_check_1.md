1) Les « métriques » sont les notes qui mesurent si un modèle est bon. Selon ce que le client veut, on ne choisit pas la même :
	- Recall : sur tous ceux qui sont vraiment partis, combien en a-t-on repéré ? À privilégier si on veut ne rater aucun départ.
	- Précision : parmi ceux qu'on a annoncés partants, combien sont vraiment partis ? À privilégier si faire de fausses alertes coûte cher.
	- F1 : un compromis entre les deux.
	  
Reponse -> En choisir adapté au 3 rôles plus voir metrique autre cour -> ethique + Savoir EXACTEMENT role chaque metrique et utilité litterature

Précision -> Choix libre. Chaque métrique retenue doit être entièrement expliquée (formule comprise), et il en faut assez pour bien représenter la performance de l'algorithme.

2) Comment utiliser in_out_time ? 9 Mo de donnée brute, trop pour un modèle :
	- la durée moyenne de présence par jour,
	- les heures supplémentaires (plus de 8 h),
	- les retards à l'arrivée,
	- la variabilité des horaires.

Reponse -> tous utile ? moyenne lisse trop par exemple, une autre ex variable nbr fois depasse horaire

3) Variable sensible genre Gender (sexe), Age et MaritalStatus (statut marital) :
	- Les retirer du modèle, pour qu'il ne s'en serve pas.
	- Les garder parce qu'elles aident à prédire.
	- Les garder pour vérifier que le modèle traite chaque groupe de façon équitable (c'est ce qu'on appelle un audit d'équité).

Reponse -> comment s'assurere que sortie modele avc variable sensible n'est pas biaisé ( impossible ?). Meme siça n'a pas influencé instant x, futur ? traiter age autre maniere (categorie) modele ethique prendre modele existant

Précision -> Choix libre, mais voulons-nous utiliser ces données d'un point de vue éthique ? L'âge brut n'est pas possible ; en tranches c'est mieux. Reste à décider si l'algorithme doit trancher selon l'âge (plutôt non).

4) Combien d'algorithmes (une façon d'apprendre à prédire) comparer :
	- Régression logistique : simple, rapide. Elle calcule un score à partir des variables (ex. « +2 ans sans promotion = plus de risque de partir »).
	- Arbre de décision : une suite de questions oui/non (« salaire < X ? ancienneté < 2 ans ? »).
	- Random Forest / Gradient Boosting : des centaines d'arbres combinés. Souvent plus précis, mais c'est une boîte noire.
	
Reponse -> 1 ou plusieur a changer, entre hyperparametre, algorithme, donnée, relation croisée au moins 2 en changeant algo au moins 2 maitrisé à 100% puis 1 ou plus peut etre moins maitrisé mais reflexion appuyé

Précision -> Choix libre. Au moins 2 algorithmes totalement maîtrisés, en justifiant pourquoi le 1er et pourquoi le comparer au 2e.

5) Un modèle interprétable (arbre, régression logistique) est-il privilégié par rapport à un plus performant ? 
	- Interprétable (régression logistique, arbre simple) : on peut dire au client « les gens partent surtout à cause de X et Y ».
	- Performant (forêt, boosting) : il prédit mieux, mais difficile d'expliquer pourquoi.

Reponse ->

Précision -> Question à trancher plus tard (à confirmer). Choisir entre un algorithme entièrement justifiable devant le jury (éthique, directeur, technique), même moins performant, ou l'inverse, et l'assumer.

6) Chaque employé est copié 3 fois, jeu de donné 1470 employé, 1<=>1471, 2<=>1472 etc..., que faire ?
   - Garde tous + decoupage par groupe
   - On ne travaille qu'avec 1470 employé

Reponse -> Vrai doublon ? apres fusion tj doublon ? hasard ? ensuite decider quoi faire ? verifier sur kaagle provenance donné

7) D'un point de vue éthique, vaut-il mieux présenter l'outil au directeur comme un outil d'analyse collective plutôt que de noter chaque employé individuellement ? :
	- identifier les facteurs de risque par service/condition de travail
	- risque de flicage et de "prophétie" autoréalisatrice (tu finiras par partir donc aurevoir)

Reponse -> LEs 2

Précision -> Rendre les deux à la fin : les raisons qui poussent à partir (collectif) et une prédiction par employé (individuel).

8) qu'est-ce qui est le plus grave : rater un salarié qui va partir(faux négatif → privilégier le Recall) ou déclencher une action RH pour quelqu'un qui allait rester (faux positif → privilégier la Précision / le F1) ? »

Reponse -> Ressort matrice de confusion

Précision -> Choix ouvert : décider quelle erreur on minimise en priorité et l'assumer, même si on n'en parle pas forcément.

9) Est ce que pour les truc comme work_life_balance quand 1 des 3 employé du groupe est à Nan, remplacé par la valeur d'un des 2 autres ?

Reponse -> Pas trop fan

10) Graphique savoi lesquels on a choisi

Notes :
- Faire congé, ferie, arêt maladie comment differencier
- est ce que notre algo est le moins biaisé possible ?
- Comparaison 3 modèles, modèle 1470, modele le notre les groupes et modeletout les employé en etudiant les biais
- Combien de jours de congé, vu que congé fixe, voir l'ecart se renseigner ecart-type etc...
- peu de variance -> peu d'importance ? (pour variable)