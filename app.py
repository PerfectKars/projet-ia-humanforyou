"""Application web HumanForYou : score de risque de départ d'un employé.

Lancer avec : streamlit run app.py
Le modèle vient du notebook (cellule « webapp-save »), fichier modele/modele_attrition.joblib.
"""
import os
import time

import joblib
import pandas as pd
import streamlit as st

ROSE, ROSE_FONCE, TEXTE = "#bc4480", "#96285a", "#202e3e"

st.set_page_config(page_title="HumanForYou : risque de départ", page_icon="🌸", layout="centered")
st.markdown(f"""
<style>
.bandeau {{background:{ROSE};color:#fff;padding:1.4rem 1.6rem;border-radius:10px;margin-bottom:1.2rem}}
.bandeau h1 {{color:#fff;font-size:1.7rem;margin:0;padding:0}}
.bandeau p {{margin:.3rem 0 0;opacity:.92}}
.score {{border:2px solid {ROSE};border-radius:10px;padding:1rem 1.4rem;text-align:center}}
.score .valeur {{font-size:2.6rem;font-weight:700;color:{ROSE_FONCE};line-height:1.1}}
.score .niveau {{font-size:1.1rem;color:{TEXTE}}}
.stButton>button, .stDownloadButton>button {{border-radius:30px}}
</style>
<div class="bandeau"><h1>HumanForYou : risque de départ</h1>
<p>Score d'un employé et principales raisons, pour aider les RH à ouvrir la discussion.</p></div>
""", unsafe_allow_html=True)


FICHIER = "modele/modele_attrition.joblib"


@st.cache_resource
def charger(date_fichier):
    # date_fichier sert de clé : le cache se vide quand le notebook régénère le modèle
    return joblib.load(FICHIER)


try:
    contenu = charger(os.path.getmtime(FICHIER))
except (FileNotFoundError, OSError):
    st.error("Modèle introuvable. Exécute la cellule de sauvegarde à la fin du notebook "
             "(fichier modele/modele_attrition.joblib).")
    st.stop()

modele, colonnes, medianes, seuil = contenu["modele"], contenu["colonnes"], contenu["medianes"], contenu["seuil"]
bornes = contenu["bornes"]
prep, reg = modele.named_steps["prep"], modele.named_steps["modele"]
noms_sortie = list(prep.get_feature_names_out())
coef = pd.Series(reg.coef_[0], index=noms_sortie)

LIBELLES = {
    "DistanceFromHome": "Distance domicile-travail", "Education": "Niveau d'études",
    "JobLevel": "Niveau hiérarchique", "MonthlyIncome": "Salaire mensuel",
    "NumCompaniesWorked": "Nombre d'entreprises précédentes", "PercentSalaryHike": "Dernière augmentation (%)",
    "StockOptionLevel": "Niveau de stock-options", "TotalWorkingYears": "Années d'expérience totale",
    "TrainingTimesLastYear": "Formations l'an dernier", "YearsAtCompany": "Ancienneté dans l'entreprise",
    "YearsSinceLastPromotion": "Années depuis la dernière promotion",
    "YearsWithCurrManager": "Années avec le manager actuel", "JobInvolvement": "Implication (avis du manager)",
    "PerformanceRating": "Performance (avis du manager)", "EnvironmentSatisfaction": "Satisfaction : environnement",
    "JobSatisfaction": "Satisfaction : travail", "WorkLifeBalance": "Équilibre vie pro / perso",
    "jours_plus_8h": "Jours de travail au-delà de 8 h", "jours_absents": "Jours d'absence",
    "BusinessTravel": "Fréquence des déplacements",
}
CATEGORIES = {"Department": "Département", "EducationField": "Domaine d'études", "JobRole": "Poste"}
# valeurs les plus fréquentes des données (mode), pour les cases de texte vides d'un CSV
MODES = {"BusinessTravel": "Travel_Rarely", "Department": "Research & Development",
         "EducationField": "Life Sciences", "JobRole": "Sales Executive"}


def libelle(nom):
    for prefixe, texte in CATEGORIES.items():
        if nom.startswith(prefixe + "_"):
            return f"{texte} : {nom[len(prefixe) + 1:]}"
    return LIBELLES.get(nom, nom)


def niveau(score):
    if score >= seuil:
        return "risque élevé"
    return "risque moyen" if score >= 0.3 else "risque faible"


def evaluer(donnees: pd.DataFrame):
    """Renvoie le score, le niveau et les raisons (coefficient × valeur) de chaque ligne."""
    donnees = donnees[colonnes]
    scores = modele.predict_proba(donnees)[:, 1]
    apport = pd.DataFrame(prep.transform(donnees), columns=noms_sortie, index=donnees.index) * coef
    hausse = apport.apply(lambda l: [(libelle(n), v) for n, v in l[l > 0].nlargest(3).items()], axis=1)
    baisse = apport.apply(lambda l: [(libelle(n), v) for n, v in l[l < 0].nsmallest(2).items()], axis=1)
    return scores, hausse, baisse


onglet_saisie, onglet_csv = st.tabs(["Nouvel employé (saisie)", "Import CSV"])

# ---------- Saisie manuelle ----------
with onglet_saisie:
    # hors du formulaire : sinon la case ne peut pas activer ou griser les champs avant l'envoi
    connu = st.checkbox("Les données de badgeuse sont disponibles pour cet employé",
                        help="Décochée (cas d'un nouvel arrivant), l'app utilise la médiane de l'entreprise "
                             "pour les jours au-delà de 8 h et les jours d'absence.")
    with st.form("formulaire"):
        st.subheader("Poste")
        c1, c2 = st.columns(2)
        departement = c1.selectbox("Département", ["Research & Development", "Sales", "Human Resources"])
        poste = c2.selectbox("Poste", ["Research Scientist", "Laboratory Technician", "Sales Executive",
                                       "Manufacturing Director", "Healthcare Representative", "Manager",
                                       "Sales Representative", "Research Director", "Human Resources"])
        niveau_h = c1.number_input("Niveau hiérarchique (1 à 5)", 1, 5, 2)
        voyages = c2.selectbox("Déplacements", ["Travel_Rarely", "Non-Travel", "Travel_Frequently"],
                               format_func={"Non-Travel": "Jamais", "Travel_Rarely": "Rarement",
                                            "Travel_Frequently": "Fréquemment"}.get)
        salaire = c1.number_input("Salaire mensuel", 0, 10_000_000, int(medianes["MonthlyIncome"]), step=1000)
        hausse_sal = c2.number_input("Dernière augmentation (%)", 0, 100, int(medianes["PercentSalaryHike"]))
        stock = c1.number_input("Stock-options", 0, 10, int(medianes["StockOptionLevel"]))
        distance = c2.number_input("Distance domicile-travail (km)", 0, 500, int(medianes["DistanceFromHome"]))

        st.subheader("Parcours")
        c1, c2 = st.columns(2)
        etudes = c1.number_input("Niveau d'études (1 à 5)", 1, 5, 3)
        domaine = c2.selectbox("Domaine d'études", ["Life Sciences", "Medical", "Marketing", "Technical Degree",
                                                    "Human Resources", "Other"])
        experience = c1.number_input("Années d'expérience totale", 0, 60, int(medianes["TotalWorkingYears"]))
        nb_entreprises = c2.number_input("Entreprises précédentes", 0, 30, int(medianes["NumCompaniesWorked"]))
        anciennete = c1.number_input("Ancienneté dans l'entreprise (années)", 0, 60, 0)
        manager = c2.number_input("Années avec le manager actuel", 0, 60, 0)
        promo = c1.number_input("Années depuis la dernière promotion", 0, 60, 0)
        formations = c2.number_input("Formations l'an dernier", 0, 50, int(medianes["TrainingTimesLastYear"]))

        st.subheader("Avis et ressenti (échelles de 1 à 4)")
        c1, c2, c3 = st.columns(3)
        implication = c1.slider("Implication (manager)", 1, 4, 3)
        performance = c2.slider("Performance (manager)", 1, 4, 3,
                                help="Dans les données d'entraînement, seules les notes 3 et 4 existent.")
        env = c3.slider("Satisfaction : environnement", 1, 4, 3)
        sat = c1.slider("Satisfaction : travail", 1, 4, 3)
        equilibre = c2.slider("Équilibre vie pro / perso", 1, 4, 3)

        st.subheader("Badgeuses")
        st.caption("Un nouvel arrivant n'a pas d'historique : cocher la case en haut de page pour saisir ces valeurs, "
                   "sinon la médiane de l'entreprise est utilisée.")
        c1, c2 = st.columns(2)
        j8 = c1.number_input("Jours au-delà de 8 h (sur l'année)", 0, 365, int(medianes["jours_plus_8h"]),
                             disabled=not connu)
        absents = c2.number_input("Jours d'absence", 0, 365, int(medianes["jours_absents"]), disabled=not connu)
        envoyer = st.form_submit_button("Calculer le score", type="primary")

    incoherences = []
    if anciennete > experience:
        incoherences.append("L'ancienneté dans l'entreprise dépasse l'expérience totale.")
    if manager > anciennete:
        incoherences.append("Les années avec le manager dépassent l'ancienneté dans l'entreprise.")
    if promo > anciennete:
        incoherences.append("Les années depuis la dernière promotion dépassent l'ancienneté.")
    if connu and (j8 > 365 - absents):
        incoherences.append("Jours au-delà de 8 h et jours d'absence dépassent 365 jours à eux deux.")
    if envoyer and incoherences:
        for message in incoherences:
            st.error(message)
    elif envoyer:
        ligne = pd.DataFrame([{
            "BusinessTravel": voyages, "Department": departement, "DistanceFromHome": distance,
            "Education": etudes, "EducationField": domaine, "JobLevel": niveau_h, "JobRole": poste,
            "MonthlyIncome": salaire, "NumCompaniesWorked": nb_entreprises, "PercentSalaryHike": hausse_sal,
            "StockOptionLevel": stock, "TotalWorkingYears": experience, "TrainingTimesLastYear": formations,
            "YearsAtCompany": anciennete, "YearsSinceLastPromotion": promo, "YearsWithCurrManager": manager,
            "JobInvolvement": implication, "PerformanceRating": performance, "EnvironmentSatisfaction": env,
            "JobSatisfaction": sat, "WorkLifeBalance": equilibre,
            "jours_plus_8h": j8 if connu else medianes["jours_plus_8h"],
            "jours_absents": absents if connu else medianes["jours_absents"],
        }])
        with st.spinner("Calcul du score en cours…"):
            time.sleep(0.8)   # le calcul est instantané : cette pause rend l'attente visible
            score, hausse, baisse = (r.iloc[0] if hasattr(r, "iloc") else r[0] for r in evaluer(ligne))
        st.markdown(f'<div class="score"><div class="valeur">{score:.2f}</div>'
                    f'<div class="niveau">{niveau(score)} (alerte à partir de {seuil:.2f})</div></div>',
                    unsafe_allow_html=True)
        st.write("")
        g, d = st.columns(2)
        g.markdown("**Ce qui fait monter le score**")
        for nom, v in hausse:
            g.markdown(f"- {nom} **:red[({v:+.2f})]**")
        if not hausse:
            g.markdown("- Aucun facteur marquant")
        d.markdown("**Ce qui le fait baisser**")
        for nom, v in baisse:
            d.markdown(f"- {nom} **:green[({v:+.2f})]**")
        if not baisse:
            d.markdown("- Aucun facteur marquant")
        hors = [f"{libelle(c)} ({ligne.at[0, c]:,.0f}, vu à l'entraînement : {lo:,.0f} à {hi:,.0f})"
                for c, (lo, hi) in bornes.items() if not lo <= ligne.at[0, c] <= hi]
        if hors:
            st.warning("Valeur hors de la plage vue à l'entraînement : " + " ; ".join(hors) +
                       ". Le modèle prolonge simplement sa tendance, le score est moins fiable.")
        st.caption("Chiffres : poids de chaque variable dans le score (coefficient × valeur, en échelle logistique) ; "
                   "positif = pousse vers le départ, négatif = vers le maintien. Le score classe les employés, ce n'est pas une probabilité exacte. Il sert à ouvrir une "
                   "discussion (formation, horaires), jamais à sanctionner : une personne décide, pas le modèle. "
                   "Les liens trouvés sont des associations, pas des causes.")

# ---------- Import CSV ----------
with onglet_csv:
    st.write("Un fichier CSV avec une ligne par employé et les colonnes du modèle "
             "(`EmployeeID` est facultatif et sert à repérer les lignes).")
    modele_csv = pd.DataFrame([medianes | {"BusinessTravel": "Travel_Rarely", "Department": "Sales",
                                           "EducationField": "Marketing", "JobRole": "Sales Executive"}])[colonnes]
    modele_csv.insert(0, "EmployeeID", 1)
    st.download_button("Télécharger un fichier modèle", modele_csv.to_csv(index=False).encode("utf-8"),
                       "modele_employes.csv", "text/csv")
    fichier = st.file_uploader("Importer un CSV", type="csv")
    if fichier:
        donnees = pd.read_csv(fichier)
        manquantes = [c for c in colonnes if c not in donnees.columns]
        if manquantes:
            st.error("Colonnes manquantes : " + ", ".join(manquantes))
        else:
            # relevé avant remplissage, pour dire ce qui a été complété sur chaque ligne
            completees = donnees[colonnes].isna().apply(
                lambda l: ", ".join(CATEGORIES.get(c, libelle(c)) for c in l[l].index), axis=1)
            # texte vide : mode ; les nombres vides sont remplacés par la médiane dans le modèle
            donnees = donnees.fillna(MODES)
            with st.spinner("Calcul des scores en cours…"):
                time.sleep(0.8)
                scores, hausse, _ = evaluer(donnees)
            resultat = pd.DataFrame({
                "EmployeeID": donnees["EmployeeID"] if "EmployeeID" in donnees else donnees.index + 1,
                "score": scores.round(2),
                "niveau": [niveau(s) for s in scores],
                "raisons principales": hausse.apply(lambda l: ", ".join(n for n, _ in l)),
                "valeurs complétées": completees,
            }).sort_values("score", ascending=False)
            hors = int(sum(((donnees[c] < lo) | (donnees[c] > hi)).any() for c, (lo, hi) in bornes.items()))
            if hors:
                st.warning(f"{hors} colonne(s) contiennent des valeurs hors de la plage vue à l'entraînement : "
                           "les scores de ces lignes sont moins fiables.")
            if completees.any():
                st.info(f"{(completees != '').sum()} ligne(s) avaient des cases vides, complétées par la médiane "
                        "(nombres) ou la valeur la plus fréquente (texte) : leurs scores sont moins fiables.")
            st.metric("Employés en alerte", f"{(resultat['score'] >= seuil).sum()} sur {len(resultat)}")
            st.dataframe(resultat, hide_index=True, use_container_width=True)
            st.download_button("Télécharger les résultats", resultat.to_csv(index=False).encode("utf-8"),
                               "resultats_attrition.csv", "text/csv")
