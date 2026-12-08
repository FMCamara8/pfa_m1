from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import Differences
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from pfa_m1.ets import en_log
from pfa_m1.explore import BLEU, ORANGE, TEXTE, TEXTE_2, _enregistrer, _style
from pfa_m1.validation import (
    DEBUT_TEST,
    DOSSIER_PREVISIONS,
    DOSSIER_TABLES,
    HORIZON,
    MOIS_CHOC,
    ajouter_erreurs,
    echelle_mase,
    mois_de_test,
    scores_par_serie,
)

# --- Constantes -------------------------------------------------------------

RETARDS = [1, 2, 3, 12]  # variations des trois derniers mois et du même mois l'an dernier
FENETRES = [6, 12]  # moyennes des variations sur les 6 et les 12 derniers mois
VARIABLES_FIXES = ["produit", "marche"]  # ne changent pas d'un mois à l'autre dans une série

N_ARBRES = 500  # pas réglé : en régression, plus d'arbres ne fait pas monter l'erreur attendue (Probst et Boulesteix, 2018)
N_JOBS = -1  # tous les cœurs du processeur ; mettre 1 si le calcul bloque sous Windows

# Réglage : validation glissante sur les 12 mois qui précèdent le test, août 2024 exclu (recopie de juillet)
FIN_REGLAGE = pd.Timestamp(DEBUT_TEST) - pd.DateOffset(months=2)  # juillet 2024, dernier mois prévu au réglage
N_MOIS_REGLAGE = 12  # mois prévus pendant le réglage : d'août 2023 à juillet 2024
PARTS_VARIABLES = [1 / 3, 0.5, 1.0]  # part des variables proposées à chaque question (1/3 : conseil de Breiman)
TAILLES_FEUILLE = [1, 5, 20]  # nombre minimal de lignes dans une feuille

N_REPETITIONS = 10  # importance : nombre de mélanges de chaque variable, à chaque mois de test
VERT = "#2a9d6f"  # couleur de la forêt dans les figures (naïf en bleu, ETS en orange)

NOMS_VARIABLES = {
    "y": "variation à prévoir",
    "lag1": "retard 1",
    "lag2": "retard 2",
    "lag3": "retard 3",
    "lag12": "retard 12",
    "rolling_mean_lag1_window_size6": "moyenne des 6 derniers mois",
    "rolling_mean_lag1_window_size12": "moyenne des 12 derniers mois",
    "month": "mois",
    "produit": "produit (numéro)",
    "marche": "marché (numéro)",
}


# --- Préparation ------------------------------------------------------------

def preparer(series):
    """Log des prix, et un numéro par produit et par marché (la forêt n'accepte que des nombres)."""
    d = en_log(series)[["unique_id", "ds", "y"] + VARIABLES_FIXES]
    for col in VARIABLES_FIXES:
        d[col] = d[col].astype("category").cat.codes  # numéros dans l'ordre alphabétique
    return d


def foret(part_variables, taille_feuille):
    """Une forêt aléatoire de `N_ARBRES` arbres, avec les deux réglages donnés."""
    return RandomForestRegressor(n_estimators=N_ARBRES, max_features=part_variables,
                                 min_samples_leaf=taille_feuille, random_state=42, n_jobs=N_JOBS)


def avec_variables(modeles):
    """Prévision qui fabrique les variables : retards et moyennes des variations du log, mois de l'année."""
    return MLForecast(
        models=modeles,
        freq="MS",
        target_transforms=[Differences([1])],  # la forêt apprend la variation du mois, pas le prix
        lags=RETARDS,
        lag_transforms={1: [RollingMean(window_size=f) for f in FENETRES]},  # décalées d'un mois : pas de fuite
        date_features=["month"],
    )


def tableau_appris(series, origine):
    """Le tableau d'apprentissage à une origine : une ligne par série et par mois, variations en log × 100."""
    d = preparer(series[series["ds"] <= origine])
    X = avec_variables([]).preprocess(d, static_features=VARIABLES_FIXES)
    variations = ["y"] + [c for c in X.columns if c.startswith(("lag", "rolling"))]
    X[variations] = X[variations] * 100
    return X.rename(columns=NOMS_VARIABLES)


# --- Validation glissante ---------------------------------------------------

def validation_foret(series, modele, mois_prevus):
    """Validation glissante d'une forêt : pour chaque mois prévu, une forêt neuve apprend sur tout ce qui précède."""
    d = preparer(series)
    resultats = []
    # une forêt à la fois : la `cross_validation` de mlforecast les garde toutes et sature la mémoire
    for mois in mois_prevus:
        origine = mois - pd.DateOffset(months=1)
        fc = avec_variables({"prevision": modele}).fit(d[d["ds"] <= origine], static_features=VARIABLES_FIXES)
        prev = fc.predict(h=HORIZON)
        prev["cutoff"] = origine
        resultats.append(prev)
    prev = pd.concat(resultats, ignore_index=True)
    prev["modele"] = "Forêt aléatoire"
    prev["prevision"] = np.exp(prev["prevision"])  # dernier log + variation prévue, repassé en GNF
    return prev.merge(series[["unique_id", "ds", "y"]], on=["unique_id", "ds"])


# --- Réglage ----------------------------------------------------------------

def mois_de_reglage():
    """Les mois prévus pendant le réglage : les `N_MOIS_REGLAGE` mois jusqu'à `FIN_REGLAGE`."""
    return pd.date_range(end=FIN_REGLAGE, periods=N_MOIS_REGLAGE, freq="MS")


def regler_foret(series):
    """Essaie chaque couple de réglages sur les mois qui précèdent le test ; tableau trié par MASE, enregistré."""
    passe = series[series["ds"] <= FIN_REGLAGE]
    echelle = echelle_mase(passe, FIN_REGLAGE - pd.DateOffset(months=N_MOIS_REGLAGE))
    lignes = []
    for part, taille in product(PARTS_VARIABLES, TAILLES_FEUILLE):
        err = ajouter_erreurs(validation_foret(passe, foret(part, taille), mois_de_reglage()), passe)
        scores = scores_par_serie(err, echelle)
        lignes.append({"part_variables": part, "taille_feuille": taille,
                       "mape": scores["mape"].mean(), "mase": scores["mase"].mean()})
        print(f"Variables {part:.2f}, feuilles de {taille} : MASE {lignes[-1]['mase']:.3f}")
    tableau = pd.DataFrame(lignes).sort_values("mase").reset_index(drop=True)
    DOSSIER_TABLES.mkdir(parents=True, exist_ok=True)
    tableau.round({"mape": 3, "mase": 3}).to_csv(DOSSIER_TABLES / "reglage_foret.csv", index=False)  # part exacte (1/3)
    return tableau


# --- Test -------------------------------------------------------------------

def foret_retenue(reglage):
    """La forêt au meilleur réglage : la première ligne du tableau rendu par `regler_foret`."""
    meilleur = reglage.iloc[0]
    return foret(float(meilleur["part_variables"]), int(meilleur["taille_feuille"]))


def prevoir_foret(series, reglage):
    """Validation glissante de la forêt retenue sur les mois de test, prévisions en GNF."""
    return validation_foret(series, foret_retenue(reglage), mois_de_test())


def variation_prevue(prev, series):
    """Variation prévue par rapport au dernier prix connu à l'origine, en log × 100."""
    dernier = series[["unique_id", "ds", "y"]].rename(columns={"ds": "cutoff", "y": "dernier_prix"})
    p = prev.merge(dernier, on=["unique_id", "cutoff"])
    return np.log(p["prevision"] / p["dernier_prix"]) * 100


def lire_previsions(nom):
    """Relit les prévisions enregistrées par un notebook précédent (`nom` : « naifs » ou « ets »)."""
    return pd.read_csv(DOSSIER_PREVISIONS / f"previsions_{nom}.csv", parse_dates=["ds", "cutoff"])


# --- Importance des variables -----------------------------------------------

def importance_variables(series, reglage):
    """Pour chaque variable, hausse de l'erreur quand on la mélange (mois de test) et part MDI ; tableau enregistré."""
    d = preparer(series)
    sans_variables = avec_variables([])  # sert seulement à fabriquer le tableau du mois prévu
    permutation, mdi = [], []
    for mois in mois_de_test():
        origine = mois - pd.DateOffset(months=1)
        fc = avec_variables({"prevision": foret_retenue(reglage)})
        fc.fit(d[d["ds"] <= origine], static_features=VARIABLES_FIXES)
        modele = fc.models_["prevision"]
        # lignes du mois prévu : variables calculées sur le passé, `y` = variation réellement observée
        lignes = sans_variables.preprocess(d[d["ds"] <= mois], static_features=VARIABLES_FIXES)
        lignes = lignes[lignes["ds"] == mois].merge(series[["unique_id", "ds", "interpole"]])
        lignes = lignes[~lignes["interpole"]]  # on ne note que les vrais relevés
        X = lignes[modele.feature_names_in_]
        res = permutation_importance(modele, X, lignes["y"], scoring="neg_mean_absolute_error",
                                     n_repeats=N_REPETITIONS, random_state=42, n_jobs=1)
        permutation.append(res.importances_mean * 100)  # en log × 100, comme les variations
        mdi.append(modele.feature_importances_ * 100)
    noms = [NOMS_VARIABLES[c] for c in X.columns]
    tableau = pd.DataFrame({"hausse_erreur": np.mean(permutation, axis=0),
                            "part_mdi": np.mean(mdi, axis=0)}, index=noms)
    tableau.index.name = "variable"
    tableau = tableau.sort_values("hausse_erreur", ascending=False)
    tableau.round(3).to_csv(DOSSIER_TABLES / "importance_foret.csv")
    return tableau


# --- Figures ----------------------------------------------------------------

def fig_trois_modeles(par_mois):
    """Figure 9 : erreur du naïf, d'ETS et de la forêt sur chaque mois de test, mois de choc en gris."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for mois in pd.to_datetime(MOIS_CHOC):
        ax.axvspan(mois - pd.Timedelta(days=15), mois + pd.Timedelta(days=15), color="#ececec", zorder=0)
    for modele, couleur in [("Naïf", BLEU), ("ETS", ORANGE), ("Forêt aléatoire", VERT)]:
        mape = par_mois[modele]
        ax.plot(mape.index, mape.values, color=couleur, linewidth=2, marker="o", markersize=4, label=modele)
    ax.set_ylabel("Erreur moyenne (MAPE, en %)", color=TEXTE_2, fontsize=9)
    ax.set_title("Erreur des trois modèles sur chaque mois de test (mois de choc en gris)",
                 loc="left", color=TEXTE, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    _enregistrer(fig, "fig9_trois_modeles.png")
    return fig


def fig_importance(importance):
    """Figure 10 : hausse de l'erreur de la forêt quand on mélange chaque variable (importance par permutation)."""
    imp = importance["hausse_erreur"].sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color=VERT, height=0.6)
    ax.axvline(0, color=TEXTE_2, linewidth=0.8)
    ax.set_xlabel("Hausse de l'erreur absolue moyenne (variation en log × 100)", color=TEXTE_2, fontsize=9)
    ax.set_title("Importance des variables de la forêt, mesurée sur les mois de test",
                 loc="left", color=TEXTE, fontsize=11)
    _style(ax, grille="x")
    _enregistrer(fig, "fig10_importance.png")
    return fig