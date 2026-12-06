import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsforecast.models import AutoETS

from pfa_m1.explore import BLEU, ORANGE, TEXTE, TEXTE_2, _enregistrer, _style
from pfa_m1.validation import DEBUT_TEST, MOIS_CHOC, SAISON, validation_glissante

# --- Constantes -------------------------------------------------------------

FORME_ETS = "AZZ"  # erreur additive (on travaille en log) ; tendance et saison choisies par AutoETS
N_JOBS = -1  # tous les cœurs du processeur ; mettre 1 si le calcul bloque sous Windows
ORIGINE_EXEMPLE = pd.Timestamp(DEBUT_TEST) - pd.DateOffset(months=1)  # août 2024, dernière origine avant le test


# --- Préparation ------------------------------------------------------------

def modele_ets():
    """ETS automatique : pour chaque série, AutoETS choisit tendance, saison et α avec l'AICc."""
    return [AutoETS(season_length=SAISON, model=FORME_ETS, alias="ETS")]


def en_log(series):
    """Copie des séries où `y` contient le log du prix."""
    s = series.copy()
    s["y"] = np.log(s["y"])
    return s


# --- Validation glissante ---------------------------------------------------

def prevoir_ets(series, n_jobs=N_JOBS):
    """Validation glissante d'ETS sur le log des prix, prévisions repassées en GNF."""
    prev = validation_glissante(en_log(series), modele_ets(), n_jobs=n_jobs)
    prev["prevision"] = np.exp(prev["prevision"])
    # on remet le prix relevé exact, plutôt que exp(log(prix)) qui peut différer au dernier chiffre
    prix = series[["unique_id", "ds", "y"]]
    return prev.drop(columns="y").merge(prix, on=["unique_id", "ds"])


# --- Ce que choisit AutoETS -------------------------------------------------

def formes_choisies(series, origine=ORIGINE_EXEMPLE):
    """Forme ETS et α retenus pour chaque série, avec les données connues à une origine donnée."""
    lignes = []
    for serie, g in series[series["ds"] <= origine].groupby("unique_id"):
        ets = AutoETS(season_length=SAISON, model=FORME_ETS).fit(np.log(g["y"].values))
        lignes.append({"unique_id": serie, "produit": g["produit"].iloc[0], "marche": g["marche"].iloc[0],
                       "forme": ets.model_["method"], "alpha": ets.model_["par"][0]})
    return pd.DataFrame(lignes)


# --- Figure -----------------------------------------------------------------

def fig_ets_naif(par_mois):
    """Figure 8 : erreur du naïf et d'ETS sur chaque mois de test, mois de choc en gris."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for mois in pd.to_datetime(MOIS_CHOC):
        ax.axvspan(mois - pd.Timedelta(days=15), mois + pd.Timedelta(days=15), color="#ececec", zorder=0)
    for modele, couleur in [("Naïf", BLEU), ("ETS", ORANGE)]:
        mape = par_mois[modele]
        ax.plot(mape.index, mape.values, color=couleur, linewidth=2, marker="o", markersize=4, label=modele)
        ax.annotate(modele, (mape.index[-1], mape.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXTE, fontsize=9)
    ax.set_ylabel("Erreur moyenne (MAPE, en %)", color=TEXTE_2, fontsize=9)
    ax.set_title("Erreur du naïf et d'ETS sur chaque mois de test (mois de choc en gris)",
                 loc="left", color=TEXTE, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    _enregistrer(fig, "fig8_ets_naif.png")
    return fig