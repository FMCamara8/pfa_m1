import matplotlib.pyplot as plt
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import Naive, SeasonalNaive

from pfa_m1.clean_prices import RACINE
from pfa_m1.explore import BLEU, ORANGE, GRIS, TEXTE, TEXTE_2, _enregistrer, _style, charger_propres

# --- Constantes -------------------------------------------------------------

FIN_DONNEES = "2026-07-01"  # dernier mois utilisé : août 2026, dernier mois publié, est écarté par prudence
DEBUT_TEST = "2024-09-01"  # premier mois prévu : en août 2024, tous les prix recopient ceux de juillet 2024
HORIZON = 1  # on prévoit le mois suivant
SAISON = 12  # données mensuelles : la saison revient tous les 12 mois
MOIS_CHOC = ["2025-01-01", "2025-07-01"]  # mouvements communs les plus forts, repérés à l'exploration

DOSSIER_PREVISIONS = RACINE / "data" / "previsions"
DOSSIER_TABLES = RACINE / "reports" / "tables"

NOMS_MESURES = {
    "mae": "MAE (GNF)",
    "mape": "MAPE (%)",
    "mase": "MASE",
    "mape_hors_chocs": "MAPE hors chocs (%)",
    "mase_hors_chocs": "MASE hors chocs",
}


# --- Préparation ------------------------------------------------------------

def charger_series(fin=FIN_DONNEES):
    """Prix propres jusqu'au mois `fin`, avec les noms de colonnes attendus par statsforecast."""
    df = charger_propres()
    df = df[df["date"] <= fin]
    df = df.rename(columns={"serie": "unique_id", "date": "ds", "price": "y"})
    return df.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def part_inchangee_par_mois(series):
    """Part des séries dont le prix est le même que le mois précédent, mois par mois (en %)."""
    variation = series.groupby("unique_id")["y"].diff().dropna()
    return variation.eq(0).groupby(series["ds"]).mean() * 100


def mois_de_test():
    """Les mois prévus pendant le test, de `DEBUT_TEST` à `FIN_DONNEES`."""
    return pd.date_range(DEBUT_TEST, FIN_DONNEES, freq="MS")


def modeles_naifs():
    """Les deux prévisions de référence : le prix du mois dernier, et celui du même mois l'an dernier."""
    return [Naive(alias="Naïf"), SeasonalNaive(season_length=SAISON, alias="Naïf saisonnier")]


# --- Validation glissante ---------------------------------------------------

def validation_glissante(series, modeles, n_jobs=1):
    """Prévoit chaque mois de test à partir des mois qui le précèdent, en réentraînant les modèles à chaque fois."""
    sf = StatsForecast(models=modeles, freq="MS", n_jobs=n_jobs)
    cv = sf.cross_validation(df=series[["unique_id", "ds", "y"]], h=HORIZON,
                             step_size=1, n_windows=len(mois_de_test()))
    return cv.melt(id_vars=["unique_id", "ds", "cutoff", "y"], var_name="modele", value_name="prevision")


def ajouter_erreurs(prev, series):
    """Ajoute l'erreur en GNF et en %, marque les mois de choc et retire les mois interpolés (pas de vrai relevé)."""
    infos = series[["unique_id", "ds", "interpole", "produit", "marche"]]
    prev = prev.merge(infos, on=["unique_id", "ds"])
    prev = prev[~prev["interpole"]].drop(columns="interpole")
    prev["erreur_abs"] = (prev["y"] - prev["prevision"]).abs()
    prev["erreur_pct"] = prev["erreur_abs"] / prev["y"] * 100
    prev["choc"] = prev["ds"].isin(pd.to_datetime(MOIS_CHOC))
    return prev


# --- Mesures d'erreur -------------------------------------------------------

def echelle_mase(series, premiere_origine):
    """Erreur moyenne du naïf sur le passé de chaque série, jusqu'à la première origine : le dénominateur du MASE."""
    passe = series[series["ds"] <= premiere_origine]
    ecart = passe.groupby("unique_id")["y"].diff().abs()
    return ecart.groupby(passe["unique_id"]).mean()


def scores_par_serie(err, echelle):
    """MAE, MAPE et MASE de chaque modèle sur chaque série."""
    s = err.groupby(["modele", "unique_id"]).agg(
        mae=("erreur_abs", "mean"),
        mape=("erreur_pct", "mean"),
    ).reset_index()
    s["mase"] = s["mae"] / s["unique_id"].map(echelle)
    return s


def tableau_scores(err, echelle):
    """Moyenne des séries pour chaque mesure, avec et sans les mois de choc : chaque série compte autant."""
    tout = scores_par_serie(err, echelle).groupby("modele")[["mae", "mape", "mase"]].mean()
    hors = scores_par_serie(err[~err["choc"]], echelle).groupby("modele")[["mape", "mase"]].mean()
    tableau = tout.join(hors.add_suffix("_hors_chocs"))
    return tableau.sort_values("mase").rename(columns=NOMS_MESURES)


def erreur_par_mois(err):
    """MAPE de chaque modèle, mois de test par mois de test."""
    return err.groupby(["ds", "modele"])["erreur_pct"].mean().unstack()


# --- Sorties ----------------------------------------------------------------

def enregistrer(prev, tableau, nom):
    """Écrit les prévisions dans `data/previsions/` et le tableau des scores dans `reports/tables/`."""
    DOSSIER_PREVISIONS.mkdir(parents=True, exist_ok=True)
    DOSSIER_TABLES.mkdir(parents=True, exist_ok=True)
    prev.to_csv(DOSSIER_PREVISIONS / f"previsions_{nom}.csv", index=False)
    tableau.round(2).to_csv(DOSSIER_TABLES / f"scores_{nom}.csv")


def fig_erreur_par_mois(par_mois, modele="Naïf"):
    """Figure 7 : erreur moyenne d'un modèle sur chaque mois de test, mois de choc en orange."""
    mape = par_mois[modele]
    chocs = pd.to_datetime(MOIS_CHOC)
    couleurs = [ORANGE if mois in chocs else BLEU for mois in mape.index]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(mape.index, mape.values, width=25, color=couleurs)
    ax.axhline(mape.mean(), color=GRIS, linewidth=1, linestyle="--")
    ax.set_ylabel("Erreur moyenne (MAPE, en %)", color=TEXTE_2, fontsize=9)
    ax.set_title(f"Erreur de la prévision « {modele} » sur chaque mois de test",
                 loc="left", color=TEXTE, fontsize=11)
    _style(ax)
    _enregistrer(fig, "fig7_erreur_naif.png")
    return fig