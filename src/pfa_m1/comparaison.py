import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon

from pfa_m1.explore import BLEU, GRIS, ORANGE, TEXTE, TEXTE_2, _enregistrer, _style
from pfa_m1.foret import VERT, lire_previsions
from pfa_m1.validation import DOSSIER_TABLES, ajouter_erreurs, echelle_mase, scores_par_serie

# --- Constantes -------------------------------------------------------------

MODELES = ["Naïf", "ETS", "Forêt aléatoire"]  # le naïf saisonnier est laissé de côté : il perd partout
PAIRES = [("Forêt aléatoire", "ETS"), ("Forêt aléatoire", "Naïf"), ("ETS", "Naïf")]  # (modèle A, modèle B)
SEUIL = 0.05 / len(PAIRES)  # trois tests : seuil de 5 % divisé par 3 (correction de Bonferroni)
STYLES = {"Naïf": (BLEU, "o"), "ETS": (ORANGE, "s"), "Forêt aléatoire": (VERT, "^")}  # couleur et forme du point


# --- Erreurs ----------------------------------------------------------------

def charger_erreurs(series):
    """Relit les prévisions des trois modèles et recalcule les erreurs (mois interpolés retirés)."""
    colonnes = ["unique_id", "ds", "cutoff", "modele", "prevision", "y"]
    prev = pd.concat([lire_previsions(nom)[colonnes] for nom in ["naifs", "ets", "foret"]], ignore_index=True)
    prev = prev[prev["modele"].isin(MODELES)]
    return ajouter_erreurs(prev, series)


def mesure_par_serie(err, echelle, mesure):
    """Tableau série × modèle pour une mesure (« mase » ou « mape ») : une ligne par série."""
    return scores_par_serie(err, echelle).pivot(index="unique_id", columns="modele", values=mesure)


# --- Test de Wilcoxon -------------------------------------------------------

def test_wilcoxon(err, echelle):
    """Test de Wilcoxon apparié sur le MASE de chaque série, pour chaque paire ; tableau enregistré."""
    mase = mesure_par_serie(err, echelle, "mase")
    mase_hors = mesure_par_serie(err[~err["choc"]], echelle, "mase")
    mape = mesure_par_serie(err, echelle, "mape")
    lignes = []
    for a, b in PAIRES:
        ecart = mase[a] - mase[b]  # négatif : A se trompe moins que B sur cette série
        lignes.append({
            "comparaison": f"{a} contre {b}",
            "series_ou_A_gagne": int((ecart < 0).sum()),
            "ecart_median_mase": ecart.median(),
            "p_mase": wilcoxon(mase[a], mase[b]).pvalue,
            "p_mase_hors_chocs": wilcoxon(mase_hors[a], mase_hors[b]).pvalue,
            "p_mape": wilcoxon(mape[a], mape[b]).pvalue,
        })
    tableau = pd.DataFrame(lignes).set_index("comparaison")
    tableau["significatif"] = tableau["p_mase"] < SEUIL
    tableau.to_csv(DOSSIER_TABLES / "wilcoxon.csv", float_format="%.4g")
    return tableau


# --- Par série, par produit et par marché ----------------------------------

def ecarts_par_serie(err, echelle, a="Forêt aléatoire", b="ETS"):
    """Écart de MASE entre deux modèles sur chaque série (A moins B), repérée par son produit et son marché."""
    mase = mesure_par_serie(err, echelle, "mase")
    noms = err.groupby("unique_id")[["produit", "marche"]].first()
    return noms.assign(ecart_mase=mase[a] - mase[b]).set_index(["produit", "marche"])["ecart_mase"]


def scores_par_groupe(err, echelle, groupe):
    """MASE moyen de chaque modèle par produit ou par marché (`groupe`), le meilleur, et la MAPE du naïf pour trier."""
    infos = err.groupby("unique_id")[groupe].first()
    tableau = mesure_par_serie(err, echelle, "mase")[MODELES].groupby(infos).mean()
    tableau["meilleur"] = tableau.idxmin(axis=1)
    tableau["foret_bat_ets"] = tableau["Forêt aléatoire"] < tableau["ETS"]
    tableau["mape_naif"] = mesure_par_serie(err, echelle, "mape")["Naïf"].groupby(infos).mean()  # difficulté
    tableau = tableau.sort_values("mape_naif")
    tableau.round(2).to_csv(DOSSIER_TABLES / f"scores_par_{groupe}.csv")
    return tableau


# --- Figure -----------------------------------------------------------------

def fig_par_produit(par_produit):
    """Figure 11 : MASE des trois modèles pour chaque produit, du produit le plus facile au plus difficile."""    
    t = par_produit.iloc[::-1]  # le produit le plus facile en haut
    fig, ax = plt.subplots(figsize=(7, 6))
    for modele in MODELES:
        couleur, forme = STYLES[modele]
        ax.scatter(t[modele], t.index, color=couleur, marker=forme, s=40, label=modele, zorder=3,
                   edgecolors="white", linewidths=1)
    ax.axvline(1, color=GRIS, linewidth=1, linestyle="--", zorder=1)  # erreur habituelle du naïf avant le test
    ax.set_xlabel("MASE moyen (1 = erreur habituelle du naïf avant le test)", color=TEXTE_2, fontsize=9)
    ax.set_title("Erreur des trois modèles par produit, sur les mois de test", loc="left", color=TEXTE, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax, grille="x")
    _enregistrer(fig, "fig11_par_produit.png")
    return fig