from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# --- Constantes -------------------------------------------------------------

RACINE = Path(__file__).resolve().parents[2]
FICHIER_PROPRE = RACINE / "data" / "clean" / "prix_propres.csv"
DOSSIER_FIGURES = RACINE / "reports" / "figures"

# Premier mois où les 240 series ont toutes un prix
DEBUT_COMMUN = "2020-10-01"

NOMS_PRODUITS = {
    "Beans (niebe, white)": "Niébé blanc",
    "Bread": "Pain",
    "Cassava meal (gari)": "Gari",
    "Chili (red, dry raw)": "Piment rouge sec",
    "Eggplants": "Aubergines",
    "Fish": "Poisson frais",
    "Fish (dry)": "Poisson séché",
    "Fonio": "Fonio",
    "Groundnuts (shelled)": "Arachides décortiquées",
    "Maize": "Maïs",
    "Meat (beef)": "Viande de boeuf",
    "Oil (palm)": "Huile de palme",
    "Oil (vegetable)": "Huile végétale",
    "Onions (imported)": "Oignons importés",
    "Potatoes": "Pomme de terre",
    "Rice (imported)": "Riz importé",
    "Rice (local)": "Riz local",
    "Salt": "Sel",
    "Sugar": "Sucre",
    "Tomatoes": "Tomates",
}

NOM_MARCHES = {
    "Beyla": "Beyla",
    "Boké": "Boké",
    "Conakry-Madina": "Madina (Conakry)",
    "Dibida (Kankan)": "Dibida (Kankan)",
    "Faranah": "Faranah",
    "Grand Marché (Nzerekore)": "Grand marché (Nzérékoré)",
    "Gueckedou": "Guéckédou",
    "Kissidougou": "Kissidougou",
    "Koundara": "Koundara",
    "Lola": "Lola",
    "Macenta": "Macenta",
    "Marché central (Labé)": "Marché central (Labé)",
}

# Couleurs des figures
BLEU = "#257de0"
BLEU_CLAIR = "#cce3fd"
ORANGE = "#f47230"
ROUGE = "#ec4647"
GRIS = "#b3b3b3"
TEXTE = "#191919"
TEXTE_2 = "#666666"

# --- Chargement -------------------------------------------------------------

def charger_propres(chemin=FICHIER_PROPRE):
    df = pd.read_csv(chemin, parse_dates=["date"])
    df["produit"] = df["commodity"].map(NOMS_PRODUITS)
    df["marche"] = df["market"].map(NOM_MARCHES)
    return df


# --- Tendances --------------------------------------------------------------

def indices_produits(df, debut=DEBUT_COMMUN):
    """Prix médian des 12 marchés, mois par mois, en base 100 au mois `debut`."""
    periode = df[df["date"] >= debut]
    mediane = periode.groupby(["date", "produit"])["price"].median().unstack()
    return mediane / mediane.iloc[0] * 100


def indice_global(indices):
    """Moyenne géométrique des 20 indices : chaque produit compte pareil."""
    return np.exp(np.log(indices).mean(axis=1))


def hausse_par_produit(indices):
    """Hausse totale e,tre le premier et le dernier mois, en %."""
    return (indices.iloc[-1] - 100).sort_values()


# --- Figures ----------------------------------------------------------------

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRIS)
    ax.tick_params(colors=TEXTE_2, labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _enregistrer(fig, nom):
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(DOSSIER_FIGURES / nom, dpi=200, bbox_inches="tight")


def fig_tendance(indices):
    glob = indice_global(indices)
    q1 = indices.quantile(0.25, axis=1)
    q3 = indices.quantile(0.75, axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(indices.index, q1, q3, color=BLEU_CLAIR, linewidth=0,
                    label="La moitié des produits (entre le 1er et le 3e quartile)")
    ax.plot(glob.index, glob, color=BLEU, linewidth=2, label="Indice des 20 produits")
    ax.axhline(100, color=GRIS, linewidth=1, linestyle="--")
    ax.annotate(f"{glob.iloc[-1]:.0f}", (glob.index[-1], glob.iloc[-1]),
                xytext=(6, 0), textcoords="offset points", va="center", color=TEXTE, fontsize=9)
    ax.set_ylabel("Indice (100 = octobre 2020)", color=TEXTE_2, fontsize=9)
    ax.set_title("Prix alimentaires en Guinée depuis octobre 2020", loc="left", color=TEXTE, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    _enregistrer(fig, "fig1_tendance.png")
    return fig


def fig_hausse_produits(indices):
    hausse = hausse_par_produit(indices)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(hausse.index, hausse.values, color=BLEU, height=0.7)
    for y, v in enumerate(hausse.values):
        ax.text(v + 3, y, f"+{v:.0f} %", va="center", fontsize=8, color=TEXTE_2)
    ax.set_xlabel("Hausse du prix médian entre octobre 2020et août 2026 (en %)", fontsize=9, color=TEXTE_2)
    ax.set_title("Hausse des prix par produit", loc="left", color=TEXTE, fontsize=11)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    _enregistrer(fig, "fig2_hausse_produits.png")
    return fig