import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from pfa_m1.clean_prices import DOSSIER_PROPRE, RACINE

# --- Constantes -------------------------------------------------------------

FICHIER_PROPRE = DOSSIER_PROPRE / "prix_propres.csv"
DOSSIER_FIGURES = RACINE / "reports" / "figures"

DEBUT_COMMUN = "2020-10-01"  # premier mois où toutes les séries retenues ont un prix
RUPTURE_MADINA = "2024-02-01"  # changement probable de collecte à Madina
SEUIL_CHOC = 3  # variation médiane (en %) à partir de laquelle un mois est mis en couleur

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
    "Meat (beef)": "Viande de bœuf",
    "Oil (palm)": "Huile de palme",
    "Oil (vegetable)": "Huile végétale",
    "Onions (imported)": "Oignons importés",
    "Potatoes": "Pommes de terre",
    "Rice (imported)": "Riz importé",
    "Rice (local)": "Riz local",
    "Salt": "Sel",
    "Sugar": "Sucre",
    "Tomatoes": "Tomates",
}

NOMS_MARCHES = {
    "Beyla": "Beyla",
    "Boke": "Boké",
    "Conakry-Madina": "Madina (Conakry)",
    "Dibida (Kankan)": "Dibida (Kankan)",
    "Faranah": "Faranah",
    "Grand marché (Nzerekore)": "Grand marché (Nzérékoré)",
    "Gueckedou": "Guéckédou",
    "Kissidougou": "Kissidougou",
    "Koundara": "Koundara",
    "Lola": "Lola",
    "Macenta": "Macenta",
    "Marché central (Labé)": "Marché central (Labé)",
}

NOMS_MOIS = ["janvier", "février", "mars", "avril", "mai", "juin",
             "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
INITIALES_MOIS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

# Couleurs des figures
BLEU = "#257de0"
BLEU_CLAIR = "#cce3fd"
ORANGE = "#f47230"
GRIS = "#b3b3b3"
TEXTE = "#191919"
TEXTE_2 = "#666666"


# --- Chargement -------------------------------------------------------------

def charger_propres(chemin=FICHIER_PROPRE):
    """Lit les prix propres et ajoute les noms français des produits et des marchés."""
    df = pd.read_csv(chemin, parse_dates=["date"])
    df["produit"] = df["commodity"].map(NOMS_PRODUITS)
    df["marche"] = df["market"].map(NOMS_MARCHES)
    return df


# --- Tendances --------------------------------------------------------------

def indices_produits(df, debut=DEBUT_COMMUN):
    """Prix médian des marchés, mois par mois et produit par produit, en base 100 au mois `debut`."""
    periode = df[df["date"] >= debut]
    mediane = periode.groupby(["date", "produit"])["price"].median().unstack()
    return mediane / mediane.iloc[0] * 100


def indice_global(indices):
    """Moyenne géométrique des indices des produits : chaque produit compte pareil."""
    return np.exp(np.log(indices).mean(axis=1))


def hausse_par_produit(indices):
    """Hausse totale entre le premier et le dernier mois, en %."""
    return (indices.iloc[-1] - 100).sort_values()


# --- Saisonnalité -----------------------------------------------------------

def grille_log(df):
    """Une ligne par mois, une colonne par série, en log du prix."""
    return np.log(df.pivot(index="date", columns="serie", values="price"))


def moyenne_mobile_2x12(grille):
    """Moyenne sur 13 mois centrés, les deux bouts comptant pour moitié."""
    return grille.rolling(12).mean().rolling(2).mean().shift(-6)


def profil_saisonnier(df):
    """Écart moyen à la tendance, par produit et par mois de l'année (en %)."""
    lg = grille_log(df)
    ecart = (lg - moyenne_mobile_2x12(lg)).stack().dropna()
    ecart = ecart.rename("ecart").reset_index()
    produits = df[["serie", "produit"]].drop_duplicates()
    ecart = ecart.merge(produits, on="serie")
    ecart["mois"] = ecart["date"].dt.month
    return ecart.groupby(["produit", "mois"])["ecart"].mean().unstack() * 100


def amplitude_saisonniere(profil):
    """Écart entre le mois le plus cher et le moins cher de l'année, en points de %."""
    return (profil.max(axis=1) - profil.min(axis=1)).sort_values()


# --- Marchés ----------------------------------------------------------------

def ecart_marches(df, debut=DEBUT_COMMUN):
    """Écart moyen de chaque marché au prix médian des marchés (même produit, même mois), en %."""
    d = df[df["date"] >= debut].copy()
    mediane = d.groupby(["date", "produit"])["price"].transform("median")
    d["ecart"] = np.log(d["price"] / mediane)
    moyenne = d.groupby("marche")["ecart"].mean()
    return ((np.exp(moyenne) - 1) * 100).sort_values()


def dispersion_produits(df, debut=DEBUT_COMMUN):
    """Prix du marché le plus cher divisé par celui du moins cher (médiane des mois)."""
    d = df[df["date"] >= debut]
    par_mois = d.groupby(["produit", "date"])["price"]
    rapport = par_mois.max() / par_mois.min()
    return rapport.groupby("produit").median().sort_values()


# --- Variations d'un mois à l'autre -----------------------------------------

def variations(df):
    """Ajoute la variation du log du prix par rapport au mois précédent de la même série."""
    d = df.sort_values(["serie", "date"]).copy()
    d["variation"] = np.log(d["price"]).groupby(d["serie"]).diff()
    return d.dropna(subset=["variation"])


def part_inchangee(var):
    """Part des mois où le prix ne bouge pas, par produit, en %."""
    inchange = var["variation"] == 0
    return (inchange.groupby(var["produit"]).mean() * 100).sort_values()


def variation_mediane(var):
    """Variation médiane de toutes les séries, mois par mois, en %."""
    return var.groupby("date")["variation"].median() * 100


def gros_mouvements(var, seuil=1.5):
    """Nombre de séries dont le prix est multiplié ou divisé par au moins `seuil`, mois par mois."""
    gros = var["variation"].abs() > np.log(seuil)
    return gros.groupby(var["date"]).sum()


# --- Figures ----------------------------------------------------------------

def nom_du_mois(date):
    """Écrit une date sous la forme « octobre 2020 », pour les titres et les légendes."""
    date = pd.Timestamp(date)
    return f"{NOMS_MOIS[date.month - 1]} {date.year}"


def _style(ax, grille="y"):
    """Style commun : pas de cadre en haut ni à droite, quadrillage léger sur l'axe `grille`."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRIS)
    ax.tick_params(colors=TEXTE_2, labelsize=9)
    ax.grid(axis=grille, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _enregistrer(fig, nom):
    """Enregistre la figure dans `reports/figures/`."""
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(DOSSIER_FIGURES / nom, dpi=200, bbox_inches="tight")


def fig_tendance(indices):
    """Figure 1 : indice de tous les produits, avec la moitié centrale des produits en fond."""
    glob = indice_global(indices)
    q1 = indices.quantile(0.25, axis=1)
    q3 = indices.quantile(0.75, axis=1)
    debut = nom_du_mois(indices.index[0])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(indices.index, q1, q3, color=BLEU_CLAIR, linewidth=0,
                    label="La moitié des produits (entre le 1er et le 3e quartile)")
    ax.plot(glob.index, glob, color=BLEU, linewidth=2, label=f"Indice des {indices.shape[1]} produits")
    ax.axhline(100, color=GRIS, linewidth=1, linestyle="--")
    ax.annotate(f"{glob.iloc[-1]:.0f}", (glob.index[-1], glob.iloc[-1]),
                xytext=(6, 0), textcoords="offset points", va="center", color=TEXTE, fontsize=9)
    ax.set_ylabel(f"Indice (100 = {debut})", color=TEXTE_2, fontsize=9)
    ax.set_title(f"Prix alimentaires en Guinée depuis {debut}", loc="left", color=TEXTE, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    _enregistrer(fig, "fig1_tendance.png")
    return fig


def fig_hausse_produits(indices):
    """Figure 2 : hausse du prix médian de chaque produit sur la période commune."""
    hausse = hausse_par_produit(indices)
    periode = f"entre {nom_du_mois(indices.index[0])} et {nom_du_mois(indices.index[-1])}"
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(hausse.index, hausse.values, color=BLEU, height=0.7)
    for y, v in enumerate(hausse.values):
        ax.text(v + 3, y, f"{v:+.0f} %", va="center", fontsize=8, color=TEXTE_2)
    ax.set_xlabel(f"Hausse du prix médian {periode} (en %)", fontsize=9, color=TEXTE_2)
    ax.set_title("Hausse des prix par produit", loc="left", color=TEXTE, fontsize=11)
    _style(ax, grille="x")
    _enregistrer(fig, "fig2_hausse_produits.png")
    return fig


def fig_saisonnalite(profil):
    """Figure 3 : carte de chaleur des écarts saisonniers, du produit le moins au plus saisonnier."""
    ordre = amplitude_saisonniere(profil).index
    profil = profil.loc[ordre]
    borne = np.abs(profil.values).max()
    couleurs = LinearSegmentedColormap.from_list("saison", [BLEU, "white", ORANGE])
    fig, ax = plt.subplots(figsize=(7, 7))
    image = ax.imshow(profil, cmap=couleurs, vmin=-borne, vmax=borne, aspect="auto")
    ax.set_xticks(range(12), INITIALES_MOIS)
    ax.set_yticks(range(len(profil)), profil.index)
    ax.tick_params(colors=TEXTE_2, labelsize=9, length=0)
    for cote in ax.spines.values():
        cote.set_visible(False)
    barre = fig.colorbar(image, ax=ax, shrink=0.6)
    barre.set_label("Écart à la tendance (en %)", color=TEXTE_2, fontsize=9)
    barre.outline.set_visible(False)
    ax.set_title("Saisonnalité des prix, du moins au plus saisonnier", loc="left", color=TEXTE, fontsize=11)
    _enregistrer(fig, "fig3_saisonnalite.png")
    return fig


def fig_marches(df):
    """Figure 4 : écart de chaque marché à la médiane, sur la période commune et depuis la rupture de Madina."""
    tout = ecart_marches(df)
    recent = ecart_marches(df, debut=RUPTURE_MADINA).loc[tout.index]
    periode = f"{nom_du_mois(DEBUT_COMMUN).capitalize()} à {nom_du_mois(df['date'].max())}"
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(tout.index, tout.values, color=BLEU, height=0.6, label=periode)
    ax.scatter(recent.values, recent.index, color=ORANGE, zorder=3, label=f"Depuis {nom_du_mois(RUPTURE_MADINA)}")
    ax.axvline(0, color=GRIS, linewidth=1)
    ax.set_xlabel(f"Écart au prix médian des {len(tout)} marchés (en %)", fontsize=9, color=TEXTE_2)
    ax.set_title("Marchés plus chers et moins chers que la médiane", loc="left", color=TEXTE, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax, grille="x")
    _enregistrer(fig, "fig4_marches.png")
    return fig


def fig_volatilite(var):
    """Figure 5 : part des mois où le prix ne change pas, par produit."""
    part = part_inchangee(var)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(part.index, part.values, color=BLEU, height=0.7)
    for y, v in enumerate(part.values):
        ax.text(v + 1, y, f"{v:.0f} %", va="center", fontsize=8, color=TEXTE_2)
    ax.set_xlabel("Part des mois où le prix ne change pas (en %)", fontsize=9, color=TEXTE_2)
    ax.set_title("Des prix qui bougent rarement d'un mois à l'autre", loc="left", color=TEXTE, fontsize=11)
    _style(ax, grille="x")
    _enregistrer(fig, "fig5_volatilite.png")
    return fig


def fig_chocs(var, debut=DEBUT_COMMUN):
    """Figure 6 : variation médiane de toutes les séries, mois par mois, avec les chocs en orange."""
    med = variation_mediane(var).loc[debut:]
    nb_series = var["serie"].nunique()
    couleurs = [ORANGE if abs(v) >= SEUIL_CHOC else BLEU for v in med.values]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(med.index, med.values, width=25, color=couleurs)
    ax.axhline(0, color=GRIS, linewidth=1)
    ax.set_ylabel(f"Variation médiane des {nb_series} séries (en %)", color=TEXTE_2, fontsize=9)
    ax.set_title("Mois où tous les prix bougent ensemble", loc="left", color=TEXTE, fontsize=11)
    _style(ax)
    _enregistrer(fig, "fig6_chocs.png")
    return fig