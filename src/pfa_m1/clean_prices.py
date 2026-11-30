from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as plt

# --- Constantes -------------------------------------------------------------

RACINE = Path(__file__).resolve().parents[2]
FICHIER_BRUT = RACINE / "data" / "raw" / "wfp_food_prices_gin_2026-11-27.csv"
DOSSIER_PROPRE = RACINE / "data" / "clean"

COLONNES = ["date", "admin1", "admin2", "market", "commodity", "unit", "price"]
CLE_SERIE = ["market", "commodity", "unit"]

SEUIL_PIC = 3.0 # un point aberrant vaut au moins 3 fois ses voisins (ou 3 fois moins)
SEUIL_VOISINS = 1.5 # les deux voisins doivent être proches entre eux
MAX_TROU = 2 # on n'interpole que les trous de 2 mois au plus
MAX_RETARD = 3 # dernier relevé au plus 3 mois avant la fin des données
MIN_MOIS = 60 # au moins 60 mois continus à la fin de la série

# --- Étapes du nettoyage ----------------------------------------------------

def charger_brut(chemin=FICHIER_BRUT):
    return pd.read_csv(chemin, usecols=COLONNES, parse_dates=["date"])


def corriger_admin1(df):
    df = df.copy()
    df.loc[df["admin2"] == "Conakry", "admin1"] = "Conakry"
    return df


def reperer_pics(df):
    df = df.sort_values(CLE_SERIE + ["date"]).reset_index(drop=True)

    prix_series = df.groupby(CLE_SERIE)["price"]
    avant = prix_series.shift(1)
    apres = prix_series.shift(-1)

    voisins_proches = np.maximum(avant, apres) / np.minimum(avant, apres) < SEUIL_VOISINS
    pic = (df["price"] >= SEUIL_PIC * avant) & (df["price"] >= SEUIL_PIC * apres)
    creux = (df["price"] * SEUIL_PIC <= avant) & (df["price"] * SEUIL_PIC <= apres)
    df["aberrant"] = (pic | creux) & voisins_proches

    est_dernier = apres.isna()
    ecart = df["price"] / avant
    df["a_surveiller"] = est_dernier & ((ecart >= SEUIL_PIC) | (ecart <= 1 / SEUIL_PIC))
    df["prix_precedent"] = avant
    df["prix_suivant"] = apres
    return df


def ajouter_id_serie(df):
    df = df.copy()
    df["serie"] = df["market"] + " | " + df["commodity"] + " | " + df["unit"]
    return df


def passer_en_grille(df):
    df = df.copy()
    df["mois"] = df["date"].dt.to_period("M").dt.to_timestamp()
    grille = df.pivot(index="mois", columns="serie", values="price")
    return grille.asfreq("MS")


def longueur_des_trous(manquant):
    bloc = (~manquant).cumsum()
    return manquant.groupby(bloc).transform("sum")


def interpoler(grille):
    log_rempli = np.log(grille).interpolate(limit_area="inside")
    taille_trou = grille.isna().apply(longueur_des_trous)
    valeurs_ajoutees = np.exp(log_rempli).where(taille_trou <= MAX_TROU)
    return grille.fillna(valeurs_ajoutees)


def selectionner(grille_remplie, grille_brute):
    fin_donnees = grille_remplie.index.max()
    limite_activite = fin_donnees - pd.DateOffset(months=MAX_RETARD)

    morceaux = []
    for serie in grille_remplie.columns:
        prix = grille_remplie[serie]
        dernier = prix.last_valid_index()
        if dernier < limite_activite:
            continue

        prix = prix.loc[:dernier]
        mois_vides = prix.index[prix.isna()]
        if len(mois_vides) == 0:
            debut = prix.index[0]
        else:
            debut = mois_vides[-1] + pd.DateOffset(months=1)

        segment = prix.loc[debut:]
        if len(segment) < MIN_MOIS:
            continue

        morceaux.append(pd.DataFrame({
            "serie": serie,
            "date": segment.index,
            "price": segment.values,
            "interpole": grille_brute[serie].loc[debut:dernier].isna().values,
        }))

    return pd.concat(morceaux, ignore_index=True)


def faire_catalogue(prix_propres, df):
    infos = df[["serie", "market", "commodity", "unit", "admin1", "admin2"]].drop_duplicates("serie")
    fenetres = prix_propres.groupby("serie").agg(
        debut=("date", "min"),
        fin=("date", "max"),
        nb_mois=("date", "size"),
        nb_interpoles=("interpole", "sum"),
    ).reset_index()
    return fenetres.merge(infos, on="serie")


def main():
    df = charger_brut()
    df = corriger_admin1(df)
    df = reperer_pics(df)
    df = ajouter_id_serie(df)

    journal = df[df["aberrant"]]
    surveillance = df[df["a_surveiller"]]
    df = df[~df["aberrant"]]

    grille_brute = passer_en_grille(df)
    grille_remplie = interpoler(grille_brute)
    prix_propres = selectionner(grille_remplie, grille_brute)
    catalogue = faire_catalogue(prix_propres, df)
    prix_propres = prix_propres.merge(catalogue[["serie", "market", "commodity", "unit", "admin1", "admin2",]], on="serie")

    DOSSIER_PROPRE.mkdir(parents=True, exist_ok=True)
    prix_propres.to_csv(DOSSIER_PROPRE / "prix_propres.csv", index=False)
    catalogue.to_csv(DOSSIER_PROPRE / "catalogue_series.csv", index=False)
    journal.to_csv(DOSSIER_PROPRE / "journal_suppressions.csv", index=False)
    surveillance.to_csv(DOSSIER_PROPRE / "surveillance_derniers.csv", index=False)

    print(f"{len(journal)} point aberrant supprimés")
    print(f"{len(surveillance)} derniers relevés à surveiller")
    print(f"{catalogue['serie'].nunique()} série retenues sur {grille_brute.shape[1]}")
    print(f"{catalogue['market'].nunique()} marchés, {catalogue['commodity'].nunique()} produits")
    print(f"fenêtres de {catalogue['nb_mois'].min()} à {catalogue['nb_mois'].max()} mois")
    print(f"{prix_propres['interpole'].mean():.1%} de point interpolés")


if __name__ == "__main__":
    main()

     

