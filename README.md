# Prévision des prix alimentaires sur les marchés guinéens

Projet de fin d'année du Master 1 Intelligence artificielle, Dakar Institute of Technology (2026). Auteur : Fodé Mamoudou Camara.

Question de travail : sur les séries mensuelles de prix alimentaires en Guinée, une forêt aléatoire apprise sur toutes les séries à la fois prévoit-elle mieux qu'un lissage exponentiel (ETS) ajusté série par série, et mieux que la prévision naïve, qui reprend le prix du mois précédent ?

## Données

Prix de détail relevés par le Programme alimentaire mondial, jeu « Guinea - Food Prices » publié sur HDX : https://data.humdata.org/dataset/wfp-food-prices-for-guinea

HDX remplace ce fichier tous les mois. La version utilisée, téléchargée le 27/11/2026, est gardée dans `data/raw/` : 26 430 relevés, de janvier 2008 à août 2026, en francs guinéens. Après nettoyage, il reste 240 séries (12 marchés, 20 produits).

## Résultats

Chaque modèle prévoit le prix du mois suivant, puis il est réentraîné un mois plus loin. Test : 23 mois, de septembre 2024 à juillet 2026. Moyenne sur les 240 séries :

| Modèle | MAPE (%) | MASE |
|---|---|---|
| Naïf | 4,31 | 0,93 |
| Forêt aléatoire | 5,34 | 1,15 |
| ETS | 5,50 | 1,12 |
| Naïf saisonnier | 17,01 | 3,66 |

Le naïf est le meilleur des trois sur les 20 produits et sur les 12 marchés. Entre les deux autres, ETS fait un peu mieux que la forêt sur la série typique (test de Wilcoxon apparié sur le MASE, p = 0,012). La forêt passe devant ETS sur 7 produits dont le prix saute souvent, comme les tomates, les pommes de terre ou les arachides.

## Refaire les calculs

Le projet utilise [uv](https://docs.astral.sh/uv/). Depuis le dossier du projet :

```
uv sync
```

Puis exécuter les notebooks de `notebooks/` dans l'ordre, avec le noyau `.venv`. `03`, `04` et `05` enregistrent leurs prévisions dans `data/previsions/`, que `05` et `06` relisent. Le notebook `05` demande environ 25 minutes sur un portable (réglage de la forêt).

| Notebook | Script dans `src/pfa_m1/` | Contenu |
|---|---|---|
| `01_decouverte.ipynb` | `clean_prices.py` | découverte du fichier brut et nettoyage |
| `02_exploration.ipynb` | `explore.py` | tendance, saisonnalité, marchés, volatilité |
| `03_validation.ipynb` | `validation.py` | validation glissante, prévisions naïves |
| `04_ets.ipynb` | `ets.py` | lissage exponentiel |
| `05_foret.ipynb` | `foret.py` | forêt aléatoire, réglage, importance des variables |
| `06_comparaison.ipynb` | `comparaison.py` | test de Wilcoxon, résultats par produit et par marché |

Les figures du mémoire sont dans `reports/figures/`, les tableaux dans `reports/tables/`.