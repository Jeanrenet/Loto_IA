# Analyseur Statistique de Loterie & Générateur de Grilles

Projet d'analyse statistique avancée d'historiques de tirages (Loto, EuroMillions ou jeux personnalisés) et de génération de combinaisons selon plusieurs stratégies mathématiques et probabilistes en Python (POO).

---

## Fonctionnalités

1. **Importation, Parsing & Validation d'Intégrité :**
   - Détection automatique du séparateur (`;`, `,`, `\t`, `|`) et de l'encodage (`utf-8-sig`, `latin-1`).
   - Reconnaissance automatique des colonnes officielles de la FDJ (avec ou sans accents : `boule_1` à `boule_5`, `numero_chance`, `etoile_1`/`etoile_2`, etc.) ou mappage manuel via `--main-cols` / `--bonus-cols` / `--date-col`.
   - Support des formats de date `DD/MM/YYYY`, ISO `YYYY-MM-DD` et entier compact FDJ `YYYYMMDD` avec tri chronologique stable.
   - Validation stricte de chaque tirage : entiers sans troncature, respect des bornes, absence de doublons sur un même tirage, et rapport d'intégrité (`LoadReport`).

2. **Analyse Statistique Vectorisée (NumPy / Pandas) :**
   - **Test d'uniformité du $\chi^2$ (corrigé)** : test d'adéquation intégrant la correction exacte de population finie $\frac{N-1}{N-k}$ pour tirage sans remise et calcul exact de la p-value.
   - **Synthèse de distribution :** somme moyenne/écart-type observés vs théoriques, profils dominants pairs/impairs et bas/hauts.
   - **Numéros chauds / froids :** fréquences absolues, taux de sortie, fréquence attendue et écart relatif.
   - **Écart / Retard actuel :** nombre exact de tirages écoulés depuis la dernière sortie et record historique d'absence.
   - **Paires, Triplets & Affinité PMI :** détection combinatoire des associations fréquentes et matrice vectorisée d'Information Mutuelle Ponctuelle (PMI).
   - **Lissage Bayésien (Dirichlet), Momentum EWMA & Markov d'ordre 1 :** probabilités postérieures lissées, fréquence pondérée exponentiellement récente, survie géométrique du retard et transitions de Markov conditionnées sur le dernier tirage réel.
   - **Historique Loto réel en direct (`--akroweb`) :** récupération automatique des tirages officiels FDJ depuis `http://loto.akroweb.fr/loto-historique-tirages/` (avec sauvegarde CSV optionnelle via `--save-history`).
   - **Statistiques dédiées aux numéros bonus / étoiles** (avec gestion gracieuse si absents du CSV).
   - **Backtesting Walk-Forward (`--backtest N`) :** évaluation historique stricte sans fuite de données comparée à la référence théorique aléatoire.

3. **6 Stratégies de Génération de Grilles (avec déduplication, couverture MMR et graine reproductible) :**
   - **Stratégie 1 — Fréquentielle :** tirage pondéré sans remise proportionnel à la fréquence historique ($p_i \propto \text{freq}_i^{1.5}$).
   - **Stratégie 2 — Retard / Écart :** tirage pondéré favorisant les numéros en plus longue absence ($p_i \propto (\text{retard}_i + 1)^{1.5}$).
   - **Stratégie 3 — Équilibrée (Monte-Carlo par rejet) :** score hybride (fréquence normalisée + retard normalisé) filtré sur la bande de somme centrale $\mu \pm 1.5\sigma$, la parité, bas/hauts et l'absence de triplets consécutifs.
   - **Stratégie 4 — Aléatoire Cryptographique (CSPRNG) :** tirage équiprobable non biaisé via `secrets.SystemRandom()`.
   - **Stratégie 5 — Élite Ensemble (`smart`) :** combine 5 signaux (Bayésien + EWMA + Survie Retard + Centralité PMI + Transitions de Markov), filtres structurels avancés (dizaines, terminaisons, span, complexité arithmétique `AC >= 4`, exclusion des tirages historiques), cohésion PMI interne, score Anti-Partage, sélection diversifiée **MMR (Max-Min Hamming)**, raffinage par recherche locale **1-opt** et numéros Chance distincts entre grilles.
   - **Stratégie 6 — Anti-Partage EV (`anti_pop`) :** tirage équiprobable CSPRNG filtré par score **Anti-Popularité** (évite dates 1–31, suites arithmétiques, faible AC, motifs humains, tirages déjà sortis) + couverture MMR et bonus distincts, maximisant l'espérance de gain net en réduisant le partage du jackpot.

4. **Avertissement Scientifique & Jeu Responsable :**
   - Rappel explicite de l'indépendance stochastique des tirages et du **Sophisme du Joueur** (*Gambler's Fallacy*).

---

## Utilisation en Ligne de Commande (CLI)

### 1. Démarrage rapide (données de démonstration ou tirages réels Akroweb)
```bash
# Données de démonstration locales
python lottery_analyzer.py

# Tirages réels FDJ en direct depuis Akroweb + stratégie Élite Ensemble
python lottery_analyzer.py --akroweb --save-history loto_akroweb_history.csv -s smart -n 3
```

### 2. Analyser un fichier réel FDJ (Loto ou EuroMillions)
```bash
# Loto Français avec backtesting sur les 40 derniers tirages
python lottery_analyzer.py -f mon_historique_loto.csv -g loto -s smart --backtest 40 --seed 42

# EuroMillions avec export des grilles et des statistiques
python lottery_analyzer.py -f mon_historique_euromillions.csv -g euromillions -n 5 \
    --export-csv mes_grilles.csv --export-stats stats_euromillions.csv
```

### 3. Jeu personnalisé et colonnes manuelles
```bash
python lottery_analyzer.py -f mon_jeu.csv -g custom \
    --main-count 6 --main-min 1 --main-max 45 --bonus-count 0 \
    --main-cols "B1,B2,B3,B4,B5,B6" --date-col "DateTirage"
```

### 4. Principales options CLI
| Option | Description |
| --- | --- |
| `-f, --file` | Chemin vers le fichier CSV d'historique (défaut : `sample_<game>_history.csv`). |
| `--akroweb` | Télécharge automatiquement l'historique réel Loto depuis `loto.akroweb.fr`. |
| `--save-history` | Sauvegarde l'historique téléchargé via `--akroweb` dans un fichier CSV. |
| `-g, --game` | `loto` (défaut), `euromillions`, `mini_loto` ou `custom`. |
| `-s, --strategy` | `frequent`, `delay`, `balanced`, `crypto`, `smart`, `anti_pop` ou `all` (défaut). |
| `-n, --grids` | Nombre de grilles par stratégie (entier $\ge 1$, défaut : `3`). |
| `--top` | Taille des classements statistiques affichés (défaut : `5`). |
| `--seed` | Graine de reproductibilité pour les stratégies pondérées. |
| `--backtest N` | Lance un backtesting walk-forward sans fuite sur les `N` derniers tirages. |
| `--allow-duplicates` | Autorise les doublons au sein d'un lot de grilles générées. |
| `--generate-sample` | Génère un fichier CSV synthétique réaliste puis quitte (`--sample-draws N`). |
| `--export-csv` | Exporte les grilles générées au format CSV (`;`, UTF-8 BOM). |
| `--export-stats` | Exporte le tableau complet des statistiques par numéro en CSV. |
| `--main-cols` / `--bonus-cols` / `--date-col` | Mappage explicite des noms de colonnes du CSV. |
| `--no-disclaimer` | Masque l'avertissement mathématique en console. |

---

## Utilisation comme Bibliothèque Python (API POO)

```python
from lottery_analyzer import PRESET_GAMES, LotteryDataLoader, LotteryAnalyzer, GridGenerator

# 1. Configuration & chargement validé
config = PRESET_GAMES["loto"]
loader = LotteryDataLoader(config)
df = loader.load_csv("sample_loto_history.csv")

# 2. Analyse statistique & test d'uniformité
analyzer = LotteryAnalyzer(df, config)
chi2 = analyzer.compute_uniformity_test()
dist = analyzer.get_distribution_stats()
hot_numbers = analyzer.get_hot_numbers(top_n=5)
frequent_pairs = analyzer.find_frequent_tuples(tuple_size=2, top_n=5)

# 3. Génération reproductible de grilles uniques
generator = GridGenerator(analyzer, seed=42)
for grid in generator.generate_balanced(count=3):
    print(grid)
```

---

## Lancer les Tests Unitaires

```bash
python -m unittest test_lottery.py -v
```
