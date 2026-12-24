# Comparaison des modèles RoyaleFish 12.67M (24 décembre 2026)

Mesuré avec `research/bench/compare_rf.py` : matchs hors-ligne dans RoyaleSim, **même deck Hog 2.6
des deux côtés** (pas de biais de deck), `COMMAND_DELAY=20` (1 s) appliqué aux deux camps, côtés
alternés à chaque partie. Sanity miroir (B vs B, N=20) = 55 %, dans le bruit de 50 % → harnais sain.

Hors périmètre : FirstLight_CR (moteur dans un APK Nulls Royale absent) et les anciens modèles V4
17M `A-hog26-v995` / `B-general-v275` (chargés par le framework V4 de FirstLight, non intégré).

## Round-robin (N=30 par paire, victoires /90)

| Rang | Modèle | Victoires | Winrate |
|---|---|---|---|
| 1 | **H-minion-giant-28-lightning-v3634** | 72/90 | **80,0 %** |
| 2 | B-general-12m-424k | 44/90 | 48,9 % |
| 3 | H-minion-giant-28-v342 | 42/90 | 46,7 % |
| 4 | C-furnace-graveyard-v862 | 22/90 | 24,4 % |

### Détail des paires (winrate du modèle A)

| A | B | A_wins | B_wins | A_winrate |
|---|---|---|---|---|
| B-general-12m-424k | C-furnace-graveyard-v862 | 22 | 8 | 0,733 |
| B-general-12m-424k | H-minion-giant-28-v342 | 14 | 16 | 0,467 |
| B-general-12m-424k | H-minion-giant-28-lightning-v3634 | 8 | 22 | 0,267 |
| C-furnace-graveyard-v862 | H-minion-giant-28-v342 | 11 | 19 | 0,367 |
| C-furnace-graveyard-v862 | H-minion-giant-28-lightning-v3634 | 3 | 27 | 0,100 |
| H-minion-giant-28-v342 | H-minion-giant-28-lightning-v3634 | 7 | 23 | 0,233 |

## Meilleur modèle

**`H-minion-giant-28-lightning-v3634`** — domine les trois autres (22-8, 27-3, 23-7).

Confirmation tête-à-tête vs le generalist B (N=60) : **44-15 (1 nul) = 74,6 %** pour v3634, cohérent
avec le round-robin (73,3 %).

## Caveats

- v3634 porte le **bug de délai** documenté (`vendor/RoyaleFish/README.md:37`) : entraîné sans
  délai de commande, donc plus agressif. Notre test applique le délai aux deux côtés (équitable),
  mais en jeu réel le mismatch réduirait son avantage (README auteur : 36,2 % vs B avec délai réel
  d'un seul côté).
- Deck Hog imposé aux deux : les spécialistes (Furnace, Minion Giant) jouent **hors de leur deck**,
  ce qui mesure leur force générale, pas leur pic de spécialité.
- Scores non comparables à ceux publiés par l'auteur (deck, adversaires et conditions différents).

## Reproduire

```bash
RF_TABLE=client160635007_20261103 PYTHONPATH=vendor/RoyaleFish \
  .venvs/bench/Scripts/python.exe research/bench/compare_rf.py \
  H-minion-giant-28-lightning-v3634 B-general-12m-424k --games 30 --deck hog
```
