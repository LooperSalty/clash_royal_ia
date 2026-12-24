# Plan : adaptateur modèle externe en jeu + port Rust du cœur sim

Deux chantiers décidés le 24/12/2026. Ce document fige le plan technique avant de coder.

---

## A. Adaptateur « modèle RoyaleFish joue dans notre harnais »

But : faire jouer le meilleur modèle externe (`H-minion-giant-28-lightning-v3634`, NetB 12.67M, voir
`research/bench/RESULTS.md`) dans notre bot live (`scripts/mumu_buildabot_native.py`), via une nouvelle
`Strategy` qui traduit notre état live → observation V4 RoyaleFish → `RLB(NetB)` → action → tap.

### Interface à implémenter (blueprint)

- `decide(self, state, now: float) -> Plan` (voir `scripts/beatdown_strategy.py:74`, `scripts/native_rl.py:273`).
- Sortie modèle → `(slot, cell)` → `tile` BuildABot → tap (`scripts/mumu_buildabot_native.py:687,243,157`).
- Mapping grille : `row = 31 - tile_y`, `col = x` (`brain/rl_policy.py:146`), cellule royalesim `cell = y*18 + x`.

### Observation V4 requise vs ce que notre vision fournit

| Champ modèle (encode) | Source live dispo | État |
|---|---|---|
| nom unité → vocab | `state.allies/enemies[].unit.name` | ✅ (besoin table de correspondance noms BuildABot ↔ vocab royalesim) |
| position x,y (millitiles) | `position.tile_x/tile_y` × échelle | ✅ (conversion tuile→millitile) |
| côté (mine) | liste allies vs enemies | ✅ |
| PV fraction unité | ally=1.0 ; enemy=`hp_left` estimé (`native_perception.py:255`) | ⚠️ dégradé (pas de PV brut) |
| PV max unité | table de cartes | ✅ (dérivé) |
| vol / bâtiment | `unit.category` | ✅ |
| élixir nous | `state.numbers.elixir.number` | ✅ |
| élixir ennemi | `EnemyElixir` existe mais **non passé à la strategy** (`native_perception.py:103`) | ⚠️ à câbler, sinon absent |
| PV tours princesses | `state.numbers.*_princess_hp` | ✅ |
| PV tour du roi | **absent de Numbers** | ❌ à fabriquer (plein) |
| buffs / evo / abilities | aucun | ❌ à mettre à zéro |
| main / next card | `state.cards[1..4]` / `[0]` | ✅ |
| ready / affordable | `state.ready`, élixir vs coût | ✅ |

Conclusion fidélité : **obs partiellement fabriquée** (PV, élixir ennemi, buffs, evo, tour roi). Le modèle
jouera sur une vue appauvrie → performances non garanties. À annoncer avant tout match réel.

### Étapes

1. Table de correspondance noms de cartes BuildABot ↔ vocab royalesim, pour le deck équipé. **Bloquant** si une carte ne mappe pas. (Validable hors-ligne.)
2. Installer `royalesim` + `torch` dans `.venvs/buildabot` (le live tourne dans ce venv).
3. `RoyaleFishLiveStrategy.decide` : état live → E/G/H/M/R/A/S (réutiliser la logique de `vendor/RoyaleFish/training/league.py:encode`), champs manquants = valeurs neutres documentées.
4. Validation **hors-ligne** : partir d'un état royalesim connu, le dégrader au format live, reconstruire l'obs via l'adaptateur, comparer la distribution d'actions au chemin natif (`research/bench/compare_rf.py`). Écart faible = obs fidèle sur les champs présents.
5. Essai live **supervisé**, 1 match, deck du modèle équipé. Risque ban (compte réel) — accepté.

---

## B. Port Rust du cœur simulateur (ML/vision/ADB restent Python)

But : vitesse. Référence : RoyaleSim (Rust) fait 23–30k parties/h. Notre sim Python est le goulot
d'entraînement.

### Ce qui passe en Rust
- `sim/` : moteur de combat déterministe (ticks, unités, tours, élixir, collisions), la boucle chaude.
- Utilitaires perf de perception si profilage le justifie.

### Ce qui RESTE Python (non remplaçable)
- PyTorch : entraînement PPO + inférence des `.pt` (pas d'équivalent Rust chargeant nos poids).
- YOLO/ultralytics (vision).
- ADB / bot live / glue émulateur.

### Approche
- Crate Rust `rust/sim/` avec binding pyo3 (comme RoyaleSim : `maturin develop --release`), exposant une API `Battle` équivalente à `sim/env.py` (reset/step/obs) pour que `sim/train_ppo.py` l'appelle sans changer la politique.
- Option à trancher : **réécrire** notre sim en Rust, ou **adopter RoyaleSim** (MIT) et aligner notre espace obs/action dessus (moins de code, mais aligne sur leur modèle de jeu).
- Ordre : (1) figer l'API Python attendue par l'entraînement, (2) porter la boucle de combat, (3) tests de parité sim Python ↔ Rust sur mêmes graines, (4) bascule derrière un flag, (5) retrait du sim Python une fois la parité prouvée.
- Garde-fou : test de parité déterministe (même graine → même issue) avant de supprimer quoi que ce soit en Python.

### Effort
Multi-jours. À faire par étapes derrière des tests de parité, jamais un `rm` massif du Python d'un coup.
