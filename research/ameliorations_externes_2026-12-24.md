# Améliorations possibles, tirées des projets externes (24 décembre 2026)

Synthèse des repos clonés dans `vendor/` comparés à notre projet. Dérivé des README et docs
des projets, pas de leur code. Voir `projets_externes_2026-12-24.md` pour la liste des projets
et `docs/BOT_IMPROVEMENT_MASTER_PLAN.md` pour le plan interne existant (ce document ne le remplace pas).

Règle : licences à respecter avant toute réutilisation de code. FirstLight_CR et RoyaleFish sont
Apache-2.0 (attribution + NOTICE). RoyaleSim, RoyaleGym, ClashRoyaleAi sont MIT. **ClashAI
(vegetableleaf) est sans licence (`UNLICENSED`) : ne pas réutiliser.** Licence de KataCR non vérifiée.

## Notre projet, en bref

- Simulateur Python déterministe (millitiles, ticks 50 ms), stats décodées des tables du client.
- Agent PPO, 2321 actions masquées (1 + 4×576), ~20 M paramètres.
- Imitation = clone de notre politique écrite à la main (`sim/clone`), pas de replays humains → plafond = qualité du teacher.
- Vision YOLO (mAP50 0.959), côté live seulement.
- Pipeline : clone → PPO (`--brain-share`, `--value-warmup`, `--target-kl`) → superviseur RL avec rollback.
- Faiblesses déclarées : body-block non calibré (README.md:419), charges qui bloquent (:420), vision sans PV (:421), décision 500 ms vs timing live variable (docs/BOT_IMPROVEMENT_MASTER_PLAN.md:28-30), obs sans identité ni vitesse des troupes (:17-18), **aucune politique n'a battu un humain** (README.md:390).

## Améliorations priorisées

| Prio | Amélioration | Inspirée par | Gain attendu | Effort | Licence |
|---|---|---|---|---|---|
| Haute | Délai de pose/commande réaliste (1–1,5 s, décision 500 ms) dans le sim ET l'entraînement, avec test que le délai est bien appliqué | FirstLight, RoyaleFish | Réduit l'écart sim↔live | M | Apache (attribution) |
| Haute | Test de symétrie : une politique contre sa copie exacte doit donner ~0,50 | ClashRoyaleAi | Détecte des bugs silencieux | S | MIT |
| Haute | Observation enrichie : identité, PV courants, vitesse des troupes | BOT_IMPROVEMENT, FirstLight | PPO lit mieux le plateau | M | — |
| Haute | Ghost review : rejouer nos défaites, garder la meilleure tentative | RoyaleFish | Données ciblées sans replays externes | M | Apache |
| Moyenne | League self-play (anciennes versions + exploiters) au lieu de `--brain-share` seul | RoyaleFish, FirstLight | Évite la sur-spécialisation (16,7 % vs moteur, README.md:194) | M | Apache |
| Moyenne | Revue du reward shaping, comparée à `vendor/RoyaleFish/training/rl_env.py` | RoyaleFish | Récompenses plus propres | M | Apache |
| Moyenne | Calibrer le coût du body-block avec des mesures réelles | README limitations, KataCR | Meilleure défense | M | — |
| Moyenne | Lookahead de décision (+0,319 mesuré dans notre doc) | ClashRoyaleAi | Gain sans réentraîner | M | MIT |
| Basse | IL depuis replays humains (datasets téléchargés : IL_Replay 3,6 Go, cochon-replays) | FirstLight | Dépasse le plafond du teacher | L | ToS + licence données à valider |
| Basse | Remplacer le sim Python par le moteur RoyaleSim (Rust) | RoyaleSim | Vitesse (23–30k parties/h) | L | MIT |
| Basse | Étudier la vision de KataCR | KataCR | Marginal (YOLO déjà à 0,959) | L | à vérifier |

## Quick wins (effort S, gain élevé)

1. **Test de symétrie à ~0,50** (politique vs copie exacte) — inspiré de `vendor/ClashRoyaleAi/.claude/CLAUDE.md`.
2. **Test que le délai de commande est réellement appliqué à l'entraînement** — RoyaleFish a eu ce bug exact (délai posé après reset, donc ignoré : `vendor/RoyaleFish/README.md:37`).
3. **Retirer ou vérifier la mention ClashAI** dans `README.md:431` (projet `UNLICENSED`).

## À vérifier avant d'implémenter

- Architecture réelle du PPO (`sim/train_ppo.py` non lu par l'éclaireur).
- Licence de KataCR.
- Compatibilité : un modèle RoyaleFish (NetB 12M, observation royalesim V4) n'est **pas** branchable tel quel sur notre `sim/env.py` (planes/scalars/actions différents).

## Test « en jeu » : blocage sécurité

Notre harnais in-game vise le **vrai Clash Royale en ligne** (`com.supercell.clashroyale`, compte réel ;
`scripts/emulator.py:32`, `scripts/cr_bot.py:344`), ce qui viole les CGU de Supercell et peut faire
**bannir le compte** (README.md:242-243). Aucun mode hors-ligne/serveur privé n'existe dans le projet.
Les tests de modèles se font donc **en simulateur** (`research/bench/`), jamais dans le jeu en ligne.
