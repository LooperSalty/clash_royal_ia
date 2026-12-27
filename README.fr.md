# clash_royal_ia

[English](README.md) · **Français**

Une IA pour Clash Royale : elle lit l'écran, décide avec un réseau de neurones et joue dans un
émulateur Android. Elle entraîne aussi ses propres modèles dans des combats simulés en Rust.

> [!CAUTION]
> Jouer à Clash Royale avec un programme est contraire aux règles de Supercell, et des comptes
> sont bannis pour ça. C'est un projet de recherche personnel. Utilise-le à tes risques, pas pour
> monter en trophées.

## En images

<table>
<tr>
<td width="50%" align="center">

<img src="docs/assets/vision.gif" width="330" alt="La vision nomme les unités pendant une vraie partie">

**Ce que voit le bot.** Une partie gagnée le 27 décembre 2026, avec le nom et la confiance de
chaque unité : bleu pour nous, rouge pour l'adversaire. Ses erreurs sont laissées.

[Vidéo complète](docs/assets/vision.mp4) · [Image](docs/assets/vision.png)

</td>
<td width="50%" align="center">

<img src="docs/assets/simulator.gif" width="330" alt="Un modèle joue dans le simulateur">

**Le simulateur.** Un de nos modèles (en bleu) gagne 1-0 contre un adversaire scripté aux cartes
de niveau 4 à 7, au tout début de son entraînement. Il en gagne environ la moitié.

[Vidéo complète](docs/assets/simulator.mp4) · [Image](docs/assets/simulator.png)

</td>
</tr>
</table>

<sub>Les parties sont enregistrées à une image par seconde, montrées ici quatre fois plus vite ; le simulateur est à deux fois sa vitesse.</sub>

## Ce qu'elle fait

| Partie | Comment | Où |
|---|---|---|
| **Voir** | Un détecteur YOLO nomme chaque unité ; les plaques de niveau rouges disent qui est ennemi ; un suivi garde chaque unité d'une image à l'autre | `scripts/brain/vision.py`, `scripts/unit_tracker.py` |
| **Décider** | Everlight (FirstLight), Apex (CR-Kata), des modèles entraînés ici, ou des règles écrites | `scripts/*_strategy.py` |
| **Jouer** | Des touches envoyées à l'émulateur MuMu, chacune vérifiée avant | `scripts/mumu_buildabot_native.py` |
| **S'entraîner** | Un PPO maison dans des combats du moteur RoyaleSim, beaucoup à la fois | `rust/sim`, `sim/` |
| **Comparer** | De fortes IA entre elles, ou contre toi, sans émulateur | `arena/` |

## Mesures

| | |
|---|---|
| Boucle de vision en direct | 46 ms par image, 22 images par seconde, un cœur de processeur (RTX 4070 SUPER ; sans la capture ni les touches) |
| Unités trouvées et bien nommées sur nos images vérifiées | 81 à 91 % selon l'arène |
| Unités bien nommées sous leur horloge de déploiement | 91 % sur les images de validation, 17 des 53 cas réels les plus durs |
| Combats d'entraînement | 18 300 décisions au hasard par seconde sur 8 fils, contre 565 pour un processus du premier simulateur, en Python |
| Bilan réel avec Everlight et le deck Hog 2.6 | 3 victoires, 2 défaites : bien trop peu pour juger sa force |

## Installation

Windows, Python 3.12, [uv](https://docs.astral.sh/uv/), une carte NVIDIA, [Rust](https://rustup.rs) et MuMu Player.
Les poids du détecteur et des modèles ne sont **pas** dans ce dépôt, ni les données du jeu : c'est
un atelier, pas un installateur.

```powershell
git clone https://github.com/LooperSalty/clash_royal_ia.git
cd clash_royal_ia
.\scripts\bootstrap.ps1                          # clone BuildABot et les autres dans vendor/, crée les environnements
```

Puis compile les deux modules Rust dans l'environnement `buildabot` :
[`rust/vision`](rust/vision/README.md) accélère la vision (sans lui, Python fait le travail),
[`rust/sim`](rust/sim/README.md) est nécessaire pour l'entraînement.

## Utilisation

```powershell
.\panel.cmd                                      # panneau : choisir un bot, le lancer, l'arrêter
.\scripts\climb.ps1 -Strategy everlight -Deck hog26 -Matches 1
.\vision.cmd                                     # ce que voit le bot, dessiné sur le jeu
.\arena.cmd                                      # jouer contre une IA, hors ligne
```

Entraîner un modèle, puis le faire jouer :

```powershell
.\scripts\train_starter_deck.ps1 -Name hog_1 -Deck hog_rider,musketeer,cannon,fireball,barb_log,ice_golem,ice_spirit,skeletons
.\scripts\climb.ps1 -Strategy ia -Deck hog26 -Checkpoint tmp\rl\hog_1_best.pt -Matches 1
```

Filmer un modèle dans le simulateur, ou la vision sur une partie enregistrée avec `climb.ps1 -Record` :

```powershell
python -m sim.watch --checkpoint tmp\rl\hog_1_best.pt --out tmp\film\battle
python scripts\film_vision.py tmp\dataset\live\<partie> --out tmp\film\vision
```

Les tests se lancent avec `python -m pytest`.

## Limites

- Une unité peut être mal nommée jusqu'à une seconde après sa pose, tant que l'horloge la cache.
- L'élixir adverse n'est qu'une estimation grossière.
- Les capacités des champions et des héros ne sont utilisées ni en jeu ni à l'entraînement.
- Aucun modèle entraîné ici n'a encore battu les IA publiées. C'est Everlight qui joue.

## Crédits et licence

Ce projet est parti de **[Hasty-CR](https://github.com/hastylmao/Hasty-CR)** (MIT). Les autres
projets utilisés sont cités dans le [README anglais](README.md#credits).

[Licence Apache 2.0](LICENSE). Les parties venues de Hasty-CR gardent leur
[licence MIT](LICENSES/Hasty-CR-MIT.txt). Voir [NOTICE](NOTICE).

Clash Royale est une marque de Supercell, qui n'a aucun lien avec ce projet.
