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
| **Se spécialiser** | Une copie d'Everlight pour le Hog 2.6 apprend de parties humaines, puis en jouant contre elle-même | `arena/everlight26/` |
| **Comparer** | De fortes IA entre elles, ou contre toi, sans émulateur | `arena/` |

## Mesures

| | |
|---|---|
| Boucle de vision en direct | 46 ms par image, 22 images par seconde, un cœur de processeur (RTX 4070 SUPER ; sans la capture ni les touches) |
| Unités trouvées et bien nommées sur nos images vérifiées | 80 à 92 % selon l'arène |
| Unités bien nommées sous leur horloge de déploiement | 89 % sur les images de validation, 20 des 53 cas réels les plus durs |
| Combats d'entraînement | 18 300 décisions au hasard par seconde sur 8 fils, contre 565 pour un processus du premier simulateur, en Python |
| Bilan réel avec Everlight et le deck Hog 2.6 | 4 victoires, 2 défaites en classé, et une nette défaite contre un bon humain à niveaux égaux : bien trop peu pour juger sa force |
| Notre copie Hog 2.6 contre Everlight, en simulation | 55 % ± 3 avec le même deck (300 parties) ; 35 % contre 28 % pour Everlight face aux decks les plus joués (320 parties chacune) |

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

Faire une copie d'Everlight pour le Hog 2.6 (il faut son modèle dans `vendor/`) :

```powershell
python tools\il_replay_download.py                             # 252 000 parties enregistrées, 825 Mo
python -m arena.everlight26.find_games                         # les 14 305 qui jouent ce deck
python -m arena.everlight26.imitate --name ev26                # apprendre leurs coups, environ 2 h
python -m arena.everlight26.blend tmp\rl\ev26\best.pt         # en prendre 15 %, le reste demeure Everlight
python -m arena.everlight26.selfplay --name sp26 --hours 9     # puis jouer contre elle-même ; s'arrête et reprend
python -m arena.everlight26.duel everlight tmp\rl\ev26\blend_15.pt --decks top --games 320
```

Toujours juger avec la dernière ligne : l'imitation seule devinait mieux les humains (65 % de leurs
cartes, contre 59 %) et ne gagnait que 6,5 % de ses duels.

Filmer un modèle dans le simulateur, ou la vision sur une partie enregistrée avec `climb.ps1 -Record` :

```powershell
python -m sim.watch --checkpoint tmp\rl\hog_1_best.pt --out tmp\film\battle
python scripts\film_vision.py tmp\dataset\live\<partie> --out tmp\film\vision
```

Les tests se lancent avec `python -m pytest`.

## Limites

- Une unité peut être mal nommée jusqu'à une seconde après sa pose, tant que l'horloge la cache.
- Une apparence que le détecteur n'a jamais vue (un héros, un skin) est mal nommée tant qu'on ne la
  lui montre pas : `scripts/build_friendly_dataset.py` le fait à partir d'une partie enregistrée.
- L'élixir adverse n'est qu'une estimation grossière.
- Les capacités des champions et des héros ne sont utilisées ni en jeu ni à l'entraînement.
- La copie Hog 2.6 bat Everlight de peu, et seulement en simulation : c'est encore Everlight qui joue
  en vrai. L'étape où elle joue contre elle-même n'est pas encore allée au bout.

## Crédits et licence

Ce projet est parti de **[Hasty-CR](https://github.com/hastylmao/Hasty-CR)** (MIT). Les autres
projets utilisés sont cités dans le [README anglais](README.md#credits).

[Licence Apache 2.0](LICENSE). Les parties venues de Hasty-CR gardent leur
[licence MIT](LICENSES/Hasty-CR-MIT.txt). Voir [NOTICE](NOTICE).

Clash Royale est une marque de Supercell, qui n'a aucun lien avec ce projet.
