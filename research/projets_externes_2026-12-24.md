# Projets de bots et d'IA Clash Royale

Recherche du 24 décembre 2026 sur GitHub, Hugging Face et le web.

Les informations viennent des README, des API publiques et des résultats de recherche. Aucun projet n'a été installé ni testé pour cette recherche, et les performances citées sont celles annoncées par les auteurs. Les étoiles et les dates sont celles du jour de la recherche.

## IA et simulateurs hors ligne

| Projet | Étoiles | Dernier push | Langage | Licence | Contenu |
|---|---|---|---|---|---|
| [FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) | 500 | 2026-12-02 | Python | Apache-2.0 | Simulation native, imitation learning, PPO, 122 cartes, 5 checkpoints inclus, 252 238 replays |
| [ClashAI](https://github.com/vegetableleaf/ClashAI) | 322 | 2026-12-14 | Python | Aucune indiquée | Modèle de deep learning qui apprend à jouer |
| [Hasty-CR](https://github.com/hastylmao/Hasty-CR) | 174 | 2026-12-07 | Python | MIT | Dépôt d'origine de notre fork : simulateur déterministe et agent RL pour Hog 2.6 ; poids non fournis |
| [RoyaleFish](https://github.com/fabiospalla9-tech/RoyaleFish) | 96 | 2026-11-26 | Python | Apache-2.0 | Moteur hors ligne de type « Stockfish », modèles fournis |
| [CRForge](https://github.com/voonhous/crforge) | 82 | 2026-12-24 | Java | Apache-2.0 | Simulateur headless pour l'entraînement RL ; déjà étudié dans [crforge_analysis.md](crforge_analysis.md) |
| [ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi) | 47 | 2026-11-19 | Python | MIT | Simulateur C++ avec bindings Python, PPO récurrent, recherche anticipée |
| [RoyaleGym](https://github.com/RoyaleGym/RoyaleGym) | 42 | 2026-12-18 | Python | MIT | Environnement d'entraînement, installation par `pip install "royalegym[all]"` |
| [RoyaleSim](https://github.com/RoyaleGym/RoyaleSim) | 14 | 2026-12-24 | Rust | À vérifier | Moteur de combat de RoyaleGym, utilisable depuis Python |

### À retenir

- **FirstLight_CR** : le plus complet de la liste. L'auteur dit avoir atteint le Hall of Fame avec le spécialiste Hog 2.6. La branche [`yes-delay`](https://github.com/Jaasssoooonnnnn/FirstLight_CR/tree/yes-delay) contient un modèle plus récent, Everlight, avec un délai de pose de 20 ticks (1 seconde). [Démo vidéo](https://www.youtube.com/watch?v=TpfhzVlXWqw).
- **Hasty-CR** : notre remote `upstream`. Son README constate que l'imitation seule plafonne, et que la fidélité de la relecture des replays limite la qualité.
- **RoyaleFish** : la version v3634 joue avec un délai de commande de 1,5 s. Elle a été entraînée en rejouant des parties humaines perdues (« ghost review »).
- **RoyaleGym** : recommande de commencer par cloner des joueurs humains, car un bot qui part de zéro par essais et erreurs progresse peu.

## Bots qui jouent dans le vrai jeu

Risque de bannissement : ces bots peuvent enfreindre les conditions d'utilisation de Supercell.

| Projet | Étoiles | Dernier push | Licence | Contenu |
|---|---|---|---|---|
| [KataCR](https://github.com/wty-yy/KataCR) | 511 | 2024-06-06 | MIT | Vision et RL hors ligne, [article arXiv 2504.04783](https://arxiv.org/abs/2504.04783) |
| [ClashRoyaleBuildABot](https://github.com/Pbatch/ClashRoyaleBuildABot) | 432 | 2026-12-09 | MIT | Lit l'état du jeu à l'écran, actions en Python, interface web, HTTP et MCP |
| [py-clash-bot](https://github.com/pyclashbot/py-clash-bot) | 367 | 2026-12-18 | À vérifier | Automatise combats, améliorations et clan sur émulateur ; « indétectable » selon l'auteur, non vérifié |
| [Real-Time-Strategy-RL-Clash-Royale](https://github.com/Jaso1024/Real-Time-Strategy-RL-Clash-Royale) | 51 | 2023-06-20 | Aucune indiquée | Agent PPO sur BlueStacks |
| [clash-jev](https://github.com/bytelabs-oss/clash-jev) | 42 | 2026-10-14 | MIT | Décisions prises par le modèle Jev, sans politique entraînée |
| [claude-royale](https://github.com/houseworthe/claude-royale) | 29 | 2026-01-25 | MIT | Agents Claude Code ; plus de 1 000 trophées annoncés |

## Hugging Face

### Jeux de données

| Dataset | Contenu |
|---|---|
| [VanguardX101/IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay) | Dataset de replays indiqué par le README de FirstLight_CR |
| [chrisrca/clash-royale-tv-replays](https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays) | Images de TV Royale à environ 10 fps, 540x960, 31 arènes, licence MIT |
| [azygod/clash-royale-aligned-replays](https://huggingface.co/datasets/azygod/clash-royale-aligned-replays) | Contenu non examiné |
| [SudhishNeel/clash-royale-detection](https://huggingface.co/datasets/SudhishNeel/clash-royale-detection) | Contenu non examiné |
| [Cochon123/clash-royale-replays](https://huggingface.co/datasets/Cochon123/clash-royale-replays) | Contenu non examiné |

### Modèles

| Modèle | Contenu |
|---|---|
| [azygod/clashformer-v2](https://huggingface.co/azygod/clashformer-v2) | 9,28 M de paramètres ; 85 % de victoires annoncées contre RandomBot sur 60 parties |
| [SudhishNeel/clash-royale-detector](https://huggingface.co/SudhishNeel/clash-royale-detector) | Fiche non examinée |
| [Cochon123/clash-royale-policy-bc-v4-3](https://huggingface.co/Cochon123/clash-royale-policy-bc-v4-3) | Fiche non examinée |

## RoyaleMind

Bot commercial avec clé d'accès, distribué sur `royalemind.com`. La recherche web n'a trouvé aucun avis ni aucune mention.

Analyse statique de `RoyaleMind-Setup.exe` version 0.5.569, sans exécution :

- Defender : aucune menace détectée.
- Signature numérique : aucune.
- Une partie du code est compilée ou compressée et n'a pas pu être lue. Le fichier n'est donc pas garanti sain.
- SHA256 : `ADB59E4B3F57CBCA5DEB6ED580D23806198C624087304D81283C1CDB2F57D788`

## Pistes pour notre projet

1. Comparer notre simulateur avec FirstLight_CR et RoyaleSim.
2. Évaluer notre agent contre les checkpoints de FirstLight_CR et de RoyaleFish.
3. Examiner IL_Replay pour l'imitation learning.
4. Vérifier la licence avant toute réutilisation de code, et respecter la règle « clean-room » décrite dans [README.md](README.md).
