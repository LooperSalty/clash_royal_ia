# clash_royal_ia

**English** · [Français](README.fr.md)

A Clash Royale AI: it reads the screen, decides with a neural network and plays in an Android
emulator. It also trains its own policies in battles simulated in Rust.

> [!CAUTION]
> Playing Clash Royale with a program is against Supercell's rules, and accounts get banned for
> it. This is a personal research project. Use it at your own risk, not to climb the ladder.

## See it

<table>
<tr>
<td width="50%" align="center">

<img src="docs/assets/vision.gif" width="330" alt="The vision naming units during a real match">

**What the bot sees.** A match it won on 27 December 2026, with the name and confidence of each
unit: blue is ours, red is theirs. Its mistakes are left in.

[Full video](docs/assets/vision.mp4) · [Picture](docs/assets/vision.png)

</td>
<td width="50%" align="center">

<img src="docs/assets/simulator.gif" width="330" alt="A policy playing in the simulator">

**The simulator.** One of our policies (blue) wins 1-0 against a scripted opponent with cards of
level 4 to 7, in a training it had only started. It wins about half of these.

[Full video](docs/assets/simulator.mp4) · [Picture](docs/assets/simulator.png)

</td>
</tr>
</table>

<sub>Matches are recorded at one frame a second, played here four times faster; the simulator is shown at twice its speed.</sub>

## What it does

| Part | How | Where |
|---|---|---|
| **Sees** | A YOLO detector names every unit; the red level plates say who is an enemy; a tracker follows each unit | `scripts/brain/vision.py`, `scripts/unit_tracker.py` |
| **Decides** | Everlight (FirstLight), Apex (CR-Kata), policies trained here, or written rules | `scripts/*_strategy.py` |
| **Plays** | Taps sent to the MuMu emulator, each checked first | `scripts/mumu_buildabot_native.py` |
| **Trains** | Self-made PPO in battles run by the RoyaleSim engine, many at once | `rust/sim`, `sim/` |
| **Specialises** | A Hog 2.6 copy of Everlight learns from human games, then by playing itself | `arena/everlight26/` |
| **Compares** | Strong AIs against each other, or against you, with no emulator | `arena/` |

## Measured

| | |
|---|---|
| Live vision loop | 46 ms a frame, 22 frames a second, one CPU core (RTX 4070 SUPER; capture and taps not included) |
| Units found and named right on our checked frames | 80 to 92% depending on the arena |
| Units named right under their deploy clock | 89% on validation images, 20 of the 53 hardest real cases |
| Training battles | 18,300 random decisions a second on 8 threads, against 565 for one process of the first, Python simulator |
| Live record with Everlight and Hog 2.6 | 4 wins, 2 losses on the ladder, and a clear loss to a good human at equal levels: far too few to say how strong it is |
| Our Hog 2.6 copy against Everlight, simulated | 55% +/- 3 with the same deck (300 games); 35% against 28% for Everlight on the most played decks (320 games each) |

## Set up

Windows, Python 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU, [Rust](https://rustup.rs) and MuMu Player.
Detector and policy weights are **not** in this repository, and neither is the game's data: this
is a workshop, not an installer.

```powershell
git clone https://github.com/LooperSalty/clash_royal_ia.git
cd clash_royal_ia
.\scripts\bootstrap.ps1                          # clones BuildABot and friends in vendor/, makes the virtualenvs
```

Then build the two Rust modules in the `buildabot` virtualenv:
[`rust/vision`](rust/vision/README.md) makes the vision faster (Python does the work without it),
[`rust/sim`](rust/sim/README.md) is needed to train.

## Use

```powershell
.\panel.cmd                                      # control panel: pick a bot, start it, stop it
.\scripts\climb.ps1 -Strategy everlight -Deck hog26 -Matches 1
.\vision.cmd                                     # what the bot sees, drawn over the game
.\arena.cmd                                      # play against an AI, offline
```

Train a policy, then play it:

```powershell
.\scripts\train_starter_deck.ps1 -Name hog_1 -Deck hog_rider,musketeer,cannon,fireball,barb_log,ice_golem,ice_spirit,skeletons
.\scripts\climb.ps1 -Strategy ia -Deck hog26 -Checkpoint tmp\rl\hog_1_best.pt -Matches 1
```

Make a Hog 2.6 copy of Everlight (needs its checkpoint in `vendor/`):

```powershell
python tools\il_replay_download.py                             # 252,000 recorded games, 825 MB
python -m arena.everlight26.find_games                         # the 14,305 that play this deck
python -m arena.everlight26.imitate --name ev26                # learn their moves, about 2 h
python -m arena.everlight26.blend tmp\rl\ev26\best.pt         # 15% of it, the rest stays Everlight
python -m arena.everlight26.selfplay --name sp26 --hours 9     # then play itself; stops and resumes
python -m arena.everlight26.duel everlight tmp\rl\ev26\blend_15.pt --decks top --games 320
```

Always judge with the last line: imitation alone foresaw humans better (65% of their cards, against
59%) and won 6.5% of its duels.

Film a policy in the simulator, or the vision on a match recorded with `climb.ps1 -Record`:

```powershell
python -m sim.watch --checkpoint tmp\rl\hog_1_best.pt --out tmp\film\battle
python scripts\film_vision.py tmp\dataset\live\<match> --out tmp\film\vision
```

Run the tests with `python -m pytest`.

## Limits

- A unit can be misnamed for up to a second after it lands, while its deploy clock hides it.
- Looks the detector never saw (a hero, a skin) are misnamed until it is shown them:
  `scripts/build_friendly_dataset.py` does it from one recorded match.
- The enemy's elixir is only a rough guess.
- Champions' and heroes' abilities are not used, neither live nor in training.
- The Hog 2.6 copy beats Everlight by little, and only in simulation so far: Everlight still
  plays live. The self-play stage has not run its full length yet.

## Credits

This project started from **[Hasty-CR](https://github.com/hastylmao/Hasty-CR)** (MIT) and stands on:

| Project | What it brings | License |
|---|---|---|
| [RoyaleSim](https://github.com/RoyaleGym/RoyaleSim) | The Rust battle engine under the training | MIT |
| [FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) | The Everlight and Hog 2.6 models that play live | Apache-2.0 |
| [IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay) | The recorded human games | none stated |
| [RoyaleImitate](https://github.com/RoyaleGym/RoyaleImitate) | The table of card names in `data/replay_cards.json` | MIT |
| [CR-Kata-v2](https://github.com/chen-006/CR-Kata-v2) | The Apex-18M model and its engine | MIT |
| [RoyaleFish](https://github.com/fabiospalla9-tech/RoyaleFish) | Another opponent and strategy | Apache-2.0 |
| [ClashRoyaleBuildABot](https://github.com/Pbatch/ClashRoyaleBuildABot) | Reading the hand, elixir and towers | MIT |
| [KataCR](https://github.com/wty-yy/KataCR) and its [detection dataset](https://github.com/wty-yy/Clash-Royale-Detection-Dataset) | The first images and classes of the detector | MIT |
| [clash-royale-tv-replays](https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays) | Frames of every arena | MIT |
| [clash-royale-battles](https://huggingface.co/datasets/raymond9326/clash-royale-battles) | Real ladder decks | see its page |
| [RoyaleAPI](https://royaleapi.com) | Card names and values | see its site |
| [ClashAI](https://github.com/vegetableleaf/ClashAI) | The idea of the deck archetypes and styles | none stated |

The commit history says who wrote what.

## License

[Apache License 2.0](LICENSE). The parts that come from Hasty-CR keep their
[MIT license](LICENSES/Hasty-CR-MIT.txt). See [NOTICE](NOTICE).

Clash Royale is a trademark of Supercell, which has nothing to do with this project.
