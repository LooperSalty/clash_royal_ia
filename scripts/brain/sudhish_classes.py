"""Class names of the external sudhish v10 detector, translated to ours.

Opt in with `HASTYCR_DETECTOR=sudhish`, or `YoloVision(weights=SUDHISH_WEIGHTS)`.
The default detector is untouched.
"""

from __future__ import annotations

from pathlib import Path

SUDHISH_WEIGHTS = (Path(__file__).resolve().parents[2]
                   / "vendor" / "hf-sudhish-detector" / "v10" / "best.pt")

# Towers and interface: dropped.
_IGNORED = """
    king-tower queen-tower cannoneer-tower dagger-duchess-tower clock elixir dirt
""".split()

# Spelled the same in our detector (tmp/yolo/cr.yaml).
_SAME = """
    archer archer-evolution archer-queen arrows axe baby-dragon balloon bandit
    barbarian barbarian-barrel barbarian-evolution barbarian-hut bat bat-evolution
    battle-healer battle-ram battle-ram-evolution bomb bomb-tower bomber
    bomber-evolution bowler cannon cannon-cart clone dark-prince dart-goblin
    earthquake electro-dragon electro-giant electro-spirit electro-wizard
    elite-barbarian elixir-collector elixir-golem-big elixir-golem-mid
    elixir-golem-small executioner fire-spirit fireball firecracker
    firecracker-evolution fisherman flying-machine freeze furnace giant
    giant-skeleton giant-snowball goblin goblin-ball goblin-barrel goblin-brawler
    goblin-cage goblin-drill goblin-giant goblin-hut golden-knight golem golemite
    graveyard guard heal-spirit hog hog-rider hunter ice-golem ice-spirit
    ice-spirit-evolution ice-wizard inferno-dragon inferno-tower knight
    knight-evolution lava-hound lava-pup lightning little-prince lumberjack
    magic-archer mega-knight mega-minion mighty-miner miner mini-pekka minion
    monk mortar mortar-evolution mother-witch musketeer night-witch pekka
    phoenix-big phoenix-egg phoenix-small poison prince princess rage ram-rider
    rascal-boy rascal-girl rocket royal-delivery royal-ghost royal-giant
    royal-giant-evolution royal-guardian royal-hog royal-recruit
    royal-recruit-evolution skeleton skeleton-barrel skeleton-dragon
    skeleton-evolution skeleton-king skeleton-king-skill sparky spear-goblin tesla
    tesla-evolution the-log tombstone tornado valkyrie valkyrie-evolution
    wall-breaker wall-breaker-evolution witch wizard x-bow zap zap-evolution zappy
""".split()

# Evolutions our detector has no class for: read as the base card.
_EVOLVED = """
    baby-dragon cannon dart-goblin electro-dragon executioner furnace
    giant-snowball goblin-barrel goblin-cage goblin-drill goblin-giant hunter
    inferno-dragon lumberjack mega-knight musketeer pekka royal-ghost royal-hog
    skeleton-barrel witch wizard elite-barbarian minion princess
""".split()

# No name of ours yet. Kept as they are so `YoloVision.unresolved` reports them
# instead of the board silently losing them.
NOT_YET_OURS = frozenset("""
    berserker boss-bandit goblin-curse goblin-demolisher goblin-machine
    goblinstein rune-giant spirit-empress suspicious-bush vines void
    barbarian-launcher party-hut party-rocket raging-prince rocket-silo ronin
    baby-goblin
""".split())

SUDHISH_TO_OURS: dict[str, str | None] = {
    **dict.fromkeys(_IGNORED),
    **{name: name for name in _SAME},
    **{f"{name}-evolution": name for name in _EVOLVED},
    **{name: name for name in NOT_YET_OURS},
    "skeleton-army-evolution": "skeleton",
    "minion-giant": "minion_giant",
}
