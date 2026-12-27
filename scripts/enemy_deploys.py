"""Which cards the opponent really put down, from the tracks and spell boxes.

Billing every new enemy track the frame it appeared charged three cards for
each one played (453 for 147 on six TV Royale matches, whose elixir bar is on
screen): a name the detector gives a unit for one frame, a projectile that
looks like a Rocket, a unit lost and found again. A deploy is instead

* a track the detector named for several frames, surely at least once,
* that appeared out of nowhere: not where an enemy already stood, which is that
  enemy under another name,
* and not a card played moments ago: seven others stand in the cycle.

Several units of one name appearing together are one card, and how many there
are says which: 14 Skeletons are an Army, 3 are Skeletons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CONFIRM_HITS = 3
CONFIRM_CONF = 0.65          # the best frame of the track must be this sure
GROUP_SECONDS = 0.6          # units of one card appear within this
RENAME_TILES = 1.5           # a new name this close to a known enemy is that enemy
RENAME_SECONDS = 1.5         # ...even one lost this recently
REPLAY_SECONDS = 8.0         # the same card cannot come back sooner
PACK = 3
SPELL_CONF = 0.6
SPELL_HITS = 2
# unit -> (at least this many together, the card), the largest count first. Units
# that never come alone are no card when seen alone: a stray from a Witch, a
# Graveyard, or a pack met earlier.
SWARMS = {
    "skeleton": ((7, "skeleton_army"), (2, "skeletons")),
    "minion": ((5, "minion_horde"), (2, "minions")),
    "barbarian": ((3, "barbarians"), (1, "barbarian_barrel")),
    "royal_recruit": ((3, "royal_recruits"), (1, "royal_delivery")),
    "goblin": ((2, "goblins"),),
    "spear_goblin": ((2, "spear_goblins"),),
    "bat": ((2, "bats"),),
    "guard": ((2, "guards"),),
    "royal_hog": ((2, "royal_hogs"),),
}
GANG = frozenset({"goblin", "spear_goblin"})


@dataclass(frozen=True)
class Deploy:
    card: str
    tile: tuple


def card_of(unit: str, together: int) -> str | None:
    """The card that puts down `together` of `unit`, None when no card does."""
    return next((card for least, card in SWARMS.get(unit, ((1, unit),)) if together >= least), None)


class EnemyDeploys:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._best: dict[int, float] = {}        # track id -> its surest frame
        self._settled: set[int] = set()          # tracks billed, or known not to be a card
        self._renamed: set[int] = set()          # tracks born as another enemy's new name
        self._last: dict[str, float] = {}        # unit or spell -> last time one was billed
        self._spells: dict[str, tuple] = {}      # spell -> (frames seen, surest, last seen, settled)

    def _replayed(self, name: str, now: float) -> bool:
        return now - self._last.get(name, -1e9) < REPLAY_SECONDS

    def units(self, tracks, lost, now: float, deployable) -> list[Deploy]:
        """Cards whose units were confirmed this frame. `deployable(track)` is the
        caller's say on where and how a unit can be a card of its own."""
        enemies = [t for t in tracks if t.side == "enemy"]
        for t in enemies:
            self._best[t.id] = max(self._best.get(t.id, 0.0), t.conf)
            if t.first_seen == now and self._takes_over(t, enemies + list(lost), now):
                self._renamed.add(t.id)
        fresh = [t for t in enemies if t.id not in self._settled]
        packs = [(t, [o for o in fresh if o.name == t.name and o.hits > 1
                      and abs(o.first_seen - t.first_seen) <= GROUP_SECONDS])
                 for t in fresh if t.hits >= CONFIRM_HITS and self._best[t.id] >= CONFIRM_CONF
                 and now - t.first_seen >= GROUP_SECONDS]        # let the whole card appear
        found = []
        for t, mates in sorted(packs, key=lambda pack: -len(pack[1])):
            if t.id in self._settled:
                continue
            self._settled.update(o.id for o in mates)
            card = card_of(t.name, len(mates))
            if (card is None or self._replayed(t.name, now)
                    or not any(deployable(o) for o in mates)):
                continue
            # A pack is no misreading of the one enemy standing there.
            if len(mates) < PACK and t.id in self._renamed:
                continue
            self._last[t.name] = now
            if t.name in GANG:
                other = next(iter(GANG - {t.name}))
                if now - self._last.get(other, -1e9) <= 2 * GROUP_SECONDS + 0.5:
                    continue                      # the other half of a Goblin Gang
            found.append(Deploy(card, (t.x, t.y)))
        return found

    def _takes_over(self, track, others, now: float) -> bool:
        """`track`, born this frame, stands where a known enemy was and is no longer
        seen: the same enemy under another name. One still seen beside it is not."""
        return any(o.id in self._settled and o.name != track.name and o.side == "enemy"
                   and 0.0 < now - o.last_seen <= RENAME_SECONDS
                   and math.hypot(o.x - track.x, o.y - track.y) <= RENAME_TILES
                   for o in others)

    def spells(self, seen, now: float) -> list[Deploy]:
        """`seen`: (name, x, y, conf, ...) of the spells that are not ours."""
        found = []
        for name, x, y, conf, *_ in seen:
            frames, best, last, settled = self._spells.get(name, (0, 0.0, -1e9, False))
            if now - last > 1.0:
                frames, best, settled = 0, 0.0, False
            frames, best = frames + (last != now), max(best, conf)
            if not settled and frames >= SPELL_HITS and best >= SPELL_CONF:
                settled = True                    # once, however long it stays in sight
                if not self._replayed(name, now):
                    found.append(Deploy(name, (x, y)))
                    self._last[name] = now
            self._spells[name] = (frames, best, now, settled)
        return found
