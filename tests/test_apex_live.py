"""What the live copy of Apex may see."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
if not (ROOT / "vendor" / "kata_kit").is_dir():
    pytest.skip("CR-Kata kit missing", allow_module_level=True)

from arena.engine import HOG_BARREL, Engine, Match  # noqa: E402
from arena.live.gpu import live_words  # noqa: E402
from arena.live.mask import live_view  # noqa: E402


@pytest.fixture(scope="module")
def game():
    engine, rng = Engine(), np.random.default_rng(0)
    deck = engine.deck(HOG_BARREL)
    match, packets = Match(engine, deck, deck, 3), []
    for turn in range(320):
        for seat in (0, 1):
            words, _ = match.packet(seat)
            view = engine.view(words)
            ready = [k for k in range(4) if view.playable[k]]
            if ready and rng.random() < 0.2:
                card = int(rng.choice(ready))
                y, x = rng.choice(np.argwhere(view.tiles[card]))
                match.play(seat, (card + 1, int(y * 18 + x)), view)
        if turn % 40 == 39:
            packets.append(np.array(match.packet(0)[0]))
        match.step()
    match.close()
    return engine, np.stack(packets)


def test_units_towers_and_hand_stay_and_projectiles_go(game):
    engine, packets = game
    for words in packets:
        full, seen = engine.view(words), engine.view(live_view(words))
        assert seen.towers == full.towers and seen.hand == full.hand and seen.elixir == int(full.elixir)
        shown = [u for u in full.units if u.kind in ("troop", "building")]
        assert [(u.card, u.mine, u.x, u.y, u.hp) for u in seen.units] == [(u.card, u.mine, u.x, u.y, u.hp) for u in shown]


def test_the_future_is_the_present(game):
    words = live_view(game[1])
    assert (words[:, 240:288] == words[:, 192:240]).all() and (words[:, 288:336] == words[:, 192:240]).all()


def test_both_versions_agree(game):
    packets = game[1]
    on_gpu = live_words(torch.from_numpy(packets.view(np.int32)), None).numpy().view(np.uint32)
    assert (on_gpu == live_view(packets)).all()


def test_a_packet_built_from_the_screen_is_the_engines(game):
    """Every field the network reads, on real positions; tiles may differ by a building's footprint."""
    from arena.live.mask import _features, unbf16
    from arena.live.packet import Builder, Screen, SeenUnit
    engine, packets = game
    builder = Builder(HOG_BARREL)
    for words in packets:
        seen, view = live_view(words), engine.view(live_view(words))
        f = unbf16(_features(seen[None])[0])
        at = lambda word: ((int(word) & 0xFFFF) / 1000, (int(word) >> 16) / 1000)  # noqa: E731
        units = tuple(SeenUnit(int(seen[t]) & 0xFFFF, round(f[t, 57] * 256), bool(f[t, 0]), *at(seen[152 + t]),
                               float(f[t, 5]), bool(f[t, 13]), bool(f[t, 14])) for t in range(46, 88) if seen[t] >> 16 & 1)
        events = tuple((view.tick - round(float(f[t, 3]) * 600), engine.names[int(seen[t]) & 0xFFFF], *at(seen[326 + t]))
                       for t in range(24, 40) if seen[t] >> 16 & 1)
        built = builder.build(Screen(view.tick, int(view.elixir), tuple(h or None for h in view.hand), view.next_card,
                                     {k: share for k, (_, share) in view.towers.items()}, units, events,
                                     ("Cannon",) * round(float(f[23, 20]) * 128), view.overtime))
        again = engine.view(built)
        assert again.hand == view.hand and again.next_card == view.next_card and again.playable == view.playable
        assert [(u.card, u.mine, u.x, u.y, u.kind) for u in again.units] == [(u.card, u.mine, u.x, u.y, u.kind) for u in view.units]
        g = unbf16(_features(built[None])[0])
        same = [t for t in range(24) if t != 23]               # clock, hand, queue
        columns = [c for c in range(64) if c != 3]             # tile counts: buildings take some away
        assert np.allclose(g[same][:, columns], f[same][:, columns], atol=0.02), view.tick
        assert np.allclose(g[40:46], f[40:46], atol=0.01) and np.allclose(g[24:40], f[24:40], atol=0.02)
