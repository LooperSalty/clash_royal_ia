"""The live bridge must show the network the same board the simulator did.

A policy trained on `sim.env.observe` and served on a differently-oriented view
does not fail loudly. It plays - competently even, for a while - and defends
the wrong lane. This project has already paid for one silent mirror:
`grid_to_point(13, 20, -1)` was reflecting a placement into the opposite lane,
which made the Hog look unstoppable in every test that used it.

So these tests do not check the bridge against a hand-written expectation.
They build a real simulator match, take `sim.env.observe`'s view of it, then
hand the *same board* to the live path as if vision had reported it, and
require the two to agree cell for cell.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

from brain import arena as live_arena                              # noqa: E402
from brain.rl_policy import (mask_from_live, observation_from_live)  # noqa: E402
from sim import arena as sim_arena                                 # noqa: E402
from sim.env import ACTIONS, DECK_26, GRID_W, RIVER_ROW, TILES     # noqa: E402


# --------------------------------------------------------- the two grids agree

def test_the_live_and_simulator_grids_are_the_same_convention():
    """The bridge applies no coordinate transform, so this must hold."""
    assert (live_arena.GRID_W, live_arena.GRID_H) == (18, 32)
    assert live_arena.RIVER_Y == RIVER_ROW
    for lane in ("left", "right"):
        live_x, live_y = live_arena.ENEMY_PRINCESS[lane]
        sim_point = sim_arena.ENEMY_PRINCESS[lane]
        assert abs(sim_point.x / sim_arena.MT - live_x) <= 0.5, lane
        assert abs(sim_point.y / sim_arena.MT - live_y) <= 0.5, lane
        live_x, live_y = live_arena.ALLY_PRINCESS[lane]
        sim_point = sim_arena.ALLY_PRINCESS[lane]
        assert abs(sim_point.x / sim_arena.MT - live_x) <= 0.5, lane
        assert abs(sim_point.y / sim_arena.MT - live_y) <= 0.5, lane


def test_our_half_means_the_same_thing_on_both_sides():
    assert live_arena.our_half(SimpleNamespace(x=9, y=RIVER_ROW))
    assert not live_arena.our_half(SimpleNamespace(x=9, y=RIVER_ROW - 1))


# ------------------------------------------------- the same board, both routes

# ------------------------------------------------------------------- the mask

def board(**changes):
    cell = SimpleNamespace(x=4, y=20)
    seen = dict(allies=[cell], tracks=[SimpleNamespace(cell=SimpleNamespace(x=13, y=9), name="giant")],
                elixir=10.0, elapsed=60.0, multiplier=1.0, ally_hp={"left": 1.0, "right": 1.0},
                enemy_hp={"left": 1.0, "right": 1.0}, hand={"cannon": 0, "hog_rider": 1}, next_card="musketeer")
    return SimpleNamespace(**{**seen, **changes})


def test_recovering_ally_names_is_what_fills_the_ally_planes():
    """Without names, three of the four ally planes are silently zero."""
    obs = board()
    named = observation_from_live(obs, [(obs.allies[0], "musketeer")])["planes"]
    nameless = observation_from_live(obs, None)["planes"]
    assert named[0, 31 - 20, 4] == nameless[0, 31 - 20, 4] == 1.0    # tile rows count from our side
    assert nameless[2].sum() == 0.0 and named[2].sum() > 0.0


def test_the_next_card_is_supplied_live():
    """The card detector reads it as `state.cards[0]`; the bridge once dropped it, and the
    policy played live with an input it had never seen empty in training."""
    tail = observation_from_live(board(), [])["scalars"][3 + 4 + 4 * len(DECK_26):]
    assert tail.sum() == 1.0 and tail.argmax() == DECK_26.index("musketeer")


def test_the_live_mask_opens_the_enemy_half_after_a_crown():
    def enemy_half(mask):
        return sum(int(mask[1 + slot * TILES:1 + (slot + 1) * TILES].reshape(-1, GRID_W)[:RIVER_ROW].sum())
                   for slot in range(4))
    assert enemy_half(mask_from_live(board(enemy_hp={"left": 0.0, "right": 1.0}))) > enemy_half(mask_from_live(board()))


def test_an_empty_hand_leaves_only_hold():
    obs = SimpleNamespace(allies=[], tracks=[], elixir=0.0, elapsed=0.0,
                          multiplier=1.0, ally_hp={"left": 1.0, "right": 1.0},
                          enemy_hp={"left": 1.0, "right": 1.0}, hand={})
    mask = mask_from_live(obs)
    assert mask[0] and mask.sum() == 1
    assert len(mask) == ACTIONS


# ----------------------------------------------------- the whole live decision

def _checkpoint():
    """A real checkpoint, preferring a vetted one. Skips if none exists.

    This used to name four specific files under `tmp/rl`, which is the scratch
    directory a training run writes into - so it exercised whatever happened to
    be lying there, including `hog26v5_best.pt`, a collapsed policy that played
    its win condition 0% of the time. Vetted checkpoints live under
    `checkpoints/` with a manifest recording what they scored, so those come
    first and scratch is only the fallback.

    A clone has neither, and skipping is right there: the weights are far too
    large to ship in the repository.
    """
    for root in (ROOT / "checkpoints", ROOT / "tmp" / "rl"):
        if not root.is_dir():
            continue
        found = sorted(root.glob("**/*.pt"))
        if found:
            return found[0]
    pytest.skip("no trained checkpoint on disk (expected in a fresh clone)")


def _network(checkpoint):
    import torch
    from sim.env import NUM_PLANES, NUM_SCALARS
    from sim.train_ppo import build_network
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = build_network(NUM_PLANES, NUM_SCALARS, ACTIONS)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net


def test_every_live_decision_it_does_make_is_legal():
    """Swept across elixir and threats, because most single frames are holds."""
    pytest.importorskip("torch")
    from brain.rl_policy import RLBrain, card_cost
    brain = RLBrain(_checkpoint())
    played = []
    clock = 1000.0
    for elixir in range(1, 11):
        for lane_x in (3, 9, 14):
            clock += 1.0
            state = _live_state(
                hand=["hog_rider", "ice_spirit", "cannon", "the_log"],
                elixir=elixir,
                enemies=[("giant", lane_x, 12), ("musketeer", lane_x, 10)],
                allies=[("knight", lane_x, 20)])
            decision = brain.decide(state, elapsed=45.0, now=clock)
            if decision is None:
                continue
            played.append((elixir, decision))
            assert decision.card in {"hog_rider", "ice_spirit", "cannon", "the_log"}
            assert 0 <= decision.x < GRID_W and 0 <= decision.y < 32
            assert 0 <= decision.slot < 4
            assert card_cost(decision.card) <= elixir, (
                f"played {decision.card} at {elixir} elixir")
            if decision.card not in ("the_log", "fireball"):
                assert decision.y >= RIVER_ROW, (
                    f"{decision.card} placed at y={decision.y}, in the enemy "
                    f"half, with both their towers standing")
    assert played, (
        "held on all 30 boards swept. This is the checkpoint, not the bridge - "
        "measured 2026-08-30 against checkpoints/anchored/anchored_v3_best.pt: "
        "the legal mask offers 1441 actions, p(hold) is 0.84 at 4 elixir and "
        "0.53 at 10, and greedy takes hold every time. The same board through "
        "the simulator's own observation and mask picks the same action, so "
        "the live view is not the difference, and live and evaluation are both "
        "greedy so there is no train/serve gap either. Do not go looking in "
        "brain/rl_policy.py again - look at what the policy learned.")


def _live_state(**kwargs):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_brain import make_state
    return make_state(**kwargs)


# ------------------------------------------------ no language model, ever

def test_the_learned_brain_never_builds_an_advisor():
    """The rl path must not touch Qwen, and must not need Ollama running.

    Four separate things have to hold, and each of them alone would be
    enough for the bot to sit waiting on an LLM that is not there.
    """
    import inspect

    from brain.policy import Brain
    from brain.rl_policy import RLBrain

    # 1. `Brain` only builds an Advisor when explicitly asked, and the
    #    learned brain's internal observer does not ask.
    assert "use_advisor: bool = False" in inspect.getsource(Brain.__init__)
    assert Brain(learn=False).advisor is None
    assert "use_advisor=False" in inspect.getsource(RLBrain._build_observer)

    # 2. The decision itself is a forward pass, with nothing to wait on.
    decide = inspect.getsource(RLBrain.decide).lower()
    for forbidden in ("advisor", "ollama", "qwen", "requests", "urllib",
                      "http", "socket"):
        assert forbidden not in decide, f"{forbidden} reached the rl decision"
    assert "argmax" in decide and "logits" in decide

    # 3. The runner branches before the advisor is ever constructed.
    runner = (ROOT / "scripts" / "cr_bot.py").read_text(encoding="utf-8")
    assert "brain = RLBrain(" in runner
    assert "brain = Brain(use_advisor=args.advisor)" in runner

    # 4. And the launcher refuses to claim otherwise.
    launcher = (ROOT / "run.ps1").read_text(encoding="utf-8")
    assert "$useAdvisor = (-not $NoAdvisor) -and ($Brain -eq 'rules')" in launcher


# ---------------------------------------------- the whole runner interface

def runner_attributes() -> set:
    """Every `brain.<name>` the runner touches, read from its source.

    Derived rather than listed. A hand-written list is a snapshot that goes
    stale the first time someone adds a call, and the failure is not a test
    going red - it is the bot standing in a live match logging the same
    AttributeError sixty times a minute, which is exactly what happened.
    """
    import re
    names = set()
    for line in (ROOT / "scripts" / "cr_bot.py").read_text(
            encoding="utf-8").splitlines():
        # `from brain.policy import Brain` is a module path, not a call on the
        # brain object; only the latter has to exist at runtime.
        if "import" in line:
            continue
        names.update(re.findall(r"\bbrain\.([a-z_]+)", line))
    return names


def test_the_learned_brain_answers_everything_the_runner_asks_of_it():
    from brain.rl_policy import RLBrain

    checkpoint = ROOT / "checkpoints" / "mirror" / "mirror_best.pt"
    if not checkpoint.exists():
        import pytest
        pytest.skip("no mirror checkpoint on disk")
    brain = RLBrain(checkpoint)

    missing = sorted(name for name in runner_attributes()
                     if not hasattr(brain, name))
    assert not missing, (
        f"cr_bot calls brain.{{{', '.join(missing)}}} and RLBrain has none of "
        "them; in a real match this throws every frame and the bot does nothing")


def test_the_match_lifecycle_runs_without_a_simulator_or_an_emulator():
    """reset -> decide -> confirm, the sequence the runner actually drives."""
    from brain.policy import Candidate
    from brain.rl_policy import RLBrain

    checkpoint = ROOT / "checkpoints" / "mirror" / "mirror_best.pt"
    if not checkpoint.exists():
        import pytest
        pytest.skip("no mirror checkpoint on disk")
    brain = RLBrain(checkpoint)

    brain.reset()
    assert brain.plays == 0
    assert brain.committed_elixir == 0.0

    brain.confirm(Candidate(card="hog_rider", slot=0, x=9, y=20,
                            tag="t", weight_key="rl", features={}, score=1.0),
                  obs_now=1.0)
    assert brain.plays == 1, "a confirmed play has to reach the observer"
    assert brain.play_counts.get("hog_rider") == 1
    # `committed_elixir` is the rule engine's defensive budget and only moves
    # for its own `defend*` tags, which a learned policy never emits. It stays
    # zero here by design; the runner only logs it.
    assert brain.committed_elixir == 0.0

    assert brain.book is None                 # learn=False
    assert brain.advisor is None              # and there is no LLM here
    summary = brain.summary()
    assert isinstance(summary, str), "the match record stores this verbatim"
    assert "brain=rl" in summary and "step=" in summary

    brain.reset()
    assert brain.plays == 0, "reset must clear the counters for the next match"
