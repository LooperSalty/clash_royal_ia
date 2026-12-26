"""What the HUD writes: grouped tags, no overlap, and the policy's dump made readable."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from control_panel.hud_model import SeenUnits, recent_plays, short_reason, stack, tags, thought  # noqa: E402
from control_panel.live_view_model import Box, BoxFollower  # noqa: E402

REASON = ("FL2.6 t=94.0s p_act=0.16 value=-0.70 card_id=None -> WAIT | elixir=10 "
          "main=['cannon'] | vois ennemis=[] allies=[]")


def box(name, x, y, side="enemy", conf=0.9):
    return Box(side, name, conf, (x, y, x + 40, y + 50))


def test_a_pack_shares_one_tag_with_its_least_sure_member():
    found = tags([box("skeleton", 100, 100), box("skeleton", 130, 110, conf=0.5),
                  box("skeleton", 800, 100), box("skeleton", 120, 100, side="ally")], 12, 26)
    assert sorted((t.text, t.side, t.conf) for t in found) == [
        ("Skeleton", "ally", 0.9), ("Skeleton", "enemy", 0.9), ("Skeleton ×2", "enemy", 0.5)]


def test_stacked_tags_never_cover_each_other():
    out = stack([(0, 100, 50, 10), (20, 98, 50, 10), (40, 102, 50, 10), (300, 100, 50, 10)])
    assert out[3] == (300, 100, 50, 10) and out[2] == (40, 102, 50, 10)
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            assert a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1]


def test_reasons_are_sentences():
    assert thought(REASON) == (0.16, -0.70) and short_reason(REASON) == "Attend le bon moment"
    assert short_reason(REASON.replace("WAIT", "PLAY hog_rider (3,14)")) == "Joue Hog rider (3,14)"
    assert thought("Push voie gauche") is None and short_reason("Push voie gauche") == "Push voie gauche"
    assert recent_plays(["12:00:01 giant (8,0) - Géant au fond", "autre"]) == [("12:00:01", "Giant", "8, 0")]


def test_seen_units_last_one_match_and_ignore_doubtful_ones():
    seen = SeenUnits()
    frame = {"screen": "in_game", "enemies": [{"name": "pekka", "conf": 0.9}, {"name": "bat", "conf": 0.4}]}
    assert seen.update(frame) == ("pekka",)
    assert seen.update({"screen": "unknown"}) == ("pekka",)
    assert seen.update({"screen": "end_of_game"}) == ()


def test_life_follows_the_box():
    follower = BoxFollower()
    unit = {"name": "pekka", "conf": 0.9, "px": 100, "py": 100, "hp": 0.4}
    for stamp in (1.0, 1.1):
        follower.update({"time": stamp, "enemies": [unit]}, received=stamp)
        assert follower.frame(stamp)[0].hp == 0.4
