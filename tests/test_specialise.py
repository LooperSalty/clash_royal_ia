"""Specialising Apex: the maths that would fail silently, and an export the engine accepts."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs the GPU", allow_module_level=True)
try:
    from arena.specialise.net import ApexNet, Apex18MActor
    from arena.specialise.policy import draw, log_prob
    from arena.specialise.train import GAMMA, LAMBDA, returns
except (RuntimeError, ImportError, FileNotFoundError) as missing:
    pytest.skip(str(missing), allow_module_level=True)


def test_returns_stop_at_the_end_of_a_game():
    rewards = np.array([[0.0], [1.0], [0.0]], np.float32)
    dones = np.array([[0.0], [1.0], [0.0]], np.float32)
    values = np.array([[0.2], [0.4], [0.1]], np.float32)
    advantage, target = returns(rewards, dones, values, np.array([0.5], np.float32))
    assert advantage[1, 0] == pytest.approx(0.6)                    # nothing leaks in from the next game
    assert advantage[0, 0] == pytest.approx(GAMMA * 0.4 - 0.2 + GAMMA * LAMBDA * 0.6)
    assert advantage[2, 0] == pytest.approx(GAMMA * 0.5 - 0.1) and np.allclose(target, advantage + values)


def test_only_legal_actions_are_drawn_and_a_wait_has_no_tile():
    act = torch.full((200, 7), -1e9)
    act[:, 0], act[:, 2] = 0.0, 0.0
    tile = torch.full((200, 4, 576), -1e9)
    tile[:, 1, [7, 9]] = 0.0
    slot, cell = draw(act, tile)
    assert set(slot.tolist()) == {0, 2} and set(cell[slot == 2].tolist()) == {7, 9} and not cell[slot == 0].any()
    odds = log_prob(act, tile, slot, cell)
    assert torch.allclose(odds, torch.where(slot == 0, 0.5, 0.25).log())


def test_export_loads_as_a_published_actor(tmp_path):
    net = ApexNet()
    with torch.no_grad():
        net.weights[3].mul_(1.01)
    net.export(tmp_path / "copy.npz", "test")
    loaded = Apex18MActor(tmp_path / "copy.npz", device="cuda", compensated_bf16=False)     # checks every hash
    words = torch.zeros((1, 3712), dtype=torch.int32, device="cuda")
    effects = torch.zeros((1, 4, 576, 4), dtype=torch.int32, device="cuda")
    with torch.no_grad():
        ours, _, _ = net(words, effects)
    theirs, _ = loaded.forward_tensors(words, effects.flatten(1))
    assert torch.allclose(ours, theirs)


def test_learning_the_value_leaves_the_policy_alone():
    net = ApexNet()
    words = torch.zeros((2, 3712), dtype=torch.int32, device="cuda")
    words[:, 0] = 1792 | 1 << 16                # the match token: an empty packet has nothing to read
    _, _, value = net(words, torch.zeros((2, 4, 576, 4), dtype=torch.int32, device="cuda"))
    value[:, 0].sum().backward()
    assert net.value.grad.abs().sum() > 0
    assert all(w.grad is None or not w.grad.any() for w in net.weights)
