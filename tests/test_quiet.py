import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.quiet import Quiet, move_optimiser, spare_cores


def test_a_game_gets_the_fast_cores():
    assert spare_cores(24, 16) == list(range(16, 24))          # i7-13700KF: 8 fast, 8 efficient
    assert spare_cores(16, 8) == [12, 13, 14, 15]              # every core alike
    assert spare_cores(1, 1) == [0]


def test_the_training_leaves_the_gpu_while_the_game_runs(monkeypatch):
    import psutil
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    changes = []
    monkeypatch.setattr(psutil.Process, "nice", lambda self, value=None: changes.append(value))
    monkeypatch.setattr(psutil.Process, "cpu_affinity", lambda self, cores=None: changes.append(cores) or [0, 1])
    quiet = Quiet(["Game.exe"], log=lambda line: None)
    for playing, device in ((False, "cuda"), (True, "cpu"), (True, "cpu"), (False, "cuda")):
        monkeypatch.setattr(quiet, "_game", lambda playing=playing: playing)
        assert quiet.device() == device
    assert changes.count(psutil.IDLE_PRIORITY_CLASS) == 1 and changes[-1] == psutil.BELOW_NORMAL_PRIORITY_CLASS


def test_learning_goes_on_after_a_move():
    import torch
    layer = torch.nn.Linear(2, 1)
    optimiser = torch.optim.Adam(layer.parameters())
    layer(torch.ones(1, 2)).sum().backward()
    optimiser.step()
    move_optimiser(optimiser, "cpu")
    optimiser.step()
