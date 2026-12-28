"""Keep a long training out of a game's way.

While one of the named programs runs, the training leaves the GPU, moves to the
processor's efficiency cores and takes the lowest priority. It takes the GPU
back when the game is closed.
"""

from __future__ import annotations

import psutil


def spare_cores(logical: int, physical: int) -> list[int]:
    """The efficiency cores of a hybrid processor, numbered last; else its last quarter."""
    fast = logical - physical                      # only the fast cores run two threads
    if 0 < fast < physical:
        return list(range(2 * fast, logical))
    return list(range(logical - max(1, logical // 4), logical))


class Quiet:
    def __init__(self, programs: list[str], log=print):
        self.programs = {name.strip().lower() for name in programs if name.strip()}
        self.log = log
        self.playing = False
        self._everywhere = psutil.Process().cpu_affinity()

    def _game(self) -> bool:
        return any((process.info["name"] or "").lower() in self.programs
                   for process in psutil.process_iter(["name"]))

    def device(self) -> str:
        """Where to compute now; call it between two batches."""
        import torch
        gpu = "cuda" if torch.cuda.is_available() else "cpu"
        if not self.programs:
            return gpu
        playing = self._game()
        if playing != self.playing:
            self.playing = playing
            me = psutil.Process()
            cores = spare_cores(psutil.cpu_count(), psutil.cpu_count(logical=False)) if playing else self._everywhere
            me.cpu_affinity(cores)
            me.nice(psutil.IDLE_PRIORITY_CLASS if playing else psutil.BELOW_NORMAL_PRIORITY_CLASS)
            torch.set_num_threads(max(1, min(len(cores), 8)))
            self.log(f"a game is on: processor only, cores {cores[0]}-{cores[-1]}" if playing
                     else f"no game any more: back on {gpu}")
        return "cpu" if playing else gpu


def move_optimiser(optimiser, device: str) -> None:
    """Follow a network that changed device (its parameters' data moves in place, Adam's memory does not)."""
    import torch
    for state in optimiser.state.values():
        for key, value in state.items():
            if torch.is_tensor(value) and key != "step":
                state[key] = value.to(device)
