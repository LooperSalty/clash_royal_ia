# clash_vision

Two slow steps of the live vision loop. Each gives exactly what the Python it stands for
gives (`tests/test_rust_vision.py`), and without this module Python does the work.

| Step | Python | Rust |
|---|---|---|
| Level plates, ours and theirs (`brain/plates.py`) | 11.5 ms | 2.6 ms |
| 368x652 picture for BuildABot, Pillow's bilinear | 5.9 ms | 2.6 ms |

Milliseconds a frame, 269 recorded frames, 2026-12-27, while a training took the machine.

```powershell
cd rust/vision
maturin build --release
pip install --force-reinstall --no-deps (Get-Item target/wheels/*.whl)
```
