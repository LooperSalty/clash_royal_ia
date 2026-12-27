"""Builds the CR-Kata engine with `live_set` added, into tmp/engine_build/build.

    .venvs/buildabot/Scripts/python.exe arena/live/native/build.py

Needs Visual Studio's C++ compiler. The kit's own sources are copied, never changed.
"""
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KIT, OUT = ROOT / "vendor" / "kata_kit" / "engine", ROOT / "tmp" / "engine_build"
VCVARS = Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat")
SOURCES = ("expr_filter", "data_tables", "pathfinding_grid", "pathfinding_move", "combat_target", "match_deploy",
           "projectile_area", "actions_batch_a", "actions_batch_b", "parity_trace", "official_replay", "battle_world",
           "sim_capi_v2")
FLAGS = ("/nologo /MP8 /c /std:c++20 /O2 /arch:AVX2 /fp:precise /EHsc /MD /bigobj /w /utf-8 /Zc:preprocessor "
         "/DNOMINMAX /DCRSIM_V2_BUILD_DLL=1")


def insert(path: Path, before: str, text: str) -> None:
    source = path.read_text(encoding="utf-8")
    at = source.rindex(before)
    path.write_text(source[:at] + text + "\n" + source[at:], encoding="utf-8")


def main() -> int:
    for folder in ("src", "include", "obj", "build"):
        shutil.rmtree(OUT / folder, ignore_errors=True)
    for folder in ("src", "include"):
        shutil.copytree(KIT / folder, OUT / folder)
    (OUT / "obj").mkdir()
    (OUT / "build").mkdir()
    shutil.copy(HERE / "compat.h", OUT / "compat.h")
    header = OUT / "include" / "crsim" / "battle_world.hpp"
    insert(header, "    // Initialize a standard 1v1 Ladder match from a 10-card ScenarioScript",
           "    int32_t live_set(BattleState& state, const int32_t* head, const int32_t* units, int32_t count) const;")
    insert(OUT / "src" / "battle_world.cpp", "} // namespace crsim", (HERE / "live_set.inc").read_text(encoding="utf-8"))
    insert(OUT / "src" / "sim_capi_v2.cpp", "#ifdef CRSIM_V4_PROBE_HELPER", (HERE / "live_set_capi.inc").read_text(encoding="utf-8"))
    script = OUT / "build_live.cmd"
    script.write_text(
        f'@echo off\ncall "{VCVARS}" >nul 2>nul\ncd /d "{OUT}"\n'
        f'cl {FLAGS} /FI"{OUT / "compat.h"}" /Iinclude /Foobj\\ {" ".join(f"src{chr(92)}{s}.cpp" for s in SOURCES)} || exit /b 1\n'
        f'link /nologo /DLL /OUT:build\\libcrsim_v2.dll obj\\*.obj || exit /b 1\n', encoding="mbcs")
    done = subprocess.run([str(script)], shell=True, capture_output=True, text=True, errors="replace", env=os.environ)
    if done.returncode:
        print(done.stdout[-3000:], done.stderr[-1000:])
        return 1
    shutil.copy(KIT / "build" / "tables_17.456.261210.bin", OUT / "build")
    print(OUT / "build" / "libcrsim_v2.dll")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
