"""Replay an exhausted component through the bundled rigid clock kernel."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from rigid_cached_pairs import run_stage


def check(work, recipe, retained):
    # Body 0 exhausts against fixed body 3 while bodies 1 and 2 merge.
    # The next broad phase joins body 0 to the merged island. The replay
    # certifies the full tick. Optional disjoint bodies also hit the fixed
    # body on the first sweep, and their uncertified tails must survive.
    count = 4 + retained
    data = {
        "inverse_mass": [1, 1, 1, 0] + [1] * retained,
        "tube_lower": [[0, 0, 0]] * count,
        "local_left": [0] * count,
        "pair_a": [0, 1] + list(range(4, count)),
        "pair_b": [3, 2] + [3] * retained,
        "required": [2 + retained],
        "safe_interval": [0.25] * (2 + retained),
        "ccd_status": [0xffffffff, 0, 0, 0, 0xffffffff, 0, 0, 0, 0, 0],
    }

    def schedule(scene, stop_after_merge=False):
        programs, materials = scene["programs"], scene["materials"]
        for name, operation, lanes in [("begin", 0, 64), ("finish", 2, 1)]:
            programs[name] = dict(programs["stage"], dispatch=lanes)
            materials[name] = {"program": name, "inputs": dict(materials["stage"]["inputs"],
                                                                operation=operation, lanes=lanes)}
        for name, rows in [("join", 1), ("clear", 0)]:
            programs[name] = {"schedule": "simulation", "dispatch": 1, "source": """
                struct Inputs { uint rows; };
                void compute(ComputeContext c, Inputs i) {
                    required_store(0, i.rows); pair_a_store(0, 0); pair_b_store(0, 1);
                }"""}
            materials[name] = {"program": name, "inputs": {"rows": rows, **{
                key: {"buffer": key} for key in ("required", "pair_a", "pair_b")}}}
        scene["render"]["duration"] = 1
        scene["simulation"]["init"] = ["begin"]
        steps = ["begin", "stage", "join", "stage", "clear"]
        if not stop_after_merge:
            steps.append("stage")
        scene["simulation"]["steps"] = steps + ["finish"]
        return 1

    resets = run_stage(work, recipe, "clock", data, {"operation": 1, "lanes": 64, "sweep_cap": 1},
                       "local_reset", count, lambda scene: schedule(scene, stop_after_merge=True))
    assert resets == [1, 1, 1, 0] + [0] * retained, resets

    receipt = recipe["receipt"]
    values = run_stage(work, recipe, "clock", data, {"operation": 1, "lanes": 64, "sweep_cap": 1},
                       "work_counts", receipt["words"], schedule)
    assert values[receipt["merges"]] == 2, values
    assert values[receipt["exhausted"]] == retained, values


def check_wide_sleeping_receipt(work, exhausted):
    # One more than the resident sort width takes the Morton path. No island
    # can exhaust a sweep in this stationary, gravity-free scene.
    binary = os.environ["VORK_BIN"]
    scene = {"version": 2, "geometry": {"box": {"std": "box", "size": [.1] * 3}},
             "nodes": [{"type": "camera", "translation": [0, 0, 5]}],
             "render": {"duration": .025, "fps": 40, "resolution": [16, 16]}}
    bodies = [{"geometry": "box", "shape": {"type": "box", "size": [.1] * 3},
               "translation": [i % 64, 1, i // 64], "asleep": True} for i in range(1025)]
    options = {"name": "wide", "body": bodies, "gravity": [0, 0, 0], "dt": .0125}
    built = subprocess.check_output([binary, "sim", "rigid", "-", "--inline"], cwd=work,
                                    input=json.dumps({"scene": scene, "options": options}), text=True)
    source = work / "wide.json"
    source.write_text(json.dumps(json.loads(built)["scene"]))
    query = [{"buffer": "wide_work_counts", "at": options["dt"]}]
    counts, = json.loads(subprocess.check_output([binary, "ask", str(source), json.dumps(query)], cwd=work))
    assert counts[exhausted] == 0, counts


if __name__ == "__main__":
    recipe = json.loads(Path(sys.argv[1]).read_text())
    for retained in (0, 2):
        with tempfile.TemporaryDirectory() as work:
            check(Path(work), recipe, retained)
    with tempfile.TemporaryDirectory() as work:
        check_wide_sleeping_receipt(Path(work), recipe["receipt"]["exhausted"])
