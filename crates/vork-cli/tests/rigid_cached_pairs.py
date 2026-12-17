"""Dispatch the bundled rigid stages against the same reordered pair stream."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


PAIR_ROWS = {
    # Same row, miss, moved contact, moved pair without contacts.
    "required": [4], "pair_b": [1, 2, 3, 4],
    "cached_count": [3], "cached_b": [1, 3, 4], "cached_contacts": [1, 1, 0],
    "inverse_mass": [0, 1, 1, 1, 1], "remaining": [0.5], "local_left": [0.5] * 5,
}


def run_stage(work, recipe, stage, data, inputs, output, count, configure=None):
    bindings = recipe["materials"][stage]["inputs"] | {"pair_capacity": 4} | inputs
    buffers = {}
    for name in (value["buffer"] for value in bindings.values() if isinstance(value, dict)):
        value_type = recipe["buffers"][name]["type"]
        zero = [0] * int(value_type[-1]) if "vec" in value_type else 0
        # Five bodies and four contact slots per pair are sufficient here.
        buffers[name] = {"type": value_type, "data": (PAIR_ROWS | data).get(name, [zero] * 16)}
    buffers["result"] = {"type": "vec3", "data": [[0, 0, 0]] * count}
    scene = {
        "version": 2,
        "render": {"resolution": [16, 16], "duration": 0.5, "fps": 2},
        "nodes": [{"type": "camera", "name": "camera", "translation": [0, 1, 2]},
                  {"type": "mesh", "name": "result", "geometry": "result"}],
        "geometry": {"result": {"topology": "points", "attributes": {"POSITION": "result"},
                                "widths": {"type": "f32", "data": [0.001] * count}}},
        "buffers": buffers,
        "programs": {
            "stage": {"source": recipe["programs"][stage]["source"], "schedule": "simulation", "dispatch": 64},
            "probe": {"schedule": "frame", "dispatch": count, "source": """
                struct Inputs {};
                void compute(ComputeContext c, Inputs i) {
                    result_store(c.id.x, float3(float(row_load(c.id.x)), 0., 0.));
                }"""},
        },
        "materials": {
            "stage": {"program": "stage", "inputs": bindings},
            "probe": {"program": "probe", "inputs": {"row": {"buffer": output},
                                                      "result": {"buffer": "result"}}},
        },
        "simulation": {"t0": 0, "dt": 0.5, "seed": 0,
                       "state": sorted(set(buffers) - {"result"}), "init": ["stage"], "steps": ["stage"]},
    }
    sample_index = 0
    if stage == "prepare_contacts":
        # Advance once. The renderer snapshots the tick-start stream before
        # the broad-phase stand-in replaces it with the reordered cache.
        scene["render"]["duration"] = 1
        scene["simulation"]["steps"] = ["reorder", "stage"]
        scene["programs"]["reorder"] = {"schedule": "simulation", "dispatch": 1, "source": """
            struct Inputs {};
            void compute(ComputeContext c, Inputs i) {
                if (c.id.x != 0) return;
                cached_count_store(0, 3);
                cached_b_store(0, 1); cached_b_store(1, 3); cached_b_store(2, 4);
                cached_patch_kind_store(0, 11);
            }"""}
        scene["materials"]["reorder"] = {"program": "reorder", "inputs": {
            name: {"buffer": name} for name in ("cached_count", "cached_b", "cached_patch_kind")}}
        sample_index = 1
    if configure:
        sample_index = configure(scene)
    path, take = work / f"{stage}-{output}.json", work / f"{stage}-{output}.vtake"
    path.write_text(json.dumps(scene))
    subprocess.run([os.environ["VORK_BIN"], "take", "publish", str(path), "--output", str(take)],
                   check=True, cwd=work)
    blob = take.read_bytes()
    index = struct.unpack_from("<Q", blob, len(blob) - 16)[0]
    sample = json.loads(blob[index:-16])["outputs"]["result"][sample_index]
    column = next(column for column in sample["columns"] if column["array"]["semantic"] == "POSITION")
    values = [struct.unpack_from("<f", blob, column["offset"] + 12 * row)[0] for row in range(count)]
    print(f"{stage} {output}: {values}", flush=True)
    return values


def check_dense_plan(work, recipe):
    # The only awake root is in the second subgroup. Its reduction must
    # reach both the ordinary and overflow dispatches. Then let it sleep.
    counts = [0] * 104
    counts[0], counts[32], counts[97] = 1, 1, 33
    for asleep in (0, 1):
        case = work / f"dense-{asleep}"
        case.mkdir()
        dispatch = run_stage(case, recipe, "dense_colour", {
            "dense_counts": counts, "dense_dispatch": [0] * 318,
            "dense_roots": list(range(33)), "local_active": [1] * 33,
            "asleep": [1] * 32 + [asleep], "dense_impact": [3] * 33,
        }, {"phase": 15, "body_count": 33}, "dense_dispatch", 318)
        assert [dispatch[3 * slot] for slot in (0, 32, 33, 65, 72, 104, 105)] == [1 - asleep] * 7


def check(work, recipe):
    check_dense_plan(work, recipe)

    # The first pair strikes at one end of a rotating face. Only that
    # point has a rebound target. The second pair closes inelastically.
    onset = run_stage(work, recipe, "prepare_contacts", {
        "local_active": [1] * 5, "contact_count": [2, 1, 0, 0],
        "normal": [[1, 0, 0]] * 4, "bounciness": [0, 1, 0, 0, 0],
        "velocity": [[0, 0, 0], [0, 0, 0], [-1, 0, 0]] + [[0, 0, 0]] * 2,
        "angular_velocity": [[0, 0, 0], [0, 0, 1]] + [[0, 0, 0]] * 3,
        "anchor_b": [[0, 1, 0]] + [[0, 0, 0]] * 15,
    }, {"pair_lanes": 4}, "impact_onset", 4)
    assert onset[0] and onset[1], onset
    onset[2] = onset[0]  # An inactive retained patch keeps its impulses.

    impulses = run_stage(work, recipe, "cache_contacts", {
        "contact_count": [2, 1, 1, 1], "impact_onset": [int(value) for value in onset], "speculative": [0, 0, 2, 1],
        "normal_impulse": [3] * 16,
    }, {"pair_lanes": 4}, "cached_normal_impulse", 16)
    assert impulses[1] == 3, impulses
    assert impulses[::4] == [0, 3, 3, 0], impulses

    # SAT copies the cached feature ID. Different cached rows carry different IDs.
    features = run_stage(work, recipe, "convex_axes", {
        "face_count": [1] * 5, "pose_unchanged": [1] * 5,
        "cached_axes": [[0, 11, 0], [0, 22, 0], [0, 33, 0]],
    }, {"axis_lanes": 16, "pair_lanes": 4}, "feature_a", 4)
    assert features == [11, 0, 22, 33]

    # Only the moved contact has a solved manifold here. Its cached row
    # certifies 0.5 s. The other rows get the 0.05 s shell.
    intervals = run_stage(work, recipe, "advance_limit", {
        "parent": [0, 1, 2, 3, 4], "local_active": [1] * 5, "local_sweeps": [1] * 5,
        "velocity": [[0, 0, 0]] + [[-1, 0, 0]] * 4, "inradius": [1] * 5,
        "normal": [[1, 0, 0]] * 4, "cached_contacts": [0, 1, 0],
    }, {"contact_distance": 0.01, "pair_lanes": 4}, "safe_interval", 4)
    assert all(math.isclose(got, want, abs_tol=1e-6)
               for got, want in zip(intervals, [0.05, 0.05, 0.5, 0.05]))

    # A solved interior row with a consumed surface shell can advance part
    # of the tick. A separating face on another axis can certify even more.
    partial = work / "partial"
    partial.mkdir()
    times = run_stage(partial, recipe, "advance_limit", {
        "parent": list(range(5)), "local_active": [1] * 5, "local_sweeps": [1] * 5,
        "inradius": [1] * 5, "velocity": [[0, 0, 0]] + [[-4, 0, 0]] * 4,
        "separation": [-0.1] * 4, "normal": [[1, 0, 0]] * 4,
        "position": [[0, 0, 0]] * 3 + [[0, 3, 0], [0, 0, 0]],
        "rotation": [[0, 0, 0, 1]] * 5, "box_half": [[1, 1, 1]] * 5,
        "face_count": [1, 0, 0, 1, 0], "local_normal": [[0, 1, 0]],
    }, {"contact_distance": 0.01, "pair_lanes": 4}, "safe_interval", 4)
    assert all(math.isclose(got, want, abs_tol=1e-6)
               for got, want in zip(times, [0.89 / 4, 0, 0.5, 0])), times

    # Preparation's restitution history always uses the current cache, even
    # when the component is restarting and its patch comes from tick start.
    history = {
        "work_counts": [1] + [0] * 15, "cached_deferred": [11, 22, 33],
        "local_reset": [0, 0, 1, 0, 1],
        "cached_count": [1], "cached_b": [2, 3, 4], "cached_patch_kind": [44, 22, 33],
    }
    assert run_stage(work, recipe, "prepare_contacts", history, {"pair_lanes": 4}, "deferred", 4) == [11, 0, 22, 33]
    assert run_stage(work, recipe, "prepare_contacts", history, {"pair_lanes": 4}, "patch_kind", 4) == [11, 44, 22, 0]

    # The moved contact persists. Wake the bodies that gain or lose contact.
    changed = run_stage(work, recipe, "wake_changes", {
        "local_active": [1] * 5, "cached_constraint_count": [1, 1, 1], "contact_count": [1, 1, 1, 0],
    }, {"lanes": 64}, "changed", 5)
    assert changed == [0, 0, 1, 0, 1]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="rigid-cached-pairs-") as work:
        check(Path(work), json.loads(Path(sys.argv[1]).read_text()))
