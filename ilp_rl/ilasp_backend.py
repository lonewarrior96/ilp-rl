"""Generate real ILASP task files (.las) from collected examples.

The native Python learner in `hypothesis.py` implements the same semantics
(context-dependent positive examples with exclusions, shortest consistent
hypothesis). This module writes equivalent ILASP v4 task files so the
learning task can be verified with the actual ILASP system on Linux/macOS:

    ILASP --version=4 task.las

If an `ILASP` binary is on PATH, `run_ilasp()` will invoke it directly.
"""

import shutil
import subprocess
from .envs import ACTIONS, DELTA
from .hypothesis import Example, thaw_obs

MODE_DECLARATIONS = """\
% ---- language bias (Section 3.3) ----
#modeh(state_after(var(cell))).
#modeb(1, adjacent(const(action), var(cell), var(cell)), (positive)).
#modeb(1, state_before(var(cell)), (positive)).
#modeb(1, action(const(action)), (positive)).
#modeb(1, wall(var(cell))).
#modeb(1, door(var(cell))).
#modeb(1, has_key).
#modeb(1, link(var(cell), var(cell)), (positive)).
#constant(action, up). #constant(action, down).
#constant(action, left). #constant(action, right).
#maxv(3).
"""


def _cell(p):
    # layouts are wall-bordered, so observed coordinates are non-negative
    return f"c{p[0]}_{p[1]}"


def example_to_las(i: int, ex: Example) -> str:
    """One context-dependent positive example:
    inclusion = actual next cell, exclusions = the other adjacent cells and
    staying put (whichever is not the actual outcome)."""
    obs = thaw_obs(ex.obs)
    actual = _cell(ex.next_state.pos)
    candidates = {_cell(d["pos"]) for d in obs.values()}
    candidates.add(_cell(ex.state.pos))
    for d in obs.values():
        if d["link"]:
            candidates.add(_cell(d["link"]))
    exclusions = sorted(candidates - {actual})

    ctx = [f"state_before({_cell(ex.state.pos)})", f"action({ex.action})"]
    for a in ACTIONS:
        d = obs[a]
        ctx.append(f"adjacent({a},{_cell(ex.state.pos)},{_cell(d['pos'])})")
        if d["wall"]:
            ctx.append(f"wall({_cell(d['pos'])})")
        if d["door"]:
            ctx.append(f"door({_cell(d['pos'])})")
        if d["key"]:
            ctx.append(f"key({_cell(d['pos'])})")
        if d["link"]:
            ctx.append(f"link({_cell(d['pos'])},{_cell(d['link'])})")
    if ex.state.has_key:
        ctx.append("has_key")

    inc = f"state_after({actual})"
    exc = ", ".join(f"state_after({e})" for e in exclusions)
    ctx_str = ".\n    ".join(ctx) + "."
    return (f"#pos(ex{i}, {{{inc}}}, {{{exc}}}, {{\n    {ctx_str}\n}}).")


def write_task(examples: list[Example], path: str) -> str:
    parts = [MODE_DECLARATIONS]
    parts += [example_to_las(i, ex) for i, ex in enumerate(examples)]
    text = "\n\n".join(parts)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def run_ilasp(task_path: str, timeout: int = 900) -> str | None:
    """Invoke the real ILASP binary if available (Linux/macOS/WSL)."""
    exe = shutil.which("ILASP")
    if exe is None:
        return None
    out = subprocess.run([exe, "--version=4", task_path],
                         capture_output=True, text=True, timeout=timeout)
    return out.stdout
