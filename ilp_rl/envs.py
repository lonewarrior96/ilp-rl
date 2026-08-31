"""Deterministic grid maze environments (MDP per Section 3.1 of the paper).

State: (x, y, has_key). Actions: up, down, left, right.
Reward: -1 per step, +10 on reaching the goal.
Cell types in layout strings:
    '#' wall        '.' free        'S' start       'G' goal
    'K' key         'D' door (needs key)
    'T' teleport-link start   't' teleport-link destination
Layouts are bordered by walls, so every in-grid neighbour is defined.
Coordinate convention: x = column, y = row; 'up' decreases y.
"""

from dataclasses import dataclass, field
import random

ACTIONS = ("up", "down", "left", "right")
DELTA = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


@dataclass(frozen=True)
class State:
    x: int
    y: int
    has_key: bool = False

    @property
    def pos(self):
        return (self.x, self.y)


@dataclass
class EnvFacts:
    """Static background knowledge the agent accumulates by observation."""
    walls: set = field(default_factory=set)
    doors: set = field(default_factory=set)
    keys: set = field(default_factory=set)
    links: dict = field(default_factory=dict)  # start pos -> dest pos
    width: int = 0
    height: int = 0
    goal: tuple | None = None


class GridMaze:
    """Deterministic grid world. Optionally stochastic (slip probability)."""

    def __init__(self, layout: str, name: str = "maze", max_steps: int = 250,
                 slip_prob: float = 0.0, seed: int = 0):
        self.name = name
        self.max_steps = max_steps
        self.slip_prob = slip_prob
        self.rng = random.Random(seed)

        rows = [r for r in layout.strip("\n").splitlines()]
        self.height = len(rows)
        self.width = max(len(r) for r in rows)
        self.walls, self.doors, self.keys, self.links = set(), set(), set(), {}
        self.start = self.goal = None
        link_start = link_dest = None
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                p = (x, y)
                if ch == "#":
                    self.walls.add(p)
                elif ch == "S":
                    self.start = p
                elif ch == "G":
                    self.goal = p
                elif ch == "K":
                    self.keys.add(p)
                elif ch == "D":
                    self.doors.add(p)
                elif ch == "T":
                    link_start = p
                elif ch == "t":
                    link_dest = p
        if link_start and link_dest:
            self.links[link_start] = link_dest
        assert self.start and self.goal, "layout needs S and G"
        self.steps = 0
        self.state = State(*self.start)

    # ------------------------------------------------------------------ api
    def reset(self) -> State:
        self.steps = 0
        self.state = State(*self.start)
        return self.state

    def true_transition(self, s: State, a: str) -> State:
        """Ground-truth deterministic transition function T(s, a)."""
        dx, dy = DELTA[a]
        tx, ty = s.x + dx, s.y + dy
        target = (tx, ty)
        if target in self.walls:
            return s                                  # blocked by wall
        if target in self.doors and not s.has_key:
            return s                                  # locked door
        if target in self.links:
            lx, ly = self.links[target]               # stepping on link start
            return State(lx, ly, s.has_key or (lx, ly) in self.keys)
        return State(tx, ty, s.has_key or target in self.keys)

    def step(self, a: str):
        if self.slip_prob > 0 and self.rng.random() < self.slip_prob:
            a = self.rng.choice(ACTIONS)              # StochasticGrid slip
        s2 = self.true_transition(self.state, a)
        self.state = s2
        self.steps += 1
        done = s2.pos == self.goal
        reward = 10.0 if done else -1.0
        truncated = self.steps >= self.max_steps
        return s2, reward, done, truncated

    # ------------------------------------------------- local observations
    def observe_local(self, s: State) -> dict:
        """Full observability of local geometry (Assumption 2):
        coordinates + wall/door/key/link status of the four adjacent cells."""
        obs = {}
        for a in ACTIONS:
            dx, dy = DELTA[a]
            p = (s.x + dx, s.y + dy)
            obs[a] = {
                "pos": p,
                "wall": p in self.walls,
                "door": p in self.doors,
                "key": p in self.keys,
                "link": self.links.get(p),
            }
        return obs


# --------------------------------------------------------------- layouts
MAZE_5x5 = """
#######
#S....#
#.###.#
#...#.#
###.#.#
#G....#
#######
"""

MAZE_10x10 = """
############
#S...#.....#
#.##.#.###.#
#.#..#...#.#
#.#.####.#.#
#.#....#.#.#
#.####.#.#.#
#....#.#.#.#
####.#.#.#.#
#....#...#.#
#.####.###G#
############
"""

# 15x15 with a teleport link: stepping on T transports the agent to t.
# The teleport is on the only route from S, so any goal-directed plan must
# traverse it (and hence the teleport rule must be learned).
MAZE_15x15 = """
#################
#S#.............#
#.#.#########.#.#
#.#.#.......#.#.#
#.#.#.#####.#.#.#
#T#.#.#...#.#.#.#
###.#.#.#.#.#.#.#
#...#.#.#.#.#.#.#
#.###.#.#.#.#.#.#
#.....#.#.#.#.#.#
#####.#.#.#.#.#.#
#.....#.#.#...#.#
#.#####.#.#####.#
#.#..t..#.......#
#.#############G#
#################
"""

# 10x10 KeyDoor: agent must pick up K (left region), open D, then reach G.
KEYDOOR = """
############
#S...#.....#
#.##.#.###.#
#..K.#.....#
#....#.##..#
#....D.....#
#....#.###.#
#.##.#...#.#
#....#.#.#.#
#....#.#...#
#....#.#..G#
############
"""

STOCHASTIC_GRID = MAZE_10x10  # same layout, slip_prob applied


def make_env(name: str, seed: int = 0) -> GridMaze:
    table = {
        "Maze5x5": (MAZE_5x5, 250, 0.0),
        "Maze10x10": (MAZE_10x10, 250, 0.0),
        "Maze15x15": (MAZE_15x15, 250, 0.0),
        "KeyDoor": (KEYDOOR, 300, 0.0),
        "StochasticGrid": (STOCHASTIC_GRID, 250, 0.15),
    }
    layout, max_steps, slip = table[name]
    return GridMaze(layout, name=name, max_steps=max_steps,
                    slip_prob=slip, seed=seed)
