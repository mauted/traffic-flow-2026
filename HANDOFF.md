# Handoff: Real Road Network Simulation Overhaul

**Project path:** `/Users/MauricioTedeschi/Documents/Codes/projects/2026/traffic-flow-2026`  
**Remote (2026 overhaul):** https://github.com/mauted/traffic-flow-2026  
**Upstream (original CS 4100 project, leave untouched):** https://github.com/mauted/traffic-flow-optimization  
**Origin:** CS 4100 (AI) Final Project, Fall 2024 (Mauricio Tedeschi & Luisa Li)  
**2026 goal:** Turn this into a system where a user can type **any city name**, have the app fetch/process that city’s real road network, and run traffic simulation / control experiments on it. A full overhaul is expected and acceptable.

> Note: GitHub does not allow forking your own repo into the same account. This repo is a **derived overhaul repo** created from the original, with `upstream` pointing at the class project.

---

## Mission for the next agent

Implement (or scaffold toward) an API that can:

1. Accept a **city name string** (e.g. `"Boston, Massachusetts"`, `"Lisbon, Portugal"`) and resolve it to a real OpenStreetMap drive network.
2. Process that network into an internal `RoadNetwork` (simplify, project, derive capacities / free-flow times, identify signalizable intersections).
3. Run a traffic simulation on that network (cars, capacities, signalized intersections).
4. Expose a stable interface for RL / control (reset, step, observe, reward).
5. Keep a small synthetic backend for fast local debugging / CI without network access.

### North-star UX

```python
from traffic_flow.api import load_city, build_simulator, make_env

network = load_city("Cambridge, Massachusetts, USA")
sim = build_simulator(network, num_vehicles=200, seed=24)
env = make_env(sim)
```

Or CLI-shaped:

```bash
uv run traffic-flow simulate --city "Austin, Texas, USA" --vehicles 200 --steps 500
```

The city-name path is the **primary** product surface. Bbox / GraphML / place polygons are secondary escape hatches for power users when a city extract is too large.

Do **not** treat the current codebase as sacred. Prefer a clean redesign with a thin compatibility layer if needed. Preserve ideas and results from the class project; rewrite structure freely.

---

## Current system (what exists today)

### Architecture snapshot

| Layer | File(s) | Role |
|-------|---------|------|
| Synthetic graph | `graph.py` | Random spanning-tree networks; DFS paths |
| Discrete sim | `simulation.py` | Roads, cars (`LightningMcQueen`), traffic lights, tick loop, matplotlib draw |
| Gym env | `environment.py` | Thin `gym.Env` wrapper around `Simulation` |
| Learning | `learning.py` | Tabular Q-learning + control baseline |
| Utils / viz | `util.py` | GIF helpers, partitions, JSON key sanitization |
| Analysis | `analysis.ipynb`, `results/` | Post-hoc plots from CSV / hardcoded lists |
| Paper | `CS_4100_Final_Project_Paper.pdf` | Original writeup |

There is **no package layout**, **no dependency lockfile**, **no real-map loader**, and **no public simulation API** beyond scripts.

### How the sim works (important constraints)

- Graph is **synthetic**: `Graph(num_nodes, num_edges)` → spanning tree + extra edges.
- Each graph `Node` is wrapped as a `Road` with random `capacity` and travel `time`.
- Cars are assigned random DFS paths between roads.
- Each node has a `TrafficLight` with partitioned edge groups and timed schedules.
- Congestion reward ≈ cars blocked by full capacity / inactive edges.
- Observations are coarse: per-agent `(incoming, outgoing)` counts.
- Learning is **tabular Q** over combinatorial light schedules (`adjacent_increments` + Cartesian product).

### Default experiment scale (`learning.py`)

```text
NUM_NODES = 10
NUM_EDGES = 20
NUM_PATHS = 180   # cars
TOTAL_TIME = 200
NUM_EPISODES = 50
```

This is CPU-only Python. No neural nets, no GPU path. Visualization (`sim.draw` → PNGs → GIF) is often the expensive part when enabled.

### Known technical debt

- Uses legacy `gym` (not `gymnasium`).
- Flat module imports; hard to reuse as a library.
- Graph model conflates “intersection topology” with “road segments” in a non-OSM way.
- Tabular Q will not survive real city graphs (state/action explosion).
- `learning.py` `__main__` currently calls `control()`, not `learning()`.
- README is essentially empty (title + course line only).
- No `pyproject.toml` / `requirements.txt` in-repo for reproducible installs.

---

## Why a real-network API likely needs an overhaul

Real physical networks (OSM) have:

- Geo-referenced nodes / ways, one-way streets, lanes, speed limits, turn restrictions.
- Intersections that are not 1:1 with the current `Node`↔`Road` correspondence.
- Scales of hundreds–thousands of edges for even a small neighborhood.
- Signal control that is phase/movement based, not a random edge partition.

The current stack assumes tiny random graphs + tabular Q. Bolting OSM onto `graph.py` without redesigning the domain model will produce a brittle mess. Prefer:

1. New domain model + network loader API.
2. Pluggable simulation backend (custom discrete first, SUMO later optional).
3. New RL interface (Gymnasium + vector observations / deep RL when needed).
4. Keep old scripts under `legacy/` or leave them as reference.

---

## Recommended target architecture

```text
traffic_flow/                 # installable package
  networks/
    base.py                   # NetworkProtocol / RoadNetwork dataclass
    synthetic.py              # current random-graph backend (debug)
    osm.py                    # osmnx / OSM extract loader
  sim/
    base.py                   # Simulator protocol: reset/step/observe
    discrete.py               # redesigned discrete-time sim (MVP)
    # sumo.py                 # optional later
  control/
    env.py                    # gymnasium.Env adapter
    policies/                 # baselines, later DQN/PPO
  api.py                      # stable public facade for scripts/notebooks
examples/
  simulate_osm_neighborhood.py
  train_small_synthetic.py
legacy/                       # optional: move current flat modules here
```

### Suggested public API shape (MVP)

City name is the default entrypoint:

```python
from traffic_flow.api import load_city, build_simulator, make_env

network = load_city(
    "Boston, Massachusetts, USA",
    network_type="drive",
    simplify=True,
    # Progressive scale controls — required for real cities:
    mode="auto",          # auto | full | downtown | sample
    max_nodes=2_000,      # soft/hard cap before refusing or downsampling
    cache=True,           # cache GraphML under .cache/networks/
)

print(network.meta)  # city, node/edge counts, CRS, bbox, source timestamp

sim = build_simulator(
    network,
    backend="discrete",
    num_vehicles=200,
    seed=24,
)

env = make_env(sim, time_ratio=1)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)
```

Also support explicit fallbacks:

```python
load_city("Lisbon, Portugal")                 # primary
load_network(source="bbox", bbox=(...))       # secondary
load_network(source="graphml", path="...")    # offline / cached
load_network(source="synthetic", ...)         # CI / unit tests
```

Design principles:

- **City-name → network processing is the core feature.**
- **Network loading is separate from simulation.**
- **Simulation is separate from learning.**
- Synthetic and OSM networks implement the same `RoadNetwork` interface.
- Coordinates / edge lengths / free-flow times come from real geometry when available.
- Fail loudly with actionable errors if a city is ambiguous, unresolvable, or too large for the selected mode/backend.

### City-scale reality check (must design for this)

A full drive network for a major city can be **tens/hundreds of thousands of edges**. The API must not pretend every city fits in the old 10-node Q-learning setup.

Recommended processing pipeline for `load_city(name)`:

1. **Geocode / resolve place** via `osmnx` (`ox.geocode_to_gdf` / `graph_from_place`).
2. **Download drive graph** (`network_type="drive"`).
3. **Simplify + consolidate** intersections (`simplify_graph`, `consolidate_intersections` where appropriate).
4. **Project** to a local CRS; compute edge `length_m`, `speed_mps`, heuristic `capacity`.
5. **Cache** the processed GraphML/parquet under `.cache/networks/<slug>/` so repeat runs are offline-fast.
6. **Scale policy** (`mode`):
   - `auto` (default): if graph exceeds `max_nodes`, automatically fall back to a downtown/central bbox or largest connected subgraph sample, and report what was done in `network.meta`.
   - `full`: attempt whole-city graph; may require home lab and a non-tabular backend.
   - `downtown`: clip to a central radius/bbox around the city center.
   - `sample`: deterministic subgraph sample for prototyping.
7. **Return** a normalized `RoadNetwork` plus metadata (`city`, `query`, `node_count`, `edge_count`, `bbox`, `mode_used`, `cached`).

Never silently return a tiny random graph when the user asked for a city. If OSM fetch fails, raise a clear error.

---

## Implementation plan (ordered)

### Phase 0 — Project hygiene (half day)

1. Add `pyproject.toml` with modern deps (`numpy`, `networkx`, `matplotlib`, `gymnasium`, `osmnx`, `shapely`, `geopandas` as needed).
2. Create package layout; move or re-export legacy modules under `legacy/`.
3. Write a real README pointing to this handoff and the new API.
4. Add a tiny smoke test that loads synthetic network + runs N ticks.

### Phase 1 — Network abstraction + city loader (core)

Define a frozen / dataclass network model, e.g.:

- `nodes`: id, x, y (lon/lat or projected)
- `edges`: u, v, length_m, free_flow_speed_mps, lanes, capacity, is_signalized
- `intersections`: which node ids are controlled; optional turn movements later
- `meta`: original city query, mode used, counts, bbox, cache path

Implement:

- `load_city(city_name: str, **scale_options) -> RoadNetwork`  ← **primary API**
- `SyntheticNetwork.from_params(num_nodes, num_edges, seed=...)`
- `OSMNetwork.from_place(...)` / `from_bbox(...)` / `from_graphml(...)` via `osmnx`
- Disk cache keyed by normalized city slug + options

First demos can use `mode="downtown"` or a tight `max_nodes`, but the **user-facing contract** is still “pass any city name.” Document that large cities may auto-downsample unless `mode="full"` on a capable machine.

### Phase 2 — Discrete simulator rewrite (MVP real-network sim)

Rewrite the tick model to operate on the new network:

- Vehicles follow shortest paths or OD demand on real edges.
- Travel time derived from length/speed (not only random ints).
- Capacity from lanes or heuristic.
- Signals only at selected intersections (subset of degree ≥ 3 nodes).

Keep the API small: `reset()`, `step(actions | None)`, `observe()`, `metrics()`.

Do **not** require tabular Q to work on OSM in this phase. Success looks like:

```bash
uv run traffic-flow simulate --city "Providence, Rhode Island, USA" --steps 300
```

…printing network stats and running a fixed/random-signal sim on the processed city graph.

### Phase 3 — Control / RL API

- Wrap simulator in `gymnasium.Env`.
- Observation: vector (queue lengths, local densities) — not nested dicts of tuples keyed for tabular Q.
- Action: per-intersection phase choice or green-time vector with strong constraints.
- Baseline: fixed-time and random; only then deep RL.

Tabular Q from the class project can remain as a **legacy demo on synthetic tiny graphs only**.

### Phase 4 — Optional SUMO backend

If fidelity becomes the bottleneck (lanes, turns, detectors), add a SUMO backend behind the same `Simulator` protocol. Do this only after the OSM → discrete MVP works.

### Phase 5 — Scale & home lab

- MacBook: synthetic + tiny OSM extracts, API design, unit tests.
- Home lab: larger extracts, multi-seed training, deep RL, overnight jobs.
- Current tabular training does **not** need a GPU. GPU matters after neural policies.

---

## Concrete first PR for the next agent

Ship a minimal vertical slice:

1. Package + `pyproject.toml`.
2. `RoadNetwork` + synthetic + OSM loaders + **disk cache**.
3. Public API centered on `load_city(city_name)` / `build_simulator(...)`.
4. Example + CLI: pass a city string, process the network, run 200–500 ticks with random/fixed lights, print congestion / vehicles remaining, optionally save a simple geo plot.
5. Update README with install + `simulate --city "..."` examples for at least two different cities.
6. Leave old class-project scripts runnable under `legacy/` or untouched at repo root until migration is complete.

Success criteria:

- `uv run` / `pip install -e .` works.
- `load_city("Some City, Region, Country")` works for arbitrary resolvable places (not a hardcoded map).
- Large cities either run in `downtown`/`auto` mode or fail with a clear “too large / use home lab / raise max_nodes” message — never hang silently.
- Synthetic path still works for CI / offline smoke tests (OSM needs network access on first fetch; cache afterward).

---

## MacBook vs home lab (decision guide)

| Work | Where |
|------|--------|
| API design, unit tests, synthetic graphs, tiny OSM (≤ ~100 nodes) | MacBook |
| GIF / heavy matplotlib animation loops | Prefer off, or home lab |
| City-scale OSM, long RL training, many seeds | Home lab |
| Deep RL with neural nets | Home lab (GPU if available) |

Do not block the overhaul on home-lab access. Build the API so training jobs are scriptable remotely later.

---

## What to preserve from the class project

- Core idea: optimize signal schedules to reduce congestion.
- Metrics: congestion events, vehicles remaining over time.
- Results artifacts in `results/` and the PDF paper as historical context.
- Visualization concept (graph colored by occupancy) — reimplement on geo layouts later.

## What to discard or demote

- Random spanning-tree graphs as the primary network source.
- Tabular Q as the primary learning method for real maps.
- Flat script-only layout.
- Legacy `gym` dependency for new code.

---

## Suggested libraries

- **Network import:** `osmnx`, `networkx`
- **Geo:** `shapely`, `geopandas` (as required by osmnx stack)
- **Env API:** `gymnasium`
- **Later RL:** `stable-baselines3` or clean custom PyTorch PPO/DQN
- **Later fidelity:** SUMO + `traci` / `sumolib`

---

## Open product decisions (ask user if unclear)

1. Default `mode` for huge cities: always prefer `auto` downtown clip vs require explicit `full`.
2. **Backend priority:** custom discrete MVP first (recommended) vs jump straight to SUMO.
3. **Repo strategy:** already decided — work in `mauted/traffic-flow-2026`; keep `mauted/traffic-flow-optimization` as the untouched class-project upstream.
4. Whether website (`mtedeschi.xyz`) should showcase a GIF/demo once city-name simulation works.
5. Whether “city” should also accept neighborhoods / landmarks (`"Fenway, Boston"`) — recommended yes, since `osmnx` place queries already support that.

---

## Quick commands (current legacy)

There is no formal install. Historically this was a notebook + scripts project. After overhaul, prefer:

```bash
cd /Users/MauricioTedeschi/Documents/Codes/projects/2026/traffic-flow-optimization
# after pyproject exists:
uv sync
uv run python examples/simulate_osm_neighborhood.py
```

Legacy entrypoints (today):

```bash
python learning.py          # currently runs control()
# learning() and control() are defined in learning.py
```

---

## Status at handoff time

- Derived overhaul repo created as `mauted/traffic-flow-2026` from the original class project.
- Local path: `/Users/MauricioTedeschi/Documents/Codes/projects/2026/traffic-flow-2026`
- Remotes: `origin` → `traffic-flow-2026`, `upstream` → `traffic-flow-optimization` (do not push overhaul work to upstream).
- No real-network implementation started yet beyond this handoff.
- User explicitly expects a possible **complete overhaul** to support real physical road networks via a proper city-name API.
- Parent handoff notes also live in `/Users/MauricioTedeschi/Documents/Codes/projects/2026/README.md`.

**Next agent: start at Phase 0 → Phase 1 → Phase 2 vertical slice, with `load_city(city_name)` as the flagship API. Do not spend time polishing tabular Q on synthetic graphs unless needed as a regression baseline.**
