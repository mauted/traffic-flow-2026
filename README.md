# traffic-flow-2026

`traffic-flow-2026` is the 2026 overhaul of
[`traffic-flow-optimization`](https://github.com/mauted/traffic-flow-optimization),
the original CS 4100 final project. The new goal is to accept a real place
query, fetch a real road network, normalize it into a reusable package API, and
run traffic simulation/control experiments on top of it.

All implementation lives under `src/traffic_flow/`.

![Boston full-city traffic simulation heatmap](docs/assets/boston_full.gif)

Full Boston proper drive network (`~11.5k` nodes, `~26k` edges) with a dense
vehicle load. Edges are colored green → red by congestion.

## Status

The package includes:

- installable layout via `pyproject.toml`
- `RoadNetwork` abstraction with synthetic and cached OSM loaders
- queue-based discrete simulator
- Gymnasium control env with vector observations
- baseline policies (fixed-time, random) and PPO training hook
- geo visualization, PNG snapshots, and GIF export

## Install

```bash
uv sync
```

Optional RL stack for PPO training:

```bash
uv sync --extra rl
```

## Quick Start

```python
from traffic_flow.api import build_simulator, load_city, make_env

network = load_city(
    "Cambridge, Massachusetts, USA",
    mode="auto",
    max_nodes=2_000,
)

simulator = build_simulator(
    network,
    num_vehicles=200,
    seed=24,
    max_steps=300,
)

env = make_env(simulator)
observation, info = env.reset()
action = env.action_space.sample()
observation, reward, terminated, truncated, info = env.step(action)
```

Baseline and learned control:

```python
from traffic_flow.api import (
    evaluate_policy,
    make_fixed_time_policy,
    make_learned_policy,
    train_ppo,
)

fixed_policy = make_fixed_time_policy(env, hold_steps=5)
summary = evaluate_policy(env, fixed_policy, episodes=5)

model = train_ppo(env, total_timesteps=5_000, seed=24)
learned_policy = make_learned_policy(model)
learned_summary = evaluate_policy(env, learned_policy, episodes=5)
```

## CLI

Simulation:

```bash
uv run traffic-flow simulate --synthetic --vehicles 80 --steps 150
uv run traffic-flow simulate --city "Providence, Rhode Island, USA" --plot outputs/providence.png
uv run traffic-flow simulate --synthetic --gif outputs/synthetic.gif --frame-stride 3
```

Baseline control:

```bash
uv run traffic-flow control --synthetic --policy fixed --episodes 3 --steps 120
uv run traffic-flow control --city "Providence, Rhode Island, USA" --policy random
```

PPO training:

```bash
uv sync --extra rl
uv run traffic-flow train --synthetic --timesteps 5000 --save outputs/ppo_model.zip
```

Examples:

```bash
uv run python examples/run_control_baseline.py
uv run python examples/simulate_osm_neighborhood.py
uv run python examples/train_small_synthetic.py
uv run python examples/train_ppo_synthetic.py
```

## Development

```bash
uv run pytest
```

Optional RL tests:

```bash
uv sync --extra dev --extra rl
uv run pytest
```

Project context and roadmap: [`HANDOFF.md`](./HANDOFF.md)

## Remotes

- `origin` -> https://github.com/mauted/traffic-flow-2026
- `upstream` -> https://github.com/mauted/traffic-flow-optimization
