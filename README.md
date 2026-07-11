# traffic-flow-2026

2026 overhaul of [traffic-flow-optimization](https://github.com/mauted/traffic-flow-optimization) (CS 4100 AI final project, Fall 2024).

Goal: pass **any city name**, process that city’s real OSM road network, and simulate traffic on it.

**Start here for the next agent:** [HANDOFF.md](./HANDOFF.md)

Target UX:

```python
network = load_city("Boston, Massachusetts, USA")
sim = build_simulator(network)
```

## Remotes

- `origin` → https://github.com/mauted/traffic-flow-2026 (this overhaul)
- `upstream` → https://github.com/mauted/traffic-flow-optimization (original class project; leave untouched)
