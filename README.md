# traffic-flow-optimization

CS 4100 (AI) Final Project, Fall 2024  
Mauricio Tedeschi & Luisa Li

## 2026 revisit

This repo is being overhauled so you can pass **any city name**, process that city’s real OSM road network, and simulate traffic on it.

**Start here for the next agent:** [HANDOFF.md](./HANDOFF.md)

Target UX:

```python
network = load_city("Boston, Massachusetts, USA")
sim = build_simulator(network)
```
