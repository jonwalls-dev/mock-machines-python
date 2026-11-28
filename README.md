# mockmachines

Drive the [Mock Machines](https://app.mockmachines.dev) simulation engine from
Python — the fastest, simplest bridge between Python and the engine. The engine
runs **in-process** as a CGo shared library loaded via cffi (no network, no
subprocess), and entity state crosses into Python **zero-copy** through the Apache
Arrow C Data Interface.

This package is intentionally minimal. It is *not* a reinforcement-learning
framework: it loads a scenario, seeds episodes, steps the simulation (optionally
with a targeted action), and hands back entity state as `pyarrow` tables. You
build the observation vector, reward, action policy, and training loop yourself —
see the worked [CliffWalking DQN notebook](https://github.com/jonwalls-dev/mock-machines-python/tree/main/examples/notebooks).

## Install

Clone this repository for the examples, then install the package into a
[uv](https://docs.astral.sh/uv/) project:

```bash
git clone https://github.com/jonwalls-dev/mock-machines-python.git
cd mock-machines-python
uv init --bare          # creates a pyproject.toml for your environment
uv add mock-machines
```

Prebuilt wheels ship the engine shared library and the `mm` CLI binary, so **no
Go toolchain or C compiler is needed**. Wheels are published for Linux (x86_64,
aarch64), macOS 13+ (arm64, x86_64), and Windows (x86_64), and one wheel serves
every Python ≥ 3.10.

The distribution is named **`mock-machines`**; the import name is **`mockmachines`**:

```python
import mockmachines as mm
```

## Quick start

The [examples](https://github.com/jonwalls-dev/mock-machines-python/tree/main/examples)
ship a `CliffWalkingRL` scenario — a walker on a 4×12 grid with a cliff and a goal:

```python
import mockmachines as mm

sim = mm.load("examples/scenarios/CliffWalkingRL")  # a scenario directory, .yaml file, or YAML text
sim.reset()                                   # seed a fresh episode (1 walker)
sim.step(target="Walker", event="move_north")  # one targeted event = one turn
table = sim.observe("Walker")                 # pyarrow.Table of the walker's state
print(table)
```

Run the complete version with `uv run python examples/quickstart.py`.

The [CliffWalking DQN notebook](https://github.com/jonwalls-dev/mock-machines-python/tree/main/examples/notebooks)
trains a neural-network policy against the same scenario. Add its dependencies and
open it:

```bash
uv add jupyter torch tensorboard
uv run jupyter lab examples/notebooks/cliffwalking_dqn.ipynb
```

## Querying with DuckDB

`observe()` returns `pyarrow` tables, so [DuckDB](https://duckdb.org/docs/api/python/overview)
can query them with SQL directly, without copying. DuckDB is optional; install it
with the `duckdb` extra:

```bash
uv add "mock-machines[duckdb]"
```

```python
import duckdb
import mockmachines as mm

sim = mm.load("examples/scenarios/CliffWalkingRL")
cells = sim.observe("GridCell")  # pyarrow.Table

# DuckDB reads the local `cells` table by name.
print(duckdb.sql("SELECT kind, count(*) AS cells FROM cells GROUP BY kind ORDER BY kind"))

# Or keep a snapshot in a DuckDB database file.
with duckdb.connect("snapshot.duckdb") as con:
    con.sql("CREATE OR REPLACE TABLE grid_cell AS SELECT * FROM cells")
```

### The environment

A scenario with an `environment:` block (a grid or a topology) also has an
environment table: `observe("environment")` returns it, one row per cell, with
the same columns as the `environment` table of an `mm run` dataset:

- the cell's key: `row` and `col` on a grid; `node`, `x` and `y` on a topology;
- one column per environment layer, in declaration order;
- one `occupants_<machine>` column per machine with a tracked location, counting
  its entities on the cell.

On a topology, `observe("environment_edges")` returns its edges: `from`, `to`,
then one column per edge attribute. No machine can be named `environment` or
`environment_edges`, so these names never hide a machine. Observing a table the
scenario does not have (no `environment:` block, or edges on a grid) raises
`mockmachines.MockMachinesError`.

```python
sim = mm.load("path/to/PacManGrid")  # a maze on a 10 x 11 grid
sim.step(3)
env = sim.observe("environment")     # pyarrow.Table, 110 rows

print(duckdb.sql("SELECT count(*) AS walls FROM env WHERE wall = 1"))
print(duckdb.sql("SELECT row, col FROM env WHERE occupants_pacman > 0"))
```

To export a whole run to a `.duckdb` file instead, use the `mm` CLI below: every
`mm run` leaves one. That file is in DuckDB 2.0's storage format, so opening it
needs the `duckdb` package 2.0 or later (Python 3.11 or newer).

## The `mm` CLI

The wheel also installs `mm`, the engine's command-line runner, for batch runs
that export their data to disk. The examples ship two scenarios that run on their
own, without any Python driving them:

```bash
# A bank branch: customers queue, get served by tellers, and leave feedback.
# The run leaves results/run/experiments/<id>/ServiceQueue.duckdb
uv run mm run examples/scenarios/ServiceQueue/ServiceQueue.yaml --turns 100 --out results/

# Its tables as CSV files (or --format parquet / jsonl)
uv run mm export results/run/experiments/<id> --format csv --out results/csv

# An online store: orders, line items, shipments and returns
uv run mm run examples/scenarios/OnlineShopping/OnlineShopping.yaml --turns 100 --out results/

uv run mm --help
```

Each run writes one file, `<scenario>.duckdb` (e.g. `ServiceQueue.duckdb`), to
`results/run/experiments/<id>/`:
a table per machine, the environment, the event log (`event_log`) and any
snapshot tables. `mm export` is how to get them as CSV, Parquet, JSON Lines or
Arrow files.

## More examples

| Example | What it shows |
|---|---|
| [`notebooks/cliffwalking_dqn.ipynb`](https://github.com/jonwalls-dev/mock-machines-python/blob/main/examples/notebooks/cliffwalking_dqn.ipynb) | Train a DQN policy against the `CliffWalkingRL` scenario (PyTorch). |
| [`notebooks/knapsack_optimisation.ipynb`](https://github.com/jonwalls-dev/mock-machines-python/blob/main/examples/notebooks/knapsack_optimisation.ipynb) | `KnapsackShopping` as a knapsack problem generator: a greedy heuristic against OR-Tools, CP-SAT and SciPy/HiGHS. |
| [`notebooks/airport_maxsat.ipynb`](https://github.com/jonwalls-dev/mock-machines-python/blob/main/examples/notebooks/airport_maxsat.ipynb) | `AirportGates` as weighted Max-SAT gate and crew assignment problems, solved with PySAT's RC2 and OR-Tools CP-SAT. |
| [`langchain-copilot/`](https://github.com/jonwalls-dev/mock-machines-python/tree/main/examples/langchain-copilot) | A LangChain/LangGraph agent, traced to LangSmith, that operates the public IT Service Desk scenario through the REST API. It has its own `pyproject.toml` and README. |

Each notebook's first cell lists the packages it needs; `uv add "mock-machines[optimization]"`
installs everything the two optimisation notebooks use.

## License

`mock-machines` is proprietary software, free to install and use (including
commercially) under the terms in
[`LICENSE`](https://github.com/jonwalls-dev/mock-machines-python/blob/main/LICENSE).
The bundled engine binaries may not be reverse engineered, modified, or
redistributed outside the published wheels.

Questions and bug reports:
[github.com/jonwalls-dev/mock-machines-python/issues](https://github.com/jonwalls-dev/mock-machines-python/issues).
