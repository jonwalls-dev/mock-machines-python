# Changelog

## 0.5.0

- The package version now follows the Mock Machines release it is built from.
  0.5.0 is built from Mock Machines v0.5.0, the same code as 0.3.0; there are no
  functional changes.

## 0.3.0

- **Breaking:** the `mm` CLI now takes a command, and its flags are double-dash
  kebab-case. `mm --help` lists the commands and `mm <command> --help` shows
  each one's flags and examples. Old invocations fail with a message naming the
  replacement.

  | Before | Now |
  |---|---|
  | `mm -run 100 <scenario>` | `mm run <scenario> --turns 100` |
  | `mm <scenario>` (validate only) | `mm validate <scenario>` |
  | `mm -dump <scenario>` | `mm dump <scenario>` |
  | `mm -analyze <scenario>` | `mm analyze <scenario>` |
  | `mm -predictScalability <scenario>` | `mm predict <scenario>` |
  | `-seedCount`, `-noSeedFiles`, `-maxResidentBytes` | `--seed-count`, `--no-seed-files`, `--max-resident-bytes` |
  | `-eventLog`, `-decisionLog` | `--event-log`, `--decision-log` |
  | `-logLevel`, `-logFormat`, `-logFile` | `--log-level`, `--log-format`, `--log-file` |

  `--format`, `--out`, `--clock`, `--flush` and `--include-system-columns` keep
  their names, and flags may now go before or after the scenario path.
- New `duckdb` extra (`pip install "mock-machines[duckdb]"`): query `observe()`
  tables with SQL through DuckDB, without copying. See "Querying with DuckDB" in
  the README.
- The knapsack notebook no longer uses quantum computing:
  `examples/notebooks/knapsack_qiskit.ipynb` is replaced by
  `examples/notebooks/knapsack_optimisation.ipynb`, which compares a greedy
  heuristic with OR-Tools' knapsack solver, OR-Tools CP-SAT and SciPy's `milp`
  (HiGHS). No example needs Qiskit any more.
- New `AirportGates` example scenario (planes, gates and pilots, with docs in
  `examples/scenarios/AirportGates/docs/index.html`) and a notebook
  (`examples/notebooks/airport_maxsat.ipynb`) that turns each terminal into a
  weighted Max-SAT gate and crew assignment problem and solves it with PySAT's
  RC2 and OR-Tools CP-SAT.
- New `examples/langchain-copilot`: a LangChain/LangGraph agent, traced to
  LangSmith, that operates the public IT Service Desk scenario through the REST
  API.
- A machine is now seeded by count only when it declares `spawn:`. The
  `KnapsackShopping` and `OnlineShopping` examples declare it for their
  customers.
- New `optimization` extra with the optimisation notebooks' dependencies.
- `Simulation.observe("environment")` returns a scenario's environment as a
  `pyarrow` table, one row per cell with its layers and per-machine occupancy,
  and `observe("environment_edges")` a topology's edges. See "The environment"
  in the README.

## 0.2.2

- `Simulation.observe(...).to_pandas()` no longer fails with "Categorical
  categories must be unique" on machines with catalog fields: catalog columns now
  list every catalog entry, not only the ones the entities happen to use.
- New `KnapsackShopping` example scenario and a notebook
  (`examples/notebooks/knapsack_qiskit.ipynb`) that turns its warehouse order
  books into knapsack problems and solves them with Qiskit's QAOA, comparing it
  against an exact solver and OR-Tools.

## 0.2.1

First release on PyPI.

- Wheels for macOS x86_64 (Intel) and Windows x86_64, alongside Linux x86_64 /
  aarch64 and macOS arm64.
- The `mm` command now works: earlier wheels bundled a non-executable file in
  its place.
- macOS wheels declare their real minimum, macOS 12.
- Licensed as proprietary, free-to-use software (see `LICENSE`); previously
  mislabelled Apache-2.0.
- `examples/quickstart.py` and a self-contained `CliffWalkingRL` scenario under
  `examples/scenarios/`.

## 0.2.0

TestPyPI preview: in-process engine via cffi, zero-copy Arrow observations, and
the CliffWalking DQN notebook.
