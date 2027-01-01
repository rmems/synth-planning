# synth-planning

Minimize `sum(weights[i] * x[i]^2)` over continuous, nonnegative allocations
that sum to demand and respect every cap. The solver follows the
[Factory allocation reference](https://github.com/rmems/synthetic-factory/blob/94f7a20a1a437fe615a89a53b3aed39b3e8902cc/pipelines/energy_task.py).
It fills zero-weight resources in index order, then splits remaining demand
in inverse proportion to positive weights, fixing saturated resources and repeating.

## Offline run

Use stable Rust with rustfmt and Clippy. On a connected machine, prime the
Cargo cache once with `cargo fetch --locked`. With that cache and a clean
checkout, run the following offline using two fresh output directories.

```sh
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline
mkdir -p target
cargo run --locked --offline -- generate target/first 42
cargo run --locked --offline -- generate target/replay 42
cargo run --locked --offline -- check target/first/problem.json '[6,4]'
cargo run --locked --offline -- check target/first/problem.json '[5,5]'
cargo run --locked --offline -- check target/first/problem.json '[8,2]'
cargo run --locked --offline -- generate-replan target/replan-one 42
cargo run --locked --offline -- generate-replan target/replan-two 42
cargo run --locked --offline -- check-replan target/replan-one/feasible/initial.json target/replan-one/feasible/request.json target/replan-one/feasible/answer.json
cargo run --locked --offline -- check-replan target/replan-one/impossible/initial.json target/replan-one/impossible/request.json target/replan-one/impossible/answer.json
```

The first check returns cost 100 and optimal true. The second returns 125
and false. The last intentionally exits unsuccessfully with capacity exceeded
and no score, even though the unconstrained cost would be 80. The replan checks
accept both paired answers; compare the `SHA256SUMS` files from the two replan
runs for deterministic replay.

Share only `problem.json`. Keep `answer.json` and `SHA256SUMS` with the verifier.
Both JSON files record the version and unsigned 64-bit seed. This pilot uses
one fixture with resource order reversed for odd seeds. The answer binds to
the public file by SHA-256. Compare the two SHA256SUMS files for replay.
Digests cover compact UTF-8 JSON in declaration order without a trailing
newline. No paths or timestamps enter the output.

Problem inputs are unsigned 32-bit integers. The checker reads only the public
file and a JSON array of finite numbers. It validates dimensions, capacity,
nonnegativity and demand before scoring. Caps are strict. Demand tolerance
is max(1e-9, demand × 1e-14). Optimality requires cost within
1e-9 × max(1, minimum cost) of the recomputed minimum.

The CLI checks each original decimal token against zero and its cap before
converting it to floating point. Demand and cost calculations use floating
point. Generated files use exclusive creation in a fresh directory. An
interrupted run can leave partial files and needs a different destination.

## Replanning after a capacity loss

`generate-replan NEW_DIR SEED` writes paired cases under a fresh output
directory: `feasible/` keeps a feasible alternative after a dated capacity
loss, and `impossible/` cannot meet the remaining demand. Both cases share
byte-identical `initial.json` observations. Odd seeds reverse resource order.

Each case directory contains three files and their digests:

- `initial.json` is the initial observation only: version `replan-v1`, seed and
  dated days, each with demand, weights and caps. Future capacity events and
  completed allocations are absent from it.
- `request.json` is the post-event replan request. `initial_sha256` binds it to
  the initial observation. `event` names the day, resource index and new cap;
  the capacity loss applies to that resource from the event day onward and
  must not increase capacity. `locked` holds the completed allocations for
  every day before the event day.
- `answer.json` echoes the locked prefix unchanged and either declares
  `verdict` `planned` with `suffix` allocations for each post-event day, or
  declares `impossible` without suffix allocations.

Share only `initial.json` with the planner before the event. Reveal
`request.json` after the event, and keep `answer.json` and `SHA256SUMS` with the
verifier.

`check-replan INITIAL_JSON REQUEST_JSON CANDIDATE_JSON` verifies the version,
seed and initial digest, rejects any candidate that changes a locked completed
allocation, and then checks every post-event day independently using the
effective caps. A planned answer scores each suffix day's feasibility and
optimality, reporting the maximum relative optimality gap. An impossible
answer is justified only when at least one suffix day's effective capacity
cannot meet its demand. The report prints `accepted`, `feasible`,
`optimality_gap`, `impossible_justified` and per-day `suffixes` entries with
`allocatable`, `feasible`, `cost`, `optimal_cost`, `gap`, and `optimal`.
Structural violations reject the answer without a report. A scored answer
exits unsuccessfully when `accepted` is false. Optimality uses the same
tolerance as the allocation checker; the relative gap is
`max(0, cost - optimal_cost) / max(1, optimal_cost)`.
