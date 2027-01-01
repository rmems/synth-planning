# synth-planning

Minimize `sum(weights[i] * x[i]^2)` over continuous, nonnegative allocations
that sum to demand and respect every cap. The solver follows the
[Factory allocation reference](https://github.com/rmems/synthetic-factory/blob/94f7a20a1a437fe615a89a53b3aed39b3e8902cc/pipelines/energy_task.py).
It fills zero-weight resources in index order, then splits remaining demand
in inverse proportion to positive weights, fixing saturated resources and repeating.

## Offline run

Use stable Rust with rustfmt and Clippy. On a connected machine, prime the
Cargo cache once with `cargo fetch --locked`. With that cache and a clean
checkout, run the following offline in PowerShell or a POSIX shell. Use the
default Cargo target directory so the build creates `target`, and make sure
`target/first` and `target/replay` do not already exist.

```sh
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline
cargo run --locked --offline -- generate target/first 42
cargo run --locked --offline -- generate target/replay 42
cargo run --locked --offline -- check target/first/problem.json '[6,4]'
cargo run --locked --offline -- check target/first/problem.json '[5,5]'
cargo run --locked --offline -- check target/first/problem.json '[8,2]'
```

The first check returns cost 100 and optimal true. The second returns 125
and false. The last intentionally exits unsuccessfully with capacity exceeded
and no score, even though the unconstrained cost would be 80.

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
