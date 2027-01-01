# synth-planning

Rust-first generator and benchmark for constraint-aware planning, resource allocation, and replanning tasks with independent feasibility and optimality checks.

## Model

A replanning task has:

- **Resources**: each has an integer quadratic cost weight `w_i` and an initial integer capacity `c_i`.
- **Demand** `D`: total units to allocate across a horizon of `H` periods.
- **Nominal plan**: a pre-event plan of `H` period allocations summing to `D` and respecting initial capacities. It is produced only from the initial observation (no future event is visible).
- **Event**: at the start of period `t` (`1..=H`), one resource `r` loses `delta >= 1` units of capacity.
- **Locked prefix**: allocations completed in periods before `t`. They are irreversible and may not be rewritten.
- **Remaining problem**: allocate `R = D - sum(locked)` units as a suffix under `remaining_caps[i] = max(0, cap_after_event[i] - locked[i])`.

Suffix cost is separable convex quadratic: `cost(x) = sum_i w_i * x_i^2`, scored on the suffix only. Feasibility is `sum(remaining_caps) >= R`.

## Policies

| Policy | Behavior |
| --- | --- |
| `greedy` | Fills remaining demand from the lowest-weight resource first, ignoring convexity. |
| `repair` | Keeps the pre-event planned suffix where it still fits, clips overflow on disrupted resources, then refills clipped units from the lowest-weight resources with headroom. |
| `exact` | Takes globally cheapest marginal quadratic increments (`w_i * (2k-1)`); exact optimum for integer separable convex quadratic allocation. |

All policies check total remaining capacity before allocating and declare `impossible` with a justification when demand cannot be met. Policies never see future events, other policies' outputs, or optimality information.

Ground truth is computed by an independent dynamic-programming oracle (`src/oracle.rs`) over resources x demand, not by the `exact` policy under evaluation. The oracle is bounded to remaining demand <= 100,000 units; larger demands fall back to the verified marginal-cost solver. The benchmark and replay flag any disagreement between `exact` and the oracle.

## Family split and overlap detection

```
families (base scenarios)          variants (4 per family)
  family 0 -> Public  ----------->  case v0..v3  (Public)
  family 1 -> Private ----------->  case v0..v3  (Private)
  ...
```

- Splitting happens at the **underlying family** level before any variant is derived; every variant inherits its family split and the offline replay rejects any family that crosses splits.
- Constraint family kinds: `balanced`, `exact_caps`, `tight`, `weight_ties`, `skewed_cheap`, `wide_caps`. Because kinds cycle in this order and families alternate public/private, each kind belongs to exactly one split: public covers `balanced`, `tight`, `skewed_cheap`; held-out private covers `exact_caps`, `weight_ties`, `wide_caps`. The private split is therefore evaluated on constraint families never exposed in public inputs.
- Variant matrix (four variants per family, index `v`): even variants target a feasible post-event suffix and odd variants target an infeasible one. Capacity perturbation follows `v % 4`: `1` adds `+1` to one rotated resource, `2` subtracts `1` when the base demand stays feasible (skipped and counted in the manifest `variant_report` for zero-slack families such as `exact_caps`), and `0`/`3` leave capacities unchanged. Interruption timing cycles over periods 1, 2, 3, and `H` (deduplicated when a period has no remaining demand). Variants whose target feasibility cannot be realized are skipped and reported instead of being emitted with the wrong outcome.
- **Overlap detection**: canonical SHA-256 signatures for families (`family_signature`, derived from weights, demand, and horizon so replay recomputes it from any variant task) and post-event instances (`instance_signature`). Generation keeps family signatures unique (retrying with derived salt), skips colliding variants, and the benchmark fails if any family or instance overlap (including cross-split) is detected.
- **Held-out boundary**: each family kind belongs to one split side; generation and replay reject any family kind placed on the wrong side.
- **Targeted pairing**: variants are only emitted when the chosen capacity loss realizes the parity target, so every even variant is feasible and every odd variant is infeasible.
- **No private solution leakage**: `public/tasks.jsonl` contains inputs only; solution keys are forbidden and checked during replay, and public/private task files are disjoint.

## CLI

```sh
# Regenerate the research bundle (seed 3003, 12 families, 4 variants each)
cargo run --release -- benchmark --seed 3003 --out bundles/rm-3003

# Replay the committed bundle offline: re-checks input hashes, regenerates
# families/cases from the recorded seed, verifies task and locked-prefix invariants,
# family split and held-out kind boundaries, overlap audit, stored solutions, and metrics
cargo run --release -- replay --bundle bundles/rm-3003

# Other commands
cargo run --release -- --version
cargo run --release -- --help
```

The crate has no external dependencies; all modules (`sha256`, `json`, `rng`) are std-only, so the offline command works without network access.

## Research bundle (`bundles/rm-3003/`)

| File | Contents |
| --- | --- |
| `README.md` | Bundle layout, commands, eligibility rules, limitations. |
| `manifest.json` | Generator revision, base and per-family seeds, variant construction report, input SHA-256 hashes, overlap audit, eligibility counts/rules, limitations. |
| `metrics.json` | Per-policy and per-family metrics with explicit denominators. |
| `public/tasks.jsonl` | Public-split task inputs only (no solutions, verdicts, or optimal costs). |
| `private/tasks.jsonl` | Held-out family task inputs. |
| `private/solutions.jsonl` | Ground truth, optimal suffix costs, and all policy outcomes for every case. |

### Reported metrics

- **Feasibility**: `valid_feasible / truth_feasible` plus invalid allocations and false impossibility claims.
- **Cost gap on feasible cases**: mean and max absolute gap (`policy_cost - optimal_cost`) and relative gap, with `denominator_feasible_valid`.
- **Impossibility claims**: precision (`correct claims / claims`), recall (`correct claims / truth_infeasible`), and false claims, with denominators; precision is `null` when no claims are made.
- **Provenance**: base seed (lossless u64 in JSON), per-family seeds, generator version/revision, and SHA-256 input hashes.

### Release and training eligibility

Computed and stored separately per case and in the manifest:

- `release_eligible`: public split cases only, provided no overlap is detected; solution data never enters public inputs.
- `training_eligible`: public split cases only; held-out private families are excluded.

Held-out private families are `release_eligible=false` and `training_eligible=false`; public families are true for both in this bundle.

## Acceptance criteria (RM-3003)

- Split cases by underlying family before variants, detect overlap, and prevent private solutions from entering public inputs: `generator::generate_families` / `generate_cases` / `audit_cases`, `benchmark::replay_bundle`.
- Report feasibility, cost gap on feasible cases, and precision of impossibility claims with denominators and seeds: `benchmark::aggregate_metrics`, `metrics.json`, stdout summary.
- Small reproducible research bundle and offline command with input hashes, generator revision, and limitations: `bundles/rm-3003/`, `benchmark --out ...`, `replay --bundle ...`.

## Development

```sh
cargo fmt --check
cargo clippy --all-targets
cargo test
```

## Limitations

See `LIMITATIONS` in `src/benchmark.rs` and `manifest.json` of the bundle. In short: synthetic independent resources with convex quadratic costs, single-resource capacity loss, deterministic nominal plans, three fixed deterministic policies, and suffix-only cost scoring; held-out metrics measure transfer to unseen constraint family kinds with the same low-level generator mechanics.

---

See `bundles/rm-3003/README.md` for the generated bundle documentation.
