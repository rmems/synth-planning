# RM-3003 replanning policy benchmark bundle

Small reproducible research bundle comparing greedy, repair, and exact replanning policies on unseen constraint families.

## Files

- `public/tasks.jsonl`: public-split task inputs only (no solutions or verdicts).
- `private/tasks.jsonl`: held-out family task inputs.
- `private/solutions.jsonl`: ground-truth verdicts, optimal suffix costs, and policy outcomes for all cases.
- `metrics.json`: feasibility, cost gap, and impossibility precision with explicit denominators and seed.
- `manifest.json`: input SHA-256 hashes, generator revision, overlap audit, eligibility, and limitations.

## Reproduce

Regenerate the bundle from the seed:

```sh
cargo run --release -- benchmark --seed 3003 --families 12 --variants 4 --out bundles/rm-3003
```

Replay offline from the committed files (regenerates families/cases from the recorded seed, then checks hashes, invariants, overlap audit, solutions, and metrics):

```sh
cargo run --release -- replay --bundle bundles/rm-3003
```

## Eligibility

- Release: public split cases only; solution data stays out of public inputs.
- Training: public split cases only; held-out private families are excluded.

These two flags are computed and stored separately per case.

## Limitations

- Synthetic constraints only: resources are independent, suffix costs are separable quadratic weights, and the only disruption is a single-resource capacity loss at a dated period.
- Locked prefixes come from a deterministic marginal-cost nominal plan split across the horizon (remainder in earlier periods); other initial plan styles are out of scope.
- Exact optimality relies on integrality and separable convex quadratic cost (marginal-cost greedy); non-convex costs, precedence constraints, or multi-resource disruptions are out of scope.
- Constraint family kinds are disjoint across splits (public kinds: balanced, tight, skewed_cheap; held-out private kinds: exact_caps, weight_ties, wide_caps), so held-out metrics measure transfer to unseen constraint kinds with the same low-level generator mechanics.
- Only three deterministic policies are compared (greedy, repair, exact); no stochastic or learned policy is included, so cost gaps describe heuristic behavior, not state-of-the-art performance.
- Cost is scored on the post-event suffix only; locked-prefix cost is excluded consistently across policies and ground truth.
- Impossibility is defined as total remaining capacity below remaining demand; precision is undefined (null) when a policy makes no impossibility claims.
- Ground-truth optimality is cross-checked by an independent dynamic-programming oracle bounded to demand <= 100,000 units; larger demands fall back to the marginal-cost solver.
