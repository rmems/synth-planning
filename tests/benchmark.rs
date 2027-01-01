//! Tests for the synth-planning generator, policies, benchmark bundle, and offline replay.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use synth_planning::benchmark::{
    aggregate_metrics, metrics_json, replay_bundle, run_benchmark, solution_from_json,
    solution_to_json, task_from_json, BenchmarkRun, FORBIDDEN_PUBLIC_KEYS,
};
use synth_planning::generator::{
    audit_cases, family_signature, generate_cases, generate_families, task_instance_signature,
    BenchConfig, FamilyKind, Split,
};
use synth_planning::json::{self, Json};
use synth_planning::model::ReplanInput;
use synth_planning::oracle::min_cost_oracle;
use synth_planning::policies::{
    allocation_cost, exact_policy, greedy_policy, repair_policy, verify_allocation, PolicyOutput,
};
use synth_planning::rng::Rng;
use synth_planning::sha256::sha256_hex_str;

fn temp_dir(name: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!(
        "synth-planning-test-{}-{}",
        name,
        std::process::id()
    ));
    if path.exists() {
        let _ = fs::remove_dir_all(&path);
    }
    path
}

fn sample_input(weights: &[u64], caps: &[u64], demand: u64) -> ReplanInput {
    ReplanInput {
        weights: weights.to_vec(),
        remaining_caps: caps.to_vec(),
        remaining_demand: demand,
        locked_prefix: vec![0; weights.len()],
        planned_suffix: vec![0; weights.len()],
        horizon: 1,
        event_period: 1,
    }
}

#[test]
fn sha256_known_vectors() {
    assert_eq!(
        sha256_hex_str(""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex_str("abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex_str("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn json_round_trip_and_escapes() {
    let value = Json::obj(vec![
        (
            "text",
            Json::string("quote \" slash \\ newline\n tab\t unicode \u{00e9}"),
        ),
        ("int", Json::u64(42)),
        ("neg", Json::Num(-3.5)),
        ("bool", Json::Bool(true)),
        ("null", Json::Null),
        (
            "arr",
            Json::Arr(vec![Json::u64(1), Json::u64(2), Json::u64(3)]),
        ),
    ]);
    for text in [value.to_compact(), value.to_pretty()] {
        let parsed = json::parse(&text).expect("valid JSON");
        assert_eq!(parsed, value);
    }
    // Strict JSON grammar: leading zeros, trailing dots, and raw control chars are rejected.
    for invalid in ["01", "-01", "1.", ".5", "1e", "\"line\nbreak\""] {
        assert!(json::parse(invalid).is_err(), "should reject '{}'", invalid);
    }
    // Large u64 values round-trip losslessly, and integral floats keep their variant.
    let big = Json::u64(u64::MAX);
    assert_eq!(big.to_compact(), "18446744073709551615");
    assert_eq!(json::parse(&big.to_compact()).unwrap(), big);
    let big_seed = Json::u64(9_007_199_254_740_993);
    assert_eq!(json::parse(&big_seed.to_compact()).unwrap(), big_seed);
    let integral_float = Json::Num(3.0);
    assert_eq!(integral_float.to_compact(), "3.0");
    assert_eq!(
        json::parse(&integral_float.to_compact()).unwrap(),
        integral_float
    );
}

#[test]
fn allocation_problem_reference_example() {
    // Demand 10, weights [1, 4], caps [6, 10]: [6, 4] is feasible at cost 100,
    // while the cheaper [8, 2] exceeds capacity and must be rejected.
    let weights = [1u64, 4];
    let caps = [6u64, 10];
    assert_eq!(allocation_cost(&weights, &[6, 4]), Some(100));
    assert_eq!(allocation_cost(&weights, &[8, 2]), Some(80));

    let input = sample_input(&weights, &caps, 10);
    let accepted = verify_allocation(&input, &[6, 4]);
    assert!(accepted.valid);
    assert_eq!(accepted.cost, Some(100));

    let rejected = verify_allocation(&input, &[8, 2]);
    assert!(!rejected.valid);
    assert!(rejected.cost.is_none());
    assert!(rejected
        .errors
        .iter()
        .any(|e| e.contains("exceeds remaining capacity")));

    // Wrong total demand is rejected before cost is scored.
    let wrong_total = verify_allocation(&input, &[6, 3]);
    assert!(!wrong_total.valid);
    assert!(wrong_total
        .errors
        .iter()
        .any(|e| e.contains("does not match remaining demand")));

    // Wrong dimension is rejected.
    let wrong_dim = verify_allocation(&input, &[10]);
    assert!(!wrong_dim.valid);
}

#[test]
fn exact_beats_greedy_on_convex_quadratic() {
    // Greedy fills the cheapest resource to its cap: [10, 0] costs 100.
    // The exact optimum spreads units: [8, 2] costs 64 + 16 = 80.
    let input = sample_input(&[1, 4], &[10, 10], 10);
    let greedy = greedy_policy(&input);
    let exact = exact_policy(&input);
    let greedy_alloc = greedy.allocation().expect("greedy feasible");
    let exact_alloc = exact.allocation().expect("exact feasible");
    assert_eq!(greedy_alloc, &[10, 0]);
    assert_eq!(exact_alloc, &[8, 2]);
    assert_eq!(verify_allocation(&input, exact_alloc).cost, Some(80));
    assert!(
        verify_allocation(&input, exact_alloc).cost.unwrap()
            < verify_allocation(&input, greedy_alloc).cost.unwrap()
    );
}

fn brute_force_min(weights: &[u64], caps: &[u64], demand: u64) -> Option<u64> {
    fn rec(
        weights: &[u64],
        caps: &[u64],
        idx: usize,
        remaining: u64,
        current: &mut Vec<u64>,
        best: &mut Option<u64>,
    ) {
        if idx == weights.len() {
            if remaining == 0 {
                let cost: u64 = weights
                    .iter()
                    .zip(current.iter())
                    .map(|(w, x)| w * x * x)
                    .sum();
                *best = Some(best.map_or(cost, |b| b.min(cost)));
            }
            return;
        }
        let max_take = caps[idx].min(remaining);
        for take in 0..=max_take {
            current.push(take);
            rec(weights, caps, idx + 1, remaining - take, current, best);
            current.pop();
        }
    }
    let mut best = None;
    let mut current = Vec::new();
    rec(weights, caps, 0, demand, &mut current, &mut best);
    best
}

#[test]
fn exact_solver_matches_exhaustive_enumeration() {
    let mut rng = Rng::new(0x5eed_3003);
    for case in 0..300 {
        let n = rng.range(2, 4) as usize;
        let weights: Vec<u64> = (0..n).map(|_| rng.range(1, 7)).collect();
        let caps: Vec<u64> = (0..n).map(|_| rng.range(1, 5)).collect();
        let total: u64 = caps.iter().sum();
        let demand = rng.range(1, total.max(1));
        let expected = brute_force_min(&weights, &caps, demand);
        let input = sample_input(&weights, &caps, demand);
        let exact = exact_policy(&input);
        match (&exact, expected) {
            (PolicyOutput::Allocation(alloc), Some(best)) => {
                let verification = verify_allocation(&input, alloc);
                assert!(verification.valid, "case {} invalid: {:?}", case, verification.errors);
                assert_eq!(
                    verification.cost,
                    Some(best),
                    "case {}: weights={:?} caps={:?} demand={} alloc={:?}",
                    case,
                    weights,
                    caps,
                    demand,
                    alloc
                );
            }
            (PolicyOutput::Impossible { .. }, None) => {}
            _ => panic!(
                "case {}: exact/brute mismatch weights={:?} caps={:?} demand={} expected={:?} exact={:?}",
                case, weights, caps, demand, expected, exact
            ),
        }
    }
}

#[test]
fn greedy_and_repair_are_valid_and_never_better_than_exact() {
    let mut rng = Rng::new(0x0b_e5eed);
    for case in 0..200 {
        let n = rng.range(2, 4) as usize;
        let weights: Vec<u64> = (0..n).map(|_| rng.range(1, 9)).collect();
        let caps: Vec<u64> = (0..n).map(|_| rng.range(0, 6)).collect();
        let total: u64 = caps.iter().sum();
        let demand = rng.range(0, total.max(1)).max(1);
        let mut input = sample_input(&weights, &caps, demand);
        // Random planned suffix summing to demand, clipped per resource cap.
        let mut remaining = demand;
        for i in 0..n {
            let take = rng.range(0, caps[i].min(remaining));
            input.planned_suffix[i] = take;
            remaining -= take;
        }
        input.planned_suffix[0] += remaining;

        let truth = exact_policy(&input);
        for output in [greedy_policy(&input), repair_policy(&input)] {
            match (&output, &truth) {
                (PolicyOutput::Allocation(alloc), PolicyOutput::Allocation(opt)) => {
                    let verification = verify_allocation(&input, alloc);
                    assert!(
                        verification.valid,
                        "case {}: {:?}",
                        case, verification.errors
                    );
                    let opt_cost = verify_allocation(&input, opt).cost.unwrap();
                    assert!(
                        verification.cost.unwrap() >= opt_cost,
                        "case {}: policy beat exact",
                        case
                    );
                }
                (PolicyOutput::Impossible { .. }, PolicyOutput::Impossible { .. }) => {}
                _ => panic!(
                    "case {}: feasibility disagreement {:?} vs {:?}",
                    case, output, truth
                ),
            }
        }
        // Repair preserves the planned suffix wherever it still fits.
        if let PolicyOutput::Allocation(alloc) = repair_policy(&input) {
            for i in 0..n {
                if input.planned_suffix[i] <= input.remaining_caps[i] {
                    assert!(alloc[i] >= input.planned_suffix[i]);
                }
            }
        }
    }
}

#[test]
fn generator_is_deterministic_and_split_is_by_family() {
    let cfg = BenchConfig::default();
    let families_a = generate_families(&cfg);
    let families_b = generate_families(&cfg);
    let (cases_a, skipped_a, report_a) = generate_cases(&cfg, &families_a);
    let (cases_b, skipped_b, report_b) = generate_cases(&cfg, &families_b);
    assert_eq!(families_a.len(), 12);
    assert_eq!(skipped_a, skipped_b);
    assert_eq!(report_a, report_b);
    // Every emitted variant realizes its target: even variants feasible, odd infeasible.
    assert_eq!(
        report_a.feasible_targets_generated,
        cases_a.iter().filter(|c| c.task.variant % 2 == 0).count()
    );
    assert_eq!(
        report_a.infeasible_targets_generated,
        cases_a.iter().filter(|c| c.task.variant % 2 == 1).count()
    );
    assert_eq!(cases_a.len(), cases_b.len());
    for (a, b) in cases_a.iter().zip(cases_b.iter()) {
        assert_eq!(a.task, b.task);
        assert_eq!(a.split, b.split);
        assert_eq!(a.instance_signature, b.instance_signature);
        a.task.check_invariants().expect("task invariants");
    }
    // Families alternate public/private and every variant inherits its family split.
    let mut split_by_family = std::collections::HashMap::new();
    for case in &cases_a {
        let prior = split_by_family.insert(case.task.family_id.clone(), case.split);
        if let Some(prior) = prior {
            assert_eq!(
                prior, case.split,
                "family {} crossed splits",
                case.task.family_id
            );
        }
    }
    assert_eq!(
        families_a
            .iter()
            .filter(|f| f.split == Split::Public)
            .count(),
        6
    );
    assert_eq!(
        families_a
            .iter()
            .filter(|f| f.split == Split::Private)
            .count(),
        6
    );

    // Overlap audit is clean and public/private instance signatures are disjoint.
    let audit = audit_cases(&cases_a);
    assert!(audit.is_clean(), "audit not clean: {:?}", audit);
    let public_sigs: std::collections::HashSet<&str> = cases_a
        .iter()
        .filter(|c| c.split == Split::Public)
        .map(|c| c.instance_signature.as_str())
        .collect();
    let private_sigs: std::collections::HashSet<&str> = cases_a
        .iter()
        .filter(|c| c.split == Split::Private)
        .map(|c| c.instance_signature.as_str())
        .collect();
    assert!(public_sigs.is_disjoint(&private_sigs));

    // Instance signature recomputes from task inputs.
    for case in &cases_a {
        assert_eq!(task_instance_signature(&case.task), case.instance_signature);
        assert_eq!(
            family_signature(&case.task.weights, case.task.demand, case.task.horizon),
            case.family_signature
        );
        let kind = FamilyKind::parse(&case.task.family_kind).unwrap();
        assert_eq!(kind.split(), case.split);
    }
}

#[test]
fn generated_cases_include_feasible_and_infeasible_pairs_and_all_policy_outcomes() {
    let cfg = BenchConfig::default();
    let run: BenchmarkRun = {
        let dir = temp_dir("eval");
        let run = run_benchmark(&cfg, &dir).expect("benchmark");
        let _ = fs::remove_dir_all(&dir);
        run
    };
    assert_eq!(run.records.len(), run.manifest.cases_total);
    assert!(
        run.records.len() >= 24,
        "expected a substantial benchmark, got {}",
        run.records.len()
    );
    let feasible = run.records.iter().filter(|r| r.truth.feasible).count();
    let infeasible = run.records.len() - feasible;
    assert!(
        feasible > 0 && infeasible > 0,
        "need both feasible and infeasible cases"
    );

    // Variant parity is enforced: even variants target and realize a feasible
    // post-event suffix, odd variants realize an infeasible one.
    for record in &run.records {
        assert_eq!(
            record.truth.feasible,
            record.task.variant % 2 == 0,
            "case {} broke target parity",
            record.task.case_id
        );
    }

    // At least one family has paired variants sharing the same initial
    // observation (weights, initial caps, demand, horizon) with one feasible
    // and one infeasible post-event suffix.
    let mut groups: std::collections::HashMap<String, (bool, bool)> =
        std::collections::HashMap::new();
    for record in &run.records {
        let task = &record.task;
        let key = format!(
            "{:?}|{:?}|{}|{}",
            task.weights, task.initial_caps, task.demand, task.horizon
        );
        let entry = groups.entry(key).or_insert((false, false));
        if record.truth.feasible {
            entry.0 = true;
        } else {
            entry.1 = true;
        }
    }
    assert!(
        groups.values().any(|(f, i)| *f && *i),
        "expected a paired feasible/infeasible family with identical initial observations"
    );

    // Exact policy matches ground truth everywhere; greedy and repair stay valid
    // whenever the case is feasible and agree on impossibility.
    for record in &run.records {
        let refs = vec![record];
        let exact = aggregate_metrics(&refs, "exact");
        assert_eq!(
            exact.valid_feasible + exact.false_impossible,
            exact.truth_feasible
        );
        assert_eq!(exact.true_impossible, exact.truth_infeasible);
        assert_eq!(exact.invalid_allocations, 0);
        let exact_outcome = record
            .policy_outcomes
            .iter()
            .find(|o| o.policy == "exact")
            .unwrap();
        if record.truth.feasible {
            assert_eq!(exact_outcome.classification, "valid_feasible");
            assert_eq!(exact_outcome.cost, record.truth.optimal_cost);
            assert_eq!(exact_outcome.gap_abs, Some(0));
            assert_eq!(exact_outcome.gap_rel, Some(0.0));
        } else {
            assert_eq!(exact_outcome.classification, "true_impossible");
        }
        for name in ["greedy", "repair"] {
            let outcome = record
                .policy_outcomes
                .iter()
                .find(|o| o.policy == name)
                .unwrap();
            if record.truth.feasible {
                assert_eq!(outcome.classification, "valid_feasible");
                assert!(outcome.cost.unwrap() >= record.truth.optimal_cost.unwrap());
            } else {
                assert_eq!(outcome.classification, "true_impossible");
            }
        }
    }

    let refs: Vec<&synth_planning::benchmark::CaseRecord> = run.records.iter().collect();
    let greedy = aggregate_metrics(&refs, "greedy");
    let repair = aggregate_metrics(&refs, "repair");
    let exact = aggregate_metrics(&refs, "exact");
    assert_eq!(exact.cost_gap_denominator, feasible as u64);
    assert_eq!(exact.cost_gap_abs_max, Some(0));
    assert!(
        greedy.cost_gap_abs_mean.unwrap() > 0.0,
        "greedy should show a cost gap"
    );
    assert!(
        repair.cost_gap_abs_mean.unwrap() > 0.0,
        "repair should show a cost gap"
    );
    assert_eq!(greedy.impossibility_precision, Some(1.0));
    assert_eq!(repair.impossibility_precision, Some(1.0));
    assert_eq!(exact.impossibility_precision, Some(1.0));
    assert_eq!(greedy.false_impossible, 0);
    assert_eq!(repair.false_impossible, 0);
    assert_eq!(exact.false_impossible, 0);
    // Every policy's feasibility numerator and denominator are reported.
    assert_eq!(greedy.feasibility_denominator, feasible as u64);
    assert_eq!(repair.feasibility_denominator, feasible as u64);
    assert_eq!(exact.feasibility_denominator, feasible as u64);
}

#[test]
fn bundle_writing_public_leakage_and_offline_replay() {
    let dir = temp_dir("bundle");
    let cfg = BenchConfig::default();
    let run = run_benchmark(&cfg, &dir).expect("benchmark");

    // Public tasks never contain solution-side keys.
    let public_text = fs::read_to_string(dir.join("public/tasks.jsonl")).unwrap();
    for line in public_text.lines() {
        let value = json::parse(line).unwrap();
        for (key, _) in value.as_obj().unwrap() {
            assert!(
                !FORBIDDEN_PUBLIC_KEYS.contains(&key.as_str()),
                "forbidden key '{}' in public task",
                key
            );
        }
    }
    // Public and private task files are disjoint and every public case is a public-split record.
    let public_ids: std::collections::HashSet<String> = public_text
        .lines()
        .map(|line| task_from_json(&json::parse(line).unwrap()).unwrap().case_id)
        .collect();
    let private_text = fs::read_to_string(dir.join("private/tasks.jsonl")).unwrap();
    let private_ids: std::collections::HashSet<String> = private_text
        .lines()
        .map(|line| task_from_json(&json::parse(line).unwrap()).unwrap().case_id)
        .collect();
    assert!(public_ids.is_disjoint(&private_ids));
    let public_count = run.records.iter().filter(|r| r.split.is_public()).count();
    let private_count = run.records.len() - public_count;
    assert_eq!(public_ids.len(), public_count);
    assert_eq!(private_ids.len(), private_count);
    assert_eq!(run.manifest.cases_public, public_count);
    assert_eq!(run.manifest.cases_private, private_count);

    // Solutions round-trip through JSON.
    let solutions_text = fs::read_to_string(dir.join("private/solutions.jsonl")).unwrap();
    let mut stored = Vec::new();
    for line in solutions_text.lines() {
        let value = json::parse(line).unwrap();
        let record = solution_from_json(&value).unwrap();
        assert_eq!(solution_to_json(&record), value);
        stored.push(record);
    }
    assert_eq!(stored.len(), run.records.len());
    for (record, task) in stored.iter().zip(run.records.iter()) {
        assert_eq!(record.case_id, task.case_id);
        assert_eq!(record.release_eligible, task.release_eligible);
        assert_eq!(record.training_eligible, task.training_eligible);
        assert_eq!(record.split, task.split);
    }

    // Eligibility is kept separate: public split is both release- and
    // training-eligible; held-out private families are neither.
    for record in &run.records {
        if record.split == Split::Public {
            assert!(record.release_eligible);
            assert!(record.training_eligible);
        } else {
            assert!(!record.release_eligible);
            assert!(!record.training_eligible);
        }
    }
    assert_eq!(run.manifest.release_eligible_cases, public_count);
    assert_eq!(run.manifest.training_eligible_cases, public_count);

    // Metrics JSON equals recomputed metrics from stored records.
    let stored_metrics =
        json::parse(&fs::read_to_string(dir.join("metrics.json")).unwrap()).unwrap();
    assert_eq!(metrics_json(&stored, cfg.seed), stored_metrics);

    // Offline replay passes on the fresh bundle.
    let report = replay_bundle(&dir).expect("replay");
    assert!(report.ok(), "replay mismatches: {:?}", report.mismatches);
    assert_eq!(report.cases_checked, run.records.len());
    assert_eq!(report.policies_checked, run.records.len() * 3);

    // Tampering with a public task breaks the input hash and is reported.
    let mut tampered = public_text.clone();
    tampered = tampered.replacen("\"remaining_demand\":", "\"remaining_demand\": ", 1);
    // Even a whitespace change alters the hash; also mutate a value to test semantics.
    let lines: Vec<&str> = tampered.lines().collect();
    let mut first = json::parse(lines[0]).unwrap();
    let original_rd = first.get("remaining_demand").unwrap().as_u64().unwrap();
    let mut entries = first.as_obj().unwrap().clone();
    for (key, value) in entries.iter_mut() {
        if key == "remaining_demand" {
            *value = Json::u64(original_rd + 1);
        }
    }
    first = Json::Obj(entries);
    let mut new_lines = vec![first.to_compact()];
    for line in lines.iter().skip(1) {
        new_lines.push((*line).to_string());
    }
    let new_public = format!("{}\n", new_lines.join("\n"));
    fs::write(dir.join("public/tasks.jsonl"), &new_public).unwrap();
    let report = replay_bundle(&dir).expect("replay after tamper");
    assert!(!report.ok());
    assert!(
        report
            .mismatches
            .iter()
            .any(|m| m.contains("input hash mismatch")),
        "expected hash mismatch, got {:?}",
        report.mismatches
    );

    // Restore the public file, then tamper a solution while updating the
    // manifest hash so only semantic replay checks can catch it.
    fs::write(dir.join("public/tasks.jsonl"), &public_text).unwrap();
    let mut solution_lines: Vec<String> = solutions_text.lines().map(|l| l.to_string()).collect();
    let mut first_solution = json::parse(&solution_lines[0]).unwrap();
    let mut entries = first_solution.as_obj().unwrap().clone();
    for (key, value) in entries.iter_mut() {
        if key == "optimal_cost" {
            *value = Json::u64(value.as_u64().unwrap_or(0) + 7);
        }
    }
    first_solution = Json::Obj(entries);
    solution_lines[0] = first_solution.to_compact();
    let new_solutions = format!("{}\n", solution_lines.join("\n"));
    fs::write(dir.join("private/solutions.jsonl"), &new_solutions).unwrap();
    // Update manifest hash for the tampered solution file so only replay semantics catch it.
    let manifest_text = fs::read_to_string(dir.join("manifest.json")).unwrap();
    let manifest_value = json::parse(&manifest_text).unwrap();
    let mut manifest_entries = manifest_value.as_obj().unwrap().clone();
    let new_hash = synth_planning::sha256::sha256_hex(new_solutions.as_bytes());
    for (key, value) in manifest_entries.iter_mut() {
        if key == "input_hashes" {
            if let Json::Obj(hashes) = value {
                for (path, hash) in hashes.iter_mut() {
                    if path == "private/solutions.jsonl" {
                        *hash = Json::string(&new_hash);
                    }
                }
            }
        }
    }
    fs::write(
        dir.join("manifest.json"),
        Json::Obj(manifest_entries).to_pretty(),
    )
    .unwrap();
    let report = replay_bundle(&dir).expect("replay after solution tamper");
    assert!(!report.ok());
    assert!(
        report
            .mismatches
            .iter()
            .any(|m| m.contains("ground truth mismatch")
                || m.contains("differs from canonical recomputation")),
        "expected semantic mismatches, got {:?}",
        report.mismatches
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bundle_generation_is_byte_reproducible() {
    let dir_a = temp_dir("determinism-a");
    let dir_b = temp_dir("determinism-b");
    let cfg = BenchConfig::default();
    run_benchmark(&cfg, &dir_a).expect("run a");
    run_benchmark(&cfg, &dir_b).expect("run b");
    for rel in [
        "public/tasks.jsonl",
        "private/tasks.jsonl",
        "private/solutions.jsonl",
        "metrics.json",
    ] {
        let a = fs::read(dir_a.join(rel)).unwrap();
        let b = fs::read(dir_b.join(rel)).unwrap();
        assert_eq!(a, b, "file {} differs between identical runs", rel);
    }
    // Manifests differ only in the recorded command paths.
    let manifest_a =
        json::parse(&fs::read_to_string(dir_a.join("manifest.json")).unwrap()).unwrap();
    let manifest_b =
        json::parse(&fs::read_to_string(dir_b.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(
        manifest_a.get("input_hashes"),
        manifest_b.get("input_hashes")
    );
    assert_eq!(manifest_a.get("seed"), manifest_b.get("seed"));
    assert_eq!(
        manifest_a.get("generator_revision"),
        manifest_b.get("generator_revision")
    );
    assert_eq!(manifest_a.get("limitations"), manifest_b.get("limitations"));
    assert_eq!(
        manifest_a.get("overlap_audit"),
        manifest_b.get("overlap_audit")
    );
    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn locked_prefix_invariants_reject_rewrites() {
    let cfg = BenchConfig::default();
    let families = generate_families(&cfg);
    let (cases, _, _) = generate_cases(&cfg, &families);
    let case = cases
        .iter()
        .find(|c| c.task.locked_prefix.iter().any(|x| *x > 0))
        .expect("some case has a non-empty locked prefix");

    // Rewriting the locked prefix breaks task invariants.
    let mut tampered = case.task.clone();
    tampered.locked_prefix[0] += 1;
    let errors = tampered
        .check_invariants()
        .expect_err("tampered locked prefix must fail");
    assert!(
        errors.iter().any(|e| e.contains("locked_prefix")),
        "{:?}",
        errors
    );

    // An answer that keeps the remaining demand total but pushes a resource past
    // its remaining capacity (rewriting locked completed allocations) is rejected.
    let input = case.task.input();
    let n = input.remaining_caps.len();
    let over_cap_idx = (0..n).find(|&i| input.remaining_caps[i] < input.remaining_demand);
    if let Some(i) = over_cap_idx {
        let over = input.remaining_caps[i] + 1;
        let mut bad = vec![0u64; n];
        bad[i] = over;
        let mut left = input.remaining_demand - over;
        for (j, cap) in input.remaining_caps.iter().enumerate() {
            if j != i && left > 0 {
                let give = left.min(*cap);
                bad[j] = give;
                left -= give;
            }
        }
        assert_eq!(
            left, 0,
            "test could not construct a demand-preserving over-cap suffix"
        );
        let verification = verify_allocation(&input, &bad);
        assert!(!verification.valid);
        assert!(verification
            .errors
            .iter()
            .any(|e| e.contains("exceeds remaining capacity") && e.contains("locked prefix")));
    } else {
        // Single-resource case: exceeding its remaining capacity is the only way
        // to rewrite a locked allocation, and the suffix total cannot keep demand.
        let mut bad = vec![0u64; n];
        bad[0] = input.remaining_caps[0] + 1;
        let verification = verify_allocation(&input, &bad);
        assert!(!verification.valid);
        assert!(verification
            .errors
            .iter()
            .any(|e| e.contains("exceeds remaining capacity")));
    }

    // Verifier also rejects a suffix whose sum is wrong.
    let wrong = verify_allocation(&input, &vec![0u64; input.remaining_caps.len()]);
    assert!(!wrong.valid);
}

#[test]
fn cli_benchmark_and_replay_smoke() {
    let dir = temp_dir("cli");
    let bin = env!("CARGO_BIN_EXE_synth-planning");
    let output = Command::new(bin)
        .args([
            "benchmark",
            "--seed",
            "3003",
            "--out",
            dir.to_str().unwrap(),
        ])
        .output()
        .expect("run benchmark");
    assert!(
        output.status.success(),
        "benchmark failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("ground truth"));
    assert!(stdout.contains("overlap audit"));

    let replay = Command::new(bin)
        .args(["replay", "--bundle", dir.to_str().unwrap()])
        .output()
        .expect("run replay");
    assert!(
        replay.status.success(),
        "replay failed: {}",
        String::from_utf8_lossy(&replay.stderr)
    );
    let stdout = String::from_utf8_lossy(&replay.stdout);
    assert!(stdout.contains("Replay OK"));

    let version = Command::new(bin)
        .args(["--version"])
        .output()
        .expect("version");
    assert!(version.status.success());
    assert!(String::from_utf8_lossy(&version.stdout).contains("synth-planning"));

    let _ = fs::remove_dir_all(&dir);
}

fn rewrite_manifest_hash(dir: &Path, rel_path: &str, new_hash: &str) {
    let manifest_text = fs::read_to_string(dir.join("manifest.json")).unwrap();
    let manifest_value = json::parse(&manifest_text).unwrap();
    let mut entries = manifest_value.as_obj().unwrap().clone();
    for (key, value) in entries.iter_mut() {
        if key == "input_hashes" {
            if let Json::Obj(hashes) = value {
                for (path, hash) in hashes.iter_mut() {
                    if path == rel_path {
                        *hash = Json::string(new_hash);
                    }
                }
            }
        }
    }
    fs::write(dir.join("manifest.json"), Json::Obj(entries).to_pretty()).unwrap();
}

#[test]
fn oracle_matches_brute_force_and_exact_policy() {
    let mut rng = Rng::new(0x0d_a7a);
    for case in 0..250 {
        let n = rng.range(2, 4) as usize;
        let weights: Vec<u64> = (0..n).map(|_| rng.range(1, 7)).collect();
        let caps: Vec<u64> = (0..n).map(|_| rng.range(0, 5)).collect();
        let total: u64 = caps.iter().sum();
        let demand = rng.range(1, total.max(1));
        let expected = brute_force_min(&weights, &caps, demand);
        let oracle = min_cost_oracle(&weights, &caps, demand);
        assert_eq!(oracle, expected, "case {}", case);
        let input = sample_input(&weights, &caps, demand);
        match (exact_policy(&input), expected) {
            (PolicyOutput::Allocation(alloc), Some(best)) => {
                let verification = verify_allocation(&input, &alloc);
                assert!(verification.valid);
                assert_eq!(verification.cost, Some(best));
                assert_eq!(min_cost_oracle(&weights, &caps, demand), Some(best));
            }
            (PolicyOutput::Impossible { .. }, None) => assert!(oracle.is_none()),
            _ => panic!("case {} mismatch", case),
        }
    }
}

#[test]
fn large_seed_bundles_round_trip_through_replay() {
    let dir = temp_dir("large-seed");
    let cfg = BenchConfig {
        seed: u64::MAX,
        families: 6,
        variants_per_family: 2,
    };
    run_benchmark(&cfg, &dir).expect("benchmark with u64::MAX seed");
    let manifest = json::parse(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(
        manifest.get("seed").and_then(|v| v.as_u64()),
        Some(u64::MAX)
    );
    let report = replay_bundle(&dir).expect("replay large seed");
    assert!(report.ok(), "mismatches: {:?}", report.mismatches);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replay_reports_malformed_task_rows_without_panicking() {
    let dir = temp_dir("malformed");
    run_benchmark(&BenchConfig::default(), &dir).expect("benchmark");
    let public_text = fs::read_to_string(dir.join("public/tasks.jsonl")).unwrap();
    let mut lines: Vec<String> = public_text.lines().map(|l| l.to_string()).collect();
    let mut first = json::parse(&lines[0]).unwrap();
    let mut entries = first.as_obj().unwrap().clone();
    for (key, value) in entries.iter_mut() {
        if key == "nominal_plan" {
            if let Json::Arr(rows) = value {
                if let Some(Json::Arr(cells)) = rows.first_mut() {
                    cells.push(Json::u64(1));
                }
            }
        }
    }
    first = Json::Obj(entries);
    lines[0] = first.to_compact();
    let tampered = format!("{}\n", lines.join("\n"));
    fs::write(dir.join("public/tasks.jsonl"), &tampered).unwrap();
    let hash = synth_planning::sha256::sha256_hex(tampered.as_bytes());
    rewrite_manifest_hash(&dir, "public/tasks.jsonl", &hash);
    let report = replay_bundle(&dir).expect("replay should report, not panic");
    assert!(!report.ok());
    assert!(
        report
            .mismatches
            .iter()
            .any(|m| m.contains("invariant errors")),
        "{:?}",
        report.mismatches
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replay_rejects_forged_family_signature_and_split_boundary() {
    let dir = temp_dir("forged");
    run_benchmark(&BenchConfig::default(), &dir).expect("benchmark");
    let solutions_text = fs::read_to_string(dir.join("private/solutions.jsonl")).unwrap();
    let mut lines: Vec<String> = solutions_text.lines().map(|l| l.to_string()).collect();
    let mut forged_case_id = String::new();
    let mut moved_case_id = String::new();

    let first = json::parse(&lines[0]).unwrap();
    let mut entries = first.as_obj().unwrap().clone();
    for (key, value) in entries.iter_mut() {
        if key == "case_id" {
            forged_case_id = value.as_str().unwrap().to_string();
        }
        if key == "family_signature" {
            *value = Json::string("0".repeat(64));
        }
    }
    lines[0] = Json::Obj(entries).to_compact();

    for line in lines.iter_mut().skip(1) {
        let value = json::parse(line).unwrap();
        if value.get("split").and_then(|v| v.as_str()) == Some("private") {
            let mut entries = value.as_obj().unwrap().clone();
            for (key, field) in entries.iter_mut() {
                if key == "case_id" {
                    moved_case_id = field.as_str().unwrap().to_string();
                }
                if key == "split" {
                    *field = Json::string("public");
                }
            }
            *line = Json::Obj(entries).to_compact();
            break;
        }
    }
    let new_solutions = format!("{}\n", lines.join("\n"));
    fs::write(dir.join("private/solutions.jsonl"), &new_solutions).unwrap();
    let hash = synth_planning::sha256::sha256_hex(new_solutions.as_bytes());
    rewrite_manifest_hash(&dir, "private/solutions.jsonl", &hash);

    let report = replay_bundle(&dir).expect("replay");
    assert!(!report.ok());
    assert!(!forged_case_id.is_empty() && !moved_case_id.is_empty());
    assert!(
        report
            .mismatches
            .iter()
            .any(|m| m.contains(&forged_case_id) && m.contains("family_signature")),
        "{:?}",
        report.mismatches
    );
    assert!(
        report
            .mismatches
            .iter()
            .any(|m| m.contains(&moved_case_id) && m.contains("held-out split side")),
        "{:?}",
        report.mismatches
    );
    let _ = fs::remove_dir_all(&dir);
}
