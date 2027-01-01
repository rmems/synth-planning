use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_synth-planning"))
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "planning-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    dir
}

fn generate(dir: &Path, seed: &str) -> Output {
    cli()
        .arg("generate-replan")
        .arg(dir)
        .arg(seed)
        .output()
        .unwrap()
}

fn check(case_dir: &Path, candidate: &Path) -> Output {
    cli()
        .arg("check-replan")
        .arg(case_dir.join("initial.json"))
        .arg(case_dir.join("request.json"))
        .arg(candidate)
        .output()
        .unwrap()
}

fn report(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "invalid report ({error}): stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn write_candidate(dir: &Path, name: &str, value: &Value) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
    path
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn assert_close(actual: Option<f64>, expected: f64) {
    let actual = actual.expect("missing number");
    assert!(
        (actual - expected).abs() < 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn paired_cases_hide_future_events_and_replay_deterministically() {
    let root = temp_dir("replan-pair");
    let one = root.join("one");
    let two = root.join("two");
    let odd = root.join("odd");
    assert!(generate(&one, "42").status.success());
    assert!(generate(&two, "42").status.success());
    assert!(generate(&odd, "18446744073709551615").status.success());
    let repeated = generate(&one, "42");
    assert!(!repeated.status.success());
    assert!(String::from_utf8_lossy(&repeated.stderr).contains("fresh output directory"));

    let initial_one = fs::read(one.join("feasible/initial.json")).unwrap();
    let initial_two = fs::read(two.join("feasible/initial.json")).unwrap();
    let initial_impossible = fs::read(one.join("impossible/initial.json")).unwrap();
    assert_eq!(initial_one, initial_two);
    assert_eq!(initial_one, initial_impossible);
    let initial: Value = serde_json::from_slice(&initial_one).unwrap();
    assert_eq!(initial["version"], "replan-v1");
    assert_eq!(initial["seed"], 42);
    let mut keys: Vec<_> = initial.as_object().unwrap().keys().cloned().collect();
    keys.sort();
    assert_eq!(keys, ["days", "seed", "version"]);
    assert_eq!(initial["days"].as_array().unwrap().len(), 4);
    assert_eq!(initial["days"][0]["day"], 1);
    assert_eq!(
        initial["days"][0]["problem"],
        json!({"demand":10,"weights":[1,4],"caps":[8,8]})
    );
    assert!(!String::from_utf8_lossy(&initial_one).contains("event"));
    assert!(!String::from_utf8_lossy(&initial_one).contains("locked"));
    assert!(!String::from_utf8_lossy(&initial_one).contains("suffix"));

    let initial_hash = format!("{:x}", Sha256::digest(&initial_one));
    for case in ["feasible", "impossible"] {
        for file in ["initial.json", "request.json", "answer.json", "SHA256SUMS"] {
            assert_eq!(
                fs::read(one.join(case).join(file)).unwrap(),
                fs::read(two.join(case).join(file)).unwrap(),
                "{case}/{file}"
            );
        }
        let case_dir = one.join(case);
        let mut sums = String::new();
        for file in ["initial.json", "request.json", "answer.json"] {
            let data = fs::read(case_dir.join(file)).unwrap();
            sums.push_str(&format!("{:x}  {file}\n", Sha256::digest(&data)));
        }
        assert_eq!(
            fs::read_to_string(case_dir.join("SHA256SUMS")).unwrap(),
            sums
        );
        let request = read_json(&case_dir.join("request.json"));
        assert_eq!(request["version"], "replan-v1");
        assert_eq!(request["seed"], 42);
        assert_eq!(request["initial_sha256"], initial_hash);
        assert_eq!(request["locked"], json!([[8.0, 2.0], [8.0, 2.0]]));
        assert_eq!(request["event"]["day"], 3);
        assert_eq!(request["event"]["resource"], 0);
        let answer = read_json(&case_dir.join("answer.json"));
        assert_eq!(answer["locked"], json!([[8.0, 2.0], [8.0, 2.0]]));
        assert_eq!(answer["initial_sha256"], initial_hash);
        assert_eq!(answer["seed"], 42);
        if case == "feasible" {
            assert_eq!(request["event"]["new_cap"], 6);
            assert_eq!(answer["verdict"], "planned");
            assert_eq!(answer["suffix"], json!([[6.0, 4.0], [6.0, 4.0]]));
        } else {
            assert_eq!(request["event"]["new_cap"], 1);
            assert_eq!(answer["verdict"], "impossible");
            assert!(answer.get("suffix").is_none());
        }
    }

    let odd_initial = read_json(&odd.join("feasible/initial.json"));
    assert_eq!(odd_initial["seed"], u64::MAX);
    assert_eq!(odd_initial["days"][0]["problem"]["weights"], json!([4, 1]));
    for case in ["feasible", "impossible"] {
        let request = read_json(&odd.join(case).join("request.json"));
        assert_eq!(request["event"]["resource"], 1);
        assert_eq!(request["locked"], json!([[2.0, 8.0], [2.0, 8.0]]));
        let answer = read_json(&odd.join(case).join("answer.json"));
        if case == "feasible" {
            assert_eq!(request["event"]["new_cap"], 6);
            assert_eq!(answer["suffix"], json!([[4.0, 6.0], [4.0, 6.0]]));
        } else {
            assert_eq!(request["event"]["new_cap"], 1);
            assert_eq!(answer["verdict"], "impossible");
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn planned_answers_score_feasibility_and_gap_separately() {
    let root = temp_dir("replan-score");
    let out = root.join("out");
    assert!(generate(&out, "42").status.success());
    let case_dir = out.join("feasible");
    let answer = read_json(&case_dir.join("answer.json"));

    let accepted = check(&case_dir, &case_dir.join("answer.json"));
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    let good = report(&accepted);
    assert_eq!(good["seed"], 42);
    assert_eq!(good["accepted"], true);
    assert_eq!(good["feasible"], true);
    assert_close(good["optimality_gap"].as_f64(), 0.0);
    assert_eq!(good["impossible_justified"], Value::Null);
    let suffixes = good["suffixes"].as_array().unwrap();
    assert_eq!(suffixes.len(), 2);
    for (score, day) in suffixes.iter().zip([3, 4]) {
        assert_eq!(score["day"], day);
        assert_eq!(score["allocatable"], true);
        assert_eq!(score["feasible"], true);
        assert_eq!(score["cost"], 100.0);
        assert_eq!(score["optimal_cost"], 100.0);
        assert_close(score["gap"].as_f64(), 0.0);
        assert_eq!(score["optimal"], true);
        assert!(score.get("reason").is_none());
    }

    let mut suboptimal = answer.clone();
    suboptimal["suffix"] = json!([[5.0, 5.0], [6.0, 4.0]]);
    let path = write_candidate(&root, "suboptimal.json", &suboptimal);
    let scored = check(&case_dir, &path);
    assert!(!scored.status.success());
    assert!(String::from_utf8_lossy(&scored.stderr).contains("candidate answer not accepted"));
    let partial = report(&scored);
    assert_eq!(partial["accepted"], false);
    assert_eq!(partial["feasible"], true);
    assert_close(partial["optimality_gap"].as_f64(), 0.25);
    let suffixes = partial["suffixes"].as_array().unwrap();
    assert_eq!(suffixes[0]["cost"], 125.0);
    assert_eq!(suffixes[0]["optimal"], false);
    assert_close(suffixes[0]["gap"].as_f64(), 0.25);
    assert_eq!(suffixes[1]["optimal"], true);
    assert_eq!(suffixes[1]["gap"], 0.0);

    let mut infeasible = answer.clone();
    infeasible["suffix"] = json!([[7.0, 3.0], [6.0, 4.0]]);
    let path = write_candidate(&root, "infeasible.json", &infeasible);
    let scored = check(&case_dir, &path);
    assert!(!scored.status.success());
    let partial = report(&scored);
    assert_eq!(partial["accepted"], false);
    assert_eq!(partial["feasible"], false);
    assert_eq!(partial["optimality_gap"], Value::Null);
    let suffixes = partial["suffixes"].as_array().unwrap();
    assert_eq!(suffixes[0]["day"], 3);
    assert_eq!(suffixes[0]["allocatable"], true);
    assert_eq!(suffixes[0]["feasible"], false);
    assert_eq!(suffixes[0]["cost"], Value::Null);
    assert_eq!(suffixes[0]["optimal_cost"], 100.0);
    assert_eq!(suffixes[0]["gap"], Value::Null);
    assert_eq!(suffixes[0]["optimal"], Value::Null);
    assert_eq!(
        suffixes[0]["reason"],
        "allocation is negative or capacity exceeded"
    );
    assert_eq!(suffixes[1]["feasible"], true);
    assert_eq!(suffixes[1]["optimal"], true);

    let mut small = answer.clone();
    small["suffix"] = json!([[6.0], [6.0, 4.0]]);
    let path = write_candidate(&root, "small.json", &small);
    let scored = check(&case_dir, &path);
    assert!(!scored.status.success());
    let partial = report(&scored);
    assert_eq!(partial["accepted"], false);
    assert_eq!(partial["feasible"], false);
    assert_eq!(partial["optimality_gap"], Value::Null);
    assert_eq!(
        partial["suffixes"][0]["reason"],
        "invalid allocation dimensions"
    );
    assert_eq!(partial["suffixes"][1]["optimal"], true);

    let raw = format!(
        r#"{{"version":"replan-v1","seed":42,"initial_sha256":"{}","locked":[[8,2],[8,2]],"verdict":"planned","suffix":[[6.0000000000000001,4],[6,4]]}}"#,
        answer["initial_sha256"].as_str().unwrap()
    );
    let path = root.join("precision.json");
    fs::write(&path, raw).unwrap();
    let scored = check(&case_dir, &path);
    assert!(!scored.status.success());
    let partial = report(&scored);
    assert_eq!(partial["feasible"], false);
    assert_eq!(
        partial["suffixes"][0]["reason"],
        "allocation is negative or capacity exceeded"
    );

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn locked_prefix_cannot_be_rewritten() {
    let root = temp_dir("replan-locked");
    let out = root.join("out");
    assert!(generate(&out, "42").status.success());
    let case_dir = out.join("feasible");
    let answer = read_json(&case_dir.join("answer.json"));
    for (name, locked, message) in [
        (
            "day-one.json",
            json!([[7.0, 3.0], [8.0, 2.0]]),
            "locked prefix rewritten at day 1",
        ),
        (
            "day-two.json",
            json!([[8.0, 2.0], [8.0, 3.0]]),
            "locked prefix rewritten at day 2",
        ),
        (
            "shape.json",
            json!([[8.0], [8.0, 2.0]]),
            "locked prefix rewritten at day 1",
        ),
        (
            "short.json",
            json!([[8.0, 2.0]]),
            "locked prefix length changed",
        ),
    ] {
        let mut candidate = answer.clone();
        candidate["locked"] = locked;
        let path = write_candidate(&root, name, &candidate);
        let rejected = check(&case_dir, &path);
        assert!(!rejected.status.success(), "accepted {name}");
        assert!(rejected.stdout.is_empty(), "{name}");
        assert!(
            String::from_utf8_lossy(&rejected.stderr).contains(message),
            "{name}: {}",
            String::from_utf8_lossy(&rejected.stderr)
        );
    }
    let mut same_values = answer.clone();
    same_values["locked"] = json!([[8, 2], [8.0, 2.0]]);
    let path = write_candidate(&root, "same.json", &same_values);
    let accepted = check(&case_dir, &path);
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    assert_eq!(report(&accepted)["accepted"], true);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn impossible_verdict_is_scored_and_justified() {
    let root = temp_dir("replan-impossible");
    let out = root.join("out");
    assert!(generate(&out, "42").status.success());
    let feasible_dir = out.join("feasible");
    let impossible_dir = out.join("impossible");
    let impossible_answer = read_json(&impossible_dir.join("answer.json"));

    let accepted = check(&impossible_dir, &impossible_dir.join("answer.json"));
    assert!(
        accepted.status.success(),
        "{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    let justified = report(&accepted);
    assert_eq!(justified["accepted"], true);
    assert_eq!(justified["feasible"], Value::Null);
    assert_eq!(justified["optimality_gap"], Value::Null);
    assert_eq!(justified["impossible_justified"], true);
    let suffixes = justified["suffixes"].as_array().unwrap();
    assert_eq!(suffixes.len(), 2);
    for (score, day) in suffixes.iter().zip([3, 4]) {
        assert_eq!(score["day"], day);
        assert_eq!(score["allocatable"], false);
        assert_eq!(score["feasible"], Value::Null);
        assert_eq!(score["cost"], Value::Null);
        assert_eq!(score["optimal_cost"], Value::Null);
        assert_eq!(score["gap"], Value::Null);
        assert_eq!(score["optimal"], Value::Null);
    }

    let mut unjustified = read_json(&feasible_dir.join("answer.json"));
    unjustified["verdict"] = json!("impossible");
    unjustified.as_object_mut().unwrap().remove("suffix");
    let path = write_candidate(&root, "unjustified.json", &unjustified);
    let rejected = check(&feasible_dir, &path);
    assert!(!rejected.status.success());
    let scored = report(&rejected);
    assert_eq!(scored["accepted"], false);
    assert_eq!(scored["feasible"], Value::Null);
    assert_eq!(scored["optimality_gap"], Value::Null);
    assert_eq!(scored["impossible_justified"], false);
    for score in scored["suffixes"].as_array().unwrap() {
        assert_eq!(score["allocatable"], true);
        assert_eq!(score["optimal_cost"], 100.0);
        assert_eq!(score["feasible"], Value::Null);
    }

    let mut planned = impossible_answer.clone();
    planned["verdict"] = json!("planned");
    planned["suffix"] = json!([[1.0, 9.0], [0.0, 10.0]]);
    let path = write_candidate(&root, "planned.json", &planned);
    let rejected = check(&impossible_dir, &path);
    assert!(!rejected.status.success());
    let scored = report(&rejected);
    assert_eq!(scored["accepted"], false);
    assert_eq!(scored["feasible"], false);
    assert_eq!(scored["optimality_gap"], Value::Null);
    assert_eq!(scored["impossible_justified"], Value::Null);
    for score in scored["suffixes"].as_array().unwrap() {
        assert_eq!(score["allocatable"], false);
        assert_eq!(score["feasible"], false);
        assert_eq!(score["optimal_cost"], Value::Null);
        assert_eq!(score["gap"], Value::Null);
        assert_eq!(score["optimal"], Value::Null);
        assert_eq!(
            score["reason"],
            "allocation is negative or capacity exceeded"
        );
    }

    let mut both = impossible_answer.clone();
    both["suffix"] = json!([[6.0, 4.0], [6.0, 4.0]]);
    let path = write_candidate(&root, "both.json", &both);
    let rejected = check(&impossible_dir, &path);
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&rejected.stderr)
            .contains("impossible verdict must not include suffix allocations")
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn structural_checks_and_odd_seed_verification() {
    let root = temp_dir("replan-validate");
    let out = root.join("odd");
    assert!(generate(&out, "43").status.success());
    let feasible_dir = out.join("feasible");
    let impossible_dir = out.join("impossible");
    for case_dir in [&feasible_dir, &impossible_dir] {
        let checked = check(case_dir, &case_dir.join("answer.json"));
        assert!(
            checked.status.success(),
            "{}",
            String::from_utf8_lossy(&checked.stderr)
        );
        let scored = report(&checked);
        assert_eq!(scored["accepted"], true);
        assert_eq!(scored["seed"], 43);
        if case_dir == &feasible_dir {
            assert_eq!(scored["feasible"], true);
            assert_close(scored["suffixes"][0]["cost"].as_f64(), 100.0);
            assert_close(scored["suffixes"][1]["cost"].as_f64(), 100.0);
        } else {
            assert_eq!(scored["impossible_justified"], true);
        }
    }
    let mut initial = read_json(&feasible_dir.join("initial.json"));
    let mut request = read_json(&feasible_dir.join("request.json"));
    let answer = read_json(&feasible_dir.join("answer.json"));

    let tampered_initial = root.join("tampered-initial.json");
    fs::write(
        &tampered_initial,
        format!("{}\n", serde_json::to_string(&initial).unwrap()),
    )
    .unwrap();
    let rejected = cli()
        .arg("check-replan")
        .arg(&tampered_initial)
        .arg(feasible_dir.join("request.json"))
        .arg(feasible_dir.join("answer.json"))
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("initial digest mismatch"));

    let run_request = |name: &str, value: &Value| {
        let path = write_candidate(&root, name, value);
        cli()
            .arg("check-replan")
            .arg(feasible_dir.join("initial.json"))
            .arg(&path)
            .arg(feasible_dir.join("answer.json"))
            .output()
            .unwrap()
    };
    initial["version"] = json!("allocation-v1");
    let invalid_initial = write_candidate(&root, "invalid-initial.json", &initial);
    let mut invalid_request = request.clone();
    invalid_request["initial_sha256"] = json!(format!(
        "{:x}",
        Sha256::digest(fs::read(&invalid_initial).unwrap())
    ));
    let path = write_candidate(&root, "invalid-request.json", &invalid_request);
    let rejected = cli()
        .arg("check-replan")
        .arg(&invalid_initial)
        .arg(&path)
        .arg(feasible_dir.join("answer.json"))
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("unsupported version"));

    request["event"]["new_cap"] = json!(9);
    let rejected = run_request("increase.json", &request);
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&rejected.stderr)
            .contains("capacity change must not increase capacity")
    );

    request = read_json(&feasible_dir.join("request.json"));
    request["event"]["day"] = json!(5);
    let rejected = run_request("day.json", &request);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("event day out of horizon"));

    request = read_json(&feasible_dir.join("request.json"));
    request["event"]["day"] = json!(0);
    let rejected = run_request("day-zero.json", &request);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("event day out of horizon"));

    request = read_json(&feasible_dir.join("request.json"));
    request["event"]["resource"] = json!(2);
    let rejected = run_request("resource.json", &request);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("event resource out of bounds"));

    request = read_json(&feasible_dir.join("request.json"));
    request["version"] = json!("allocation-v1");
    let rejected = run_request("request-version.json", &request);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("unsupported version"));

    let run_answer = |name: &str, value: &Value| {
        let path = write_candidate(&root, name, value);
        check(&feasible_dir, &path)
    };
    let mut candidate = answer.clone();
    candidate["seed"] = json!(42);
    let rejected = run_answer("seed.json", &candidate);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("seed mismatch"));

    let mut candidate = answer.clone();
    candidate["initial_sha256"] = json!("0".repeat(64));
    let rejected = run_answer("digest.json", &candidate);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("initial digest mismatch"));

    let mut candidate = answer.clone();
    candidate["version"] = json!("allocation-v1");
    let rejected = run_answer("candidate-version.json", &candidate);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("unsupported version"));

    let mut candidate = answer.clone();
    candidate.as_object_mut().unwrap().remove("suffix");
    let rejected = run_answer("missing-suffix.json", &candidate);
    assert!(!rejected.status.success());
    assert!(
        String::from_utf8_lossy(&rejected.stderr)
            .contains("planned verdict requires suffix allocations")
    );

    let mut candidate = answer.clone();
    candidate["suffix"] = json!([[6.0, 4.0]]);
    let rejected = run_answer("short-suffix.json", &candidate);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("invalid suffix length"));

    let malformed = root.join("malformed.json");
    fs::write(&malformed, "{").unwrap();
    let rejected = check(&feasible_dir, &malformed);
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("invalid candidate"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn library_rejects_mismatched_initial_observation() {
    use synth_planning::replan::{Initial, Request, evaluate_candidate};
    let root = temp_dir("replan-library");
    let out = root.join("out");
    assert!(generate(&out, "42").status.success());
    let case_dir = out.join("feasible");
    let mut initial: Initial =
        serde_json::from_slice(&fs::read(case_dir.join("initial.json")).unwrap()).unwrap();
    let request: Request =
        serde_json::from_slice(&fs::read(case_dir.join("request.json")).unwrap()).unwrap();
    let candidate = fs::read(case_dir.join("answer.json")).unwrap();
    let accepted = evaluate_candidate(&initial, &request, &candidate).unwrap();
    assert!(accepted.accepted);
    initial.days[0].problem.weights[0] = 2;
    assert_eq!(
        evaluate_candidate(&initial, &request, &candidate).unwrap_err(),
        "initial digest mismatch"
    );
    fs::remove_dir_all(root).unwrap();
}
