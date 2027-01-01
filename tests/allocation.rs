use synth_planning::Problem;

#[test]
fn feasibility_precedes_scoring() {
    let p = Problem {
        demand: 10,
        weights: vec![1, 4],
        caps: vec![6, 10],
    };
    assert_eq!(p.solve().unwrap(), [6., 4.]);
    let best = p.evaluate(&[6., 4.]).unwrap();
    assert_eq!(best.cost, 100.);
    assert!(best.optimal);
    assert!(!p.evaluate(&[5., 5.]).unwrap().optimal);
    assert_eq!(p.evaluate(&[8., 2.]), Err("capacity exceeded"));
    assert_eq!(
        p.feasible(&[6., 4., 0.]),
        Err("invalid allocation dimensions")
    );
    let sign_case = Problem {
        demand: 10,
        weights: vec![1, 4],
        caps: vec![6, 11],
    };
    assert_eq!(
        sign_case.feasible(&[-1., 11.]),
        Err("expected finite nonnegative allocation")
    );
    for x in [
        &[10.][..],
        &[5., 4.],
        &[-1., 11.],
        &[f64::NAN, 0.],
        &[0., f64::INFINITY],
    ] {
        assert!(p.evaluate(x).is_err());
    }
    assert!(Problem { caps: vec![6], ..p }.solve().is_err());
}

#[test]
fn multiple_caps_fractional_and_free_shares() {
    let mut p = Problem {
        demand: 12,
        weights: vec![0, 1, 2, 3, 3],
        caps: vec![1, 2, 2, 10, 10],
    };
    assert_eq!(p.solve().unwrap(), [1., 2., 2., 3.5, 3.5]);
    p.demand = 26;
    assert!(p.solve().is_err());
    p.demand = 0;
    assert_eq!(p.solve().unwrap(), [0.; 5]);
}

#[test]
fn replay_and_check_without_answer() {
    use sha2::{Digest, Sha256};
    use std::{fs, process::Command};
    let cli = || Command::new(env!("CARGO_BIN_EXE_synth-planning"));
    let dir = std::env::temp_dir().join(format!(
        "planning-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    for name in ["one", "two"] {
        assert!(
            cli()
                .current_dir(&dir)
                .args(["generate", name, "42"])
                .status()
                .unwrap()
                .success()
        );
    }
    #[cfg(unix)]
    {
        use std::{ffi::OsString, os::unix::ffi::OsStringExt};
        let invalid = OsString::from_vec(vec![0xff]);
        let bad_seed = cli()
            .arg("generate")
            .arg(dir.join("other"))
            .arg(&invalid)
            .output()
            .unwrap();
        assert!(!bad_seed.status.success());
        assert!(String::from_utf8_lossy(&bad_seed.stderr).contains("seed must be valid UTF-8"));
        assert!(!String::from_utf8_lossy(&bad_seed.stderr).contains("panicked"));
        let bad_candidate = cli()
            .arg("check")
            .arg(dir.join("one/problem.json"))
            .arg(&invalid)
            .output()
            .unwrap();
        assert!(!bad_candidate.status.success());
        assert!(
            String::from_utf8_lossy(&bad_candidate.stderr)
                .contains("candidate must be valid UTF-8")
        );
        assert!(!String::from_utf8_lossy(&bad_candidate.stderr).contains("panicked"));
    }
    let odd = cli()
        .current_dir(&dir)
        .args(["generate", "odd", "18446744073709551615"])
        .output()
        .unwrap();
    assert!(
        odd.status.success(),
        "{}",
        String::from_utf8_lossy(&odd.stderr)
    );
    let odd_public: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("odd/problem.json")).unwrap()).unwrap();
    let odd_answer: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("odd/answer.json")).unwrap()).unwrap();
    assert_eq!(odd_public["seed"].as_u64(), Some(u64::MAX));
    assert_eq!(odd_answer["seed"].as_u64(), Some(u64::MAX));
    assert_eq!(odd_public["problem"]["weights"], serde_json::json!([4, 1]));
    assert_eq!(odd_public["problem"]["caps"], serde_json::json!([10, 6]));
    assert_eq!(odd_answer["allocation"], serde_json::json!([4.0, 6.0]));
    let mut sums = String::new();
    for file in ["problem.json", "answer.json"] {
        let data = fs::read(dir.join("one").join(file)).unwrap();
        assert_eq!(data, fs::read(dir.join("two").join(file)).unwrap());
        sums.push_str(&format!("{:x}  {file}\n", Sha256::digest(&data)));
    }
    assert_eq!(
        fs::read_to_string(dir.join("one/SHA256SUMS")).unwrap(),
        sums
    );
    let public = fs::read_to_string(dir.join("one/problem.json")).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&public).unwrap(),
        serde_json::json!({"version":"allocation-v1","seed":42,"problem":{"demand":10,"weights":[1,4],"caps":[6,10]}})
    );
    let answer: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("one/answer.json")).unwrap()).unwrap();
    assert_eq!(answer["version"], "allocation-v1");
    assert_eq!(answer["seed"], 42);
    assert_eq!(
        answer["problem_sha256"],
        format!("{:x}", Sha256::digest(public.as_bytes()))
    );
    assert_eq!(answer["allocation"], serde_json::json!([6.0, 4.0]));
    assert_eq!(answer["cost"], 100.0);
    fs::write(dir.join("public.json"), &public).unwrap();
    let check = |x: &str| {
        cli()
            .current_dir(&dir)
            .args(["check", "public.json", x])
            .output()
            .unwrap()
    };
    let good = check("[6,4]");
    assert!(good.status.success());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&good.stdout).unwrap(),
        serde_json::json!({"cost":100.0,"optimal":true})
    );
    for input in ["[6.0000000000000001,4]", "[-1e-400,10]", "[6.0000001e0,4]"] {
        let rejected = check(input);
        assert!(!rejected.status.success(), "accepted {input}");
        assert!(rejected.stdout.is_empty());
    }
    assert!(check("[6.0000000000000000,4]").status.success());
    assert!(check("[0.1,9.9]").status.success());
    let original_answer = fs::read(dir.join("one/answer.json")).unwrap();
    let original_sums = fs::read(dir.join("one/SHA256SUMS")).unwrap();
    let existing = cli()
        .current_dir(&dir)
        .args(["generate", "one", "42"])
        .output()
        .unwrap();
    assert!(!existing.status.success());
    assert!(String::from_utf8_lossy(&existing.stderr).contains("fresh output directory"));
    assert_eq!(
        fs::read(dir.join("one/problem.json")).unwrap(),
        public.as_bytes()
    );
    assert_eq!(
        fs::read(dir.join("one/answer.json")).unwrap(),
        original_answer
    );
    assert_eq!(fs::read(dir.join("one/SHA256SUMS")).unwrap(), original_sums);
    fs::write(dir.join("zero.json"), r#"{"version":"allocation-v1","seed":0,"problem":{"demand":1,"weights":[1,1],"caps":[0,1]}}"#).unwrap();
    let zero = cli()
        .current_dir(&dir)
        .args(["check", "zero.json", "[1e-400,1]"])
        .output()
        .unwrap();
    assert!(!zero.status.success());
    let bad = check("[8,2]");
    assert!(!bad.status.success() && bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("capacity exceeded"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn many_equal_weights_remain_feasible_and_optimal() {
    for (demand, size, weight, cap) in [
        (10_240_000, 10_000, 3, 2_048),
        (u32::MAX, 1_000, 1, u32::MAX),
    ] {
        let p = Problem {
            demand,
            weights: vec![weight; size],
            caps: vec![cap; size],
        };
        let result = p.solve().unwrap();
        assert!(p.feasible(&result).is_ok());
        assert!(p.evaluate(&result).unwrap().optimal);
        if demand == 10_240_000 {
            assert!(result.iter().all(|&v| v == 1024.0));
            let score = p.evaluate(&vec![1024.0; size]).unwrap();
            assert!(score.optimal);
            assert_eq!(score.cost, 31_457_280_000.0);
        }
    }
}

#[test]
fn many_varied_weights_with_saturation_stay_feasible() {
    let n = 10_000;
    let p = Problem {
        demand: 1_000_000_000,
        weights: (0..n).map(|i| i % 997 + 1).collect(),
        caps: vec![1_000_000; n as usize],
    };
    let result = p.solve().unwrap();
    assert!(p.feasible(&result).is_ok());
    assert!(p.evaluate(&result).unwrap().optimal);
    assert!(result.contains(&1_000_000.0));
    let reversed = Problem {
        demand: p.demand,
        weights: p.weights.iter().rev().copied().collect(),
        caps: p.caps.iter().rev().copied().collect(),
    };
    let reversed_result = reversed.solve().unwrap();
    let forward_cost = p.evaluate(&result).unwrap().cost;
    let reverse_cost = reversed.evaluate(&reversed_result).unwrap().cost;
    assert!((forward_cost - reverse_cost).abs() <= forward_cost * 1e-12);
    let free_index = result.iter().position(|&x| x < 1_000_000.0).unwrap();
    let level = f64::from(p.weights[free_index]) * result[free_index];
    for (&weight, &value) in p.weights.iter().zip(&result) {
        let marginal = f64::from(weight) * value;
        if value == 1_000_000.0 {
            assert!(marginal <= level * (1.0 + 1e-12));
        } else {
            assert!((marginal - level).abs() <= level * 1e-12);
        }
    }
}

#[cfg(unix)]
#[test]
fn cli_handles_non_utf8_paths_when_supported() {
    use std::{ffi::OsString, fs, os::unix::ffi::OsStringExt, process::Command};
    let root = std::env::temp_dir().join(format!(
        "planning-ospath-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let dir = root.join(OsString::from_vec(vec![b'p', 0xff]));
    // Probe the actual temp filesystem before testing the CLI. APFS can
    // reject invalid UTF-8 with EINVAL or EILSEQ (92 on Darwin).
    match fs::create_dir(&dir) {
        Ok(()) => fs::remove_dir(&dir).unwrap(),
        Err(err)
            if err.kind() == std::io::ErrorKind::InvalidInput
                || (cfg!(target_vendor = "apple") && err.raw_os_error() == Some(92)) =>
        {
            eprintln!("Skipping non-UTF-8 path round-trip: {err}");
            fs::remove_dir(root).unwrap();
            return;
        }
        Err(err) => panic!("failed to probe non-UTF-8 directory: {err}"),
    }
    let cli = || Command::new(env!("CARGO_BIN_EXE_synth-planning"));
    let generated = cli().arg("generate").arg(&dir).arg("42").output().unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let checked = cli()
        .arg("check")
        .arg(dir.join("problem.json"))
        .arg("[6,4]")
        .output()
        .unwrap();
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    fs::remove_dir_all(root).unwrap();
}
