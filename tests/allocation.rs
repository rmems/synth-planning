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
    fs::write(dir.join("public.json"), public).unwrap();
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
    let bad = check("[8,2]");
    assert!(!bad.status.success() && bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("capacity exceeded"));
    fs::remove_dir_all(dir).unwrap();
}
