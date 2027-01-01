use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{env, error::Error, fs, io::Write, path::Path};
use synth_planning::replan::{Day, Event, Initial, REPLAN_VERSION, Request, evaluate_candidate};
use synth_planning::{Problem, VERSION, decimal_within_cap};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Public {
    version: String,
    seed: u64,
    problem: Problem,
}

#[derive(Serialize)]
struct Answer {
    version: &'static str,
    seed: u64,
    problem_sha256: String,
    allocation: Vec<f64>,
    cost: f64,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write_new(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(contents)
}

fn generate(dir: &Path, seed: u64) -> Result<(), Box<dyn Error>> {
    let mut problem = Problem {
        demand: 10,
        weights: vec![1, 4],
        caps: vec![6, 10],
    };
    if seed % 2 == 1 {
        problem.weights.reverse();
        problem.caps.reverse();
    }
    let allocation = problem.solve()?;
    let cost = problem.evaluate(&allocation)?.cost;
    let public = serde_json::to_vec(&Public {
        version: VERSION.into(),
        seed,
        problem,
    })?;
    let answer = serde_json::to_vec(&Answer {
        version: VERSION,
        seed,
        problem_sha256: digest(&public),
        allocation,
        cost,
    })?;
    fs::create_dir(dir).map_err(|e| {
        std::io::Error::new(
            e.kind(),
            format!(
                "cannot create fresh output directory {}: {e}",
                dir.display()
            ),
        )
    })?;
    write_new(&dir.join("problem.json"), &public)?;
    write_new(&dir.join("answer.json"), &answer)?;
    let sums = format!(
        "{}  problem.json\n{}  answer.json\n",
        digest(&public),
        digest(&answer)
    );
    write_new(&dir.join("SHA256SUMS"), sums.as_bytes())?;
    Ok(())
}

fn read_allocation(candidate: &str, problem: &Problem) -> Result<Vec<f64>, Box<dyn Error>> {
    let values: Vec<serde_json::Number> = serde_json::from_str(candidate)?;
    if values.len() != problem.caps.len() {
        return Err("invalid allocation dimensions".into());
    }
    values
        .iter()
        .zip(&problem.caps)
        .map(|(value, &cap)| {
            if !decimal_within_cap(&value.to_string(), cap) {
                return Err("allocation is negative or capacity exceeded".into());
            }
            value
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| "allocation is not finite".into())
        })
        .collect()
}

fn generate_replan(dir: &Path, seed: u64) -> Result<(), Box<dyn Error>> {
    let mut weights = vec![1, 4];
    let mut caps = vec![8, 8];
    if seed % 2 == 1 {
        weights.reverse();
        caps.reverse();
    }
    let cheap = weights
        .iter()
        .position(|&weight| weight == 1)
        .ok_or("fixture requires a unit-weight resource")?;
    let event_day = 3;
    let days: Vec<Day> = (1..=4)
        .map(|day| Day {
            day,
            problem: Problem {
                demand: 10,
                weights: weights.clone(),
                caps: caps.clone(),
            },
        })
        .collect();
    let initial = Initial {
        version: REPLAN_VERSION.into(),
        seed,
        days,
    };
    initial.validate()?;
    let initial_bytes = serde_json::to_vec(&initial)?;
    let initial_sha256 = digest(&initial_bytes);
    let mut locked = Vec::new();
    for day in &initial.days[..event_day as usize - 1] {
        locked.push(day.problem.solve()?);
    }
    fs::create_dir(dir).map_err(|error| {
        std::io::Error::new(
            error.kind(),
            format!(
                "cannot create fresh output directory {}: {error}",
                dir.display()
            ),
        )
    })?;
    for (case, new_cap) in [("feasible", 6), ("impossible", 1)] {
        let request = Request {
            version: REPLAN_VERSION.into(),
            seed,
            initial_sha256: initial_sha256.clone(),
            event: Event {
                day: event_day,
                resource: cheap,
                new_cap,
            },
            locked: locked.clone(),
        };
        request.validate(&initial)?;
        let answer = request.ground_truth(&initial)?;
        let case_dir = dir.join(case);
        fs::create_dir(&case_dir)?;
        let request_bytes = serde_json::to_vec(&request)?;
        let answer_bytes = serde_json::to_vec(&answer)?;
        write_new(&case_dir.join("initial.json"), &initial_bytes)?;
        write_new(&case_dir.join("request.json"), &request_bytes)?;
        write_new(&case_dir.join("answer.json"), &answer_bytes)?;
        let sums = format!(
            "{}  initial.json\n{}  request.json\n{}  answer.json\n",
            digest(&initial_bytes),
            digest(&request_bytes),
            digest(&answer_bytes)
        );
        write_new(&case_dir.join("SHA256SUMS"), sums.as_bytes())?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [cmd, dir, seed] if cmd == "generate" => {
            let seed = seed.to_str().ok_or("seed must be valid UTF-8")?.parse()?;
            generate(Path::new(dir), seed)
        }
        [cmd, file, candidate] if cmd == "check" => {
            let public: Public = serde_json::from_slice(&fs::read(file)?)?;
            if public.version != VERSION {
                return Err("unsupported version".into());
            }
            let candidate = candidate.to_str().ok_or("candidate must be valid UTF-8")?;
            let x = read_allocation(candidate, &public.problem)?;
            let score = public.problem.evaluate(&x)?;
            println!("{}", serde_json::to_string(&score)?);
            Ok(())
        }
        [cmd, dir, seed] if cmd == "generate-replan" => {
            let seed = seed.to_str().ok_or("seed must be valid UTF-8")?.parse()?;
            generate_replan(Path::new(dir), seed)
        }
        [cmd, initial_path, request_path, candidate_path] if cmd == "check-replan" => {
            let initial_bytes = fs::read(initial_path)?;
            let initial: Initial = serde_json::from_slice(&initial_bytes)?;
            let request: Request = serde_json::from_slice(&fs::read(request_path)?)?;
            if digest(&initial_bytes) != request.initial_sha256 {
                return Err("initial digest mismatch".into());
            }
            let report = evaluate_candidate(&initial, &request, &fs::read(candidate_path)?)
                .map_err(std::io::Error::other)?;
            println!("{}", serde_json::to_string(&report)?);
            if !report.accepted {
                return Err("candidate answer not accepted".into());
            }
            Ok(())
        }
        _ => Err("usage: synth-planning generate NEW_DIR SEED | check PROBLEM_JSON '[6,4]' | generate-replan NEW_DIR SEED | check-replan INITIAL_JSON REQUEST_JSON CANDIDATE_JSON".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::write_new;
    use synth_planning::decimal_within_cap;

    #[test]
    fn exclusive_writer_preserves_existing_file() {
        let dir = std::env::temp_dir().join(format!(
            "planning-exclusive-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("output");
        std::fs::write(&path, b"sentinel").unwrap();
        assert_eq!(
            write_new(&path, b"replacement").unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"sentinel");
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn decimal_comparison_matches_integer_oracle() {
        for units in -20_i64..=200 {
            for scale in 0..=3 {
                let divisor = 10_i64.pow(scale);
                let magnitude = units.unsigned_abs();
                let token = format!(
                    "{}{}.{}",
                    if units < 0 { "-" } else { "" },
                    magnitude / divisor as u64,
                    format_args!(
                        "{:0width$}",
                        magnitude % divisor as u64,
                        width = scale as usize
                    )
                );
                // Scale zero uses an equivalent integer token, avoiding an empty fraction.
                let token = if scale == 0 { units.to_string() } else { token };
                for cap in 0..=20_u32 {
                    assert_eq!(
                        decimal_within_cap(&token, cap),
                        units >= 0 && units <= i64::from(cap) * divisor,
                        "{token} cap {cap}"
                    );
                }
            }
        }
        for token in ["0", "-0.0", "0e-999", "6e0", "60e-1"] {
            assert!(decimal_within_cap(token, 6));
        }
        for token in ["1e-400", "-1e-400"] {
            assert!(!decimal_within_cap(token, 0));
        }
        assert!(!decimal_within_cap("6.0000000000000001", 6));
        assert!(decimal_within_cap("5.9999999999999999", 6));
    }
}
