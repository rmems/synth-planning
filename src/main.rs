use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{env, error::Error, fs, path::Path};
use synth_planning::{Problem, VERSION};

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
    fs::create_dir(dir)?;
    fs::write(dir.join("problem.json"), &public)?;
    fs::write(dir.join("answer.json"), &answer)?;
    fs::write(
        dir.join("SHA256SUMS"),
        format!(
            "{}  problem.json\n{}  answer.json\n",
            digest(&public),
            digest(&answer)
        ),
    )?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, dir, seed] if cmd == "generate" => generate(Path::new(dir), seed.parse()?),
        [cmd, file, candidate] if cmd == "check" => {
            let public: Public = serde_json::from_slice(&fs::read(file)?)?;
            if public.version != VERSION {
                return Err("unsupported version".into());
            }
            let x: Vec<f64> = serde_json::from_str(candidate)?;
            let score = public.problem.evaluate(&x)?;
            println!("{}", serde_json::to_string(&score)?);
            Ok(())
        }
        _ => Err("usage: synth-planning generate NEW_DIR SEED | check PROBLEM_JSON '[6,4]'".into()),
    }
}
