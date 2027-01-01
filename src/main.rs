use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{env, error::Error, fs, io::Write, path::Path};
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

// Compare the original JSON decimal to an integer cap before f64 rounding.
fn decimal_within_cap(token: &str, cap: u32) -> bool {
    let (negative, unsigned) = match token.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, token),
    };
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => {
            let exp = exponent.parse::<i64>().unwrap_or_else(|_| {
                if exponent.starts_with('-') {
                    i64::MIN
                } else {
                    i64::MAX
                }
            });
            (mantissa, exp)
        }
        None => (unsigned, 0),
    };
    let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{integer}{fraction}");
    let significant = digits.trim_start_matches('0');
    if significant.is_empty() {
        return true;
    }
    if negative || cap == 0 {
        return false;
    }
    let magnitude = (significant.len() as i64)
        .saturating_sub(fraction.len() as i64)
        .saturating_add(exponent);
    let cap_text = cap.to_string();
    match magnitude.cmp(&(cap_text.len() as i64)) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Greater => false,
        std::cmp::Ordering::Equal => {
            for (index, cap_digit) in cap_text.bytes().enumerate() {
                let digit = significant.as_bytes().get(index).copied().unwrap_or(b'0');
                if digit != cap_digit {
                    return digit < cap_digit;
                }
            }
            significant.as_bytes()[cap_text.len().min(significant.len())..]
                .iter()
                .all(|&d| d == b'0')
        }
    }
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
        _ => Err("usage: synth-planning generate NEW_DIR SEED | check PROBLEM_JSON '[6,4]'".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::{decimal_within_cap, write_new};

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
