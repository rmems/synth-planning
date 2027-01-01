use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use synth_planning::benchmark::{aggregate_metrics, replay_bundle, run_benchmark, POLICY_NAMES};
use synth_planning::generator::{BenchConfig, GENERATOR_REVISION};

const USAGE: &str = "synth-planning — seeded replanning benchmark

USAGE:
  synth-planning benchmark [--seed <u64>] [--families <n>] [--variants <n>] [--out <dir>]
  synth-planning replay --bundle <dir>
  synth-planning --version
  synth-planning --help

COMMANDS:
  benchmark   Generate families and variants, evaluate greedy/repair/exact policies,
              and write the reproducible research bundle (tasks, solutions, metrics, manifest).
  replay      Replay a bundle offline: verify input hashes, task invariants, locked prefixes,
              overlap audit, stored solutions, and metrics.

DEFAULTS:
  seed=3003 families=12 variants=4 out=bundles/rm-3003
";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {}", error);
            ExitCode::FAILURE
        }
    }
}

fn next_value<'a>(args: &'a [String], index: &mut usize, flag: &str) -> Result<&'a str, String> {
    *index += 1;
    args.get(*index)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("missing value for {}", flag))
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(command) = args.first().map(|s| s.as_str()) else {
        print!("{}", USAGE);
        return Ok(());
    };

    match command {
        "--help" | "-h" | "help" => {
            print!("{}", USAGE);
            Ok(())
        }
        "--version" | "-V" | "version" => {
            println!("{}", GENERATOR_REVISION);
            Ok(())
        }
        "benchmark" => {
            let mut cfg = BenchConfig::default();
            let mut out = PathBuf::from("bundles/rm-3003");
            let mut index = 1;
            while index < args.len() {
                match args[index].as_str() {
                    "--seed" => {
                        let value = next_value(args, &mut index, "--seed")?;
                        cfg.seed = value
                            .parse::<u64>()
                            .map_err(|_| format!("invalid --seed '{}'", value))?;
                    }
                    "--families" => {
                        let value = next_value(args, &mut index, "--families")?;
                        cfg.families = value
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --families '{}'", value))?;
                    }
                    "--variants" => {
                        let value = next_value(args, &mut index, "--variants")?;
                        cfg.variants_per_family = value
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --variants '{}'", value))?;
                    }
                    "--out" => {
                        let value = next_value(args, &mut index, "--out")?;
                        out = PathBuf::from(value);
                    }
                    other => return Err(format!("unknown benchmark flag '{}'", other)),
                }
                index += 1;
            }
            if cfg.families == 0 || cfg.variants_per_family == 0 {
                return Err("--families and --variants must be positive".to_string());
            }
            let run = run_benchmark(&cfg, &out)?;
            print_summary(&run, &out);
            Ok(())
        }
        "replay" => {
            let mut bundle: Option<PathBuf> = None;
            let mut index = 1;
            while index < args.len() {
                match args[index].as_str() {
                    "--bundle" => {
                        let value = next_value(args, &mut index, "--bundle")?;
                        bundle = Some(PathBuf::from(value));
                    }
                    other => return Err(format!("unknown replay flag '{}'", other)),
                }
                index += 1;
            }
            let bundle = bundle.ok_or_else(|| "replay requires --bundle <dir>".to_string())?;
            let report = replay_bundle(&bundle)?;
            println!(
                "Replay {}: {} cases ({} public, {} private), {} policy outcomes checked",
                if report.ok() { "OK" } else { "FAILED" },
                report.cases_checked,
                report.public_cases,
                report.private_cases,
                report.policies_checked
            );
            if report.ok() {
                println!(
                    "Hashes, invariants, overlap audit, solutions, and metrics match the manifest."
                );
                Ok(())
            } else {
                for mismatch in &report.mismatches {
                    eprintln!("mismatch: {}", mismatch);
                }
                Err(format!(
                    "replay found {} mismatch(es)",
                    report.mismatches.len()
                ))
            }
        }
        other => Err(format!("unknown command '{}' (try --help)", other)),
    }
}

fn print_summary(run: &synth_planning::benchmark::BenchmarkRun, out: &std::path::Path) {
    let manifest = &run.manifest;
    println!("RM-3003 replanning policy benchmark");
    println!(
        "seed={} families={} (public={}, private={}) variants/family={} cases={} (public={}, private={}) skipped={}",
        manifest.seed,
        manifest.families_total,
        manifest.families_public,
        manifest.families_private,
        manifest.variants_per_family,
        manifest.cases_total,
        manifest.cases_public,
        manifest.cases_private,
        manifest.skipped_variants
    );
    let refs: Vec<&synth_planning::benchmark::CaseRecord> = run.records.iter().collect();
    let truth_feasible = run.records.iter().filter(|r| r.truth.feasible).count();
    let truth_infeasible = run.records.len() - truth_feasible;
    println!(
        "ground truth: feasible={} infeasible={} denominator={}",
        truth_feasible,
        truth_infeasible,
        run.records.len()
    );
    println!(
        "{:<8} {:>16} {:>14} {:>14} {:>12} {:>22}",
        "policy", "feasible/true", "mean abs gap", "max abs gap", "gap denom", "impossibility prec"
    );
    for policy in POLICY_NAMES {
        let m = aggregate_metrics(&refs, policy);
        let mean_gap = match m.cost_gap_abs_mean {
            Some(v) => format!("{:.3}", v),
            None => "-".to_string(),
        };
        let max_gap = match m.cost_gap_abs_max {
            Some(v) => v.to_string(),
            None => "-".to_string(),
        };
        let precision = match (m.impossibility_precision, m.impossibility_claims) {
            (Some(p), claims) => {
                format!("{:.3} ({}/{})", p, m.correct_impossibility_claims, claims)
            }
            (None, _) => "n/a (0/0)".to_string(),
        };
        println!(
            "{:<8} {:>16} {:>14} {:>14} {:>12} {:>22}",
            policy,
            format!("{}/{}", m.valid_feasible, m.feasibility_denominator),
            mean_gap,
            max_gap,
            m.cost_gap_denominator,
            precision
        );
    }
    println!(
        "overlap audit: family_overlaps={} instance_overlaps={} cross_split_family={} cross_split_instance={}",
        run.audit.family_overlaps,
        run.audit.instance_overlaps,
        run.audit.cross_split_family_overlaps,
        run.audit.cross_split_instance_overlaps
    );
    println!(
        "eligibility: release_eligible_cases={} training_eligible_cases={}",
        manifest.release_eligible_cases, manifest.training_eligible_cases
    );
    println!("bundle written to {}", out.display());
    println!(
        "replay offline with: cargo run --release -- replay --bundle {}",
        out.display()
    );
}
