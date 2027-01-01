//! Policy evaluation, metrics, reproducible research bundle writing, and offline replay.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use crate::generator::{
    audit_cases, audit_signatures, family_signature, generate_cases, generate_families,
    task_instance_signature, BaseFamily, BenchConfig, FamilyKind, OverlapAudit, Split,
    VariantReport, GENERATOR_REVISION, GENERATOR_VERSION,
};
use crate::json::{self, Json};
use crate::model::{ReplanInput, ReplanTask};
use crate::oracle::min_cost_oracle;
use crate::policies::{
    exact_policy, greedy_policy, repair_policy, verify_allocation, PolicyOutput,
};
use crate::sha256::sha256_hex;

pub const BUNDLE_VERSION: &str = "rm-3003.v1";
pub const POLICY_NAMES: [&str; 3] = ["greedy", "repair", "exact"];
pub const OFFLINE_COMMAND: &str = "cargo run --release -- replay --bundle bundles/rm-3003";

/// Keys that must never appear in public task inputs (solution-side data).
pub const FORBIDDEN_PUBLIC_KEYS: [&str; 11] = [
    "optimal_cost",
    "exact_cost",
    "solution",
    "solutions",
    "verdict",
    "suffix",
    "truth_feasible",
    "release_eligible",
    "training_eligible",
    "policy_outcomes",
    "policies",
];

pub const LIMITATIONS: [&str; 8] = [
    "Synthetic constraints only: resources are independent, suffix costs are separable quadratic weights, and the only disruption is a single-resource capacity loss at a dated period.",
    "Locked prefixes come from a deterministic marginal-cost nominal plan split across the horizon (remainder in earlier periods); other initial plan styles are out of scope.",
    "Exact optimality relies on integrality and separable convex quadratic cost (marginal-cost greedy); non-convex costs, precedence constraints, or multi-resource disruptions are out of scope.",
    "Constraint family kinds are disjoint across splits (public kinds: balanced, tight, skewed_cheap; held-out private kinds: exact_caps, weight_ties, wide_caps), so held-out metrics measure transfer to unseen constraint kinds with the same low-level generator mechanics.",
    "Only three deterministic policies are compared (greedy, repair, exact); no stochastic or learned policy is included, so cost gaps describe heuristic behavior, not state-of-the-art performance.",
    "Cost is scored on the post-event suffix only; locked-prefix cost is excluded consistently across policies and ground truth.",
    "Impossibility is defined as total remaining capacity below remaining demand; precision is undefined (null) when a policy makes no impossibility claims.",
    "Ground-truth optimality is cross-checked by an independent dynamic-programming oracle bounded to demand <= 100,000 units; larger demands fall back to the marginal-cost solver.",
];

/// Release eligibility rule (kept separate from training eligibility).
pub fn release_eligible(split: Split, overlap_free: bool) -> bool {
    split.is_public() && overlap_free
}

/// Training eligibility rule (kept separate from release eligibility).
pub fn training_eligible(split: Split, overlap_free: bool, held_out_family: bool) -> bool {
    split.is_public() && overlap_free && !held_out_family
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Truth {
    pub feasible: bool,
    pub optimal_cost: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PolicyOutcome {
    pub policy: String,
    pub verdict: String,
    pub allocation: Option<Vec<u64>>,
    pub justification: Option<String>,
    pub verified: bool,
    pub cost: Option<u64>,
    pub gap_abs: Option<u64>,
    pub gap_rel: Option<f64>,
    pub classification: String,
    pub errors: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CaseRecord {
    pub case_id: String,
    pub family_id: String,
    pub family_kind: String,
    pub family_signature: String,
    pub instance_signature: String,
    pub split: Split,
    pub release_eligible: bool,
    pub training_eligible: bool,
    pub task: ReplanTask,
    pub truth: Truth,
    pub policy_outcomes: Vec<PolicyOutcome>,
}

/// Ground truth for the post-event suffix problem, taken from an independent
/// dynamic-programming oracle (not from the exact policy under evaluation).
/// Demands above the oracle limit fall back to the verified exact solver.
pub fn ground_truth(input: &ReplanInput) -> Truth {
    let total_cap: u64 = input
        .remaining_caps
        .iter()
        .fold(0u64, |acc, cap| acc.saturating_add(*cap));
    if total_cap < input.remaining_demand {
        return Truth {
            feasible: false,
            optimal_cost: None,
        };
    }
    let cost = min_cost_oracle(
        &input.weights,
        &input.remaining_caps,
        input.remaining_demand,
    )
    .or_else(|| match exact_policy(input) {
        PolicyOutput::Allocation(alloc) => verify_allocation(input, &alloc).cost,
        PolicyOutput::Impossible { .. } => None,
    });
    Truth {
        feasible: true,
        optimal_cost: cost,
    }
}

fn run_policy(policy: &str, input: &ReplanInput) -> PolicyOutput {
    match policy {
        "greedy" => greedy_policy(input),
        "repair" => repair_policy(input),
        "exact" => exact_policy(input),
        other => PolicyOutput::Impossible {
            justification: format!("unknown policy '{}'", other),
        },
    }
}

fn score_policy(
    policy: &str,
    input: &ReplanInput,
    truth: &Truth,
    output: &PolicyOutput,
) -> PolicyOutcome {
    match output {
        PolicyOutput::Allocation(alloc) => {
            let verification = verify_allocation(input, alloc);
            if verification.valid {
                let cost = verification.cost;
                let (gap_abs, gap_rel) = match (cost, truth.optimal_cost) {
                    (Some(cost), Some(opt)) => {
                        let gap = cost.saturating_sub(opt);
                        let rel = if opt > 0 {
                            gap as f64 / opt as f64
                        } else {
                            0.0
                        };
                        (Some(gap), Some(rel))
                    }
                    _ => (None, None),
                };
                let classification = if truth.feasible {
                    "valid_feasible"
                } else {
                    "invalid_allocation"
                };
                PolicyOutcome {
                    policy: policy.to_string(),
                    verdict: "feasible".to_string(),
                    allocation: Some(alloc.clone()),
                    justification: None,
                    verified: true,
                    cost,
                    gap_abs,
                    gap_rel,
                    classification: classification.to_string(),
                    errors: verification.errors,
                }
            } else {
                PolicyOutcome {
                    policy: policy.to_string(),
                    verdict: "feasible".to_string(),
                    allocation: Some(alloc.clone()),
                    justification: None,
                    verified: false,
                    cost: None,
                    gap_abs: None,
                    gap_rel: None,
                    classification: "invalid_allocation".to_string(),
                    errors: verification.errors,
                }
            }
        }
        PolicyOutput::Impossible { justification } => {
            let classification = if truth.feasible {
                "false_impossible"
            } else {
                "true_impossible"
            };
            PolicyOutcome {
                policy: policy.to_string(),
                verdict: "impossible".to_string(),
                allocation: None,
                justification: Some(justification.clone()),
                verified: false,
                cost: None,
                gap_abs: None,
                gap_rel: None,
                classification: classification.to_string(),
                errors: Vec::new(),
            }
        }
    }
}

/// Evaluate one task against ground truth and all policies.
pub fn evaluate_case(
    task: &ReplanTask,
    split: Split,
    family_signature: &str,
    instance_signature: &str,
    overlap_free: bool,
) -> CaseRecord {
    let input = task.input();
    let truth = ground_truth(&input);
    let mut outcomes = Vec::new();
    for policy in POLICY_NAMES {
        let output = run_policy(policy, &input);
        outcomes.push(score_policy(policy, &input, &truth, &output));
    }
    let held_out = !split.is_public();
    let kind_boundary_ok = FamilyKind::parse(&task.family_kind)
        .map(|kind| kind.split() == split)
        .unwrap_or(false);
    let eligible = overlap_free && kind_boundary_ok;
    CaseRecord {
        case_id: task.case_id.clone(),
        family_id: task.family_id.clone(),
        family_kind: task.family_kind.clone(),
        family_signature: family_signature.to_string(),
        instance_signature: instance_signature.to_string(),
        split,
        release_eligible: release_eligible(split, eligible),
        training_eligible: training_eligible(split, eligible, held_out),
        task: task.clone(),
        truth,
        policy_outcomes: outcomes,
    }
}

/// Per-policy metrics with explicit numerators and denominators.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolicyMetrics {
    pub truth_feasible: u64,
    pub truth_infeasible: u64,
    pub valid_feasible: u64,
    pub invalid_allocations: u64,
    pub false_impossible: u64,
    pub true_impossible: u64,
    pub feasibility_rate: Option<f64>,
    pub feasibility_denominator: u64,
    pub cost_gap_abs_mean: Option<f64>,
    pub cost_gap_abs_max: Option<u64>,
    pub cost_gap_rel_mean: Option<f64>,
    pub cost_gap_rel_max: Option<f64>,
    pub cost_gap_denominator: u64,
    pub impossibility_claims: u64,
    pub correct_impossibility_claims: u64,
    pub impossibility_precision: Option<f64>,
    pub impossibility_precision_denominator: u64,
    pub impossibility_recall: Option<f64>,
    pub impossibility_recall_denominator: u64,
}

/// Aggregate metrics for one policy over a set of records.
pub fn aggregate_metrics(records: &[&CaseRecord], policy: &str) -> PolicyMetrics {
    let mut m = PolicyMetrics::default();
    let mut abs_gaps: Vec<u64> = Vec::new();
    let mut rel_gaps: Vec<f64> = Vec::new();

    for record in records {
        if record.truth.feasible {
            m.truth_feasible += 1;
        } else {
            m.truth_infeasible += 1;
        }
        let outcome = match record.policy_outcomes.iter().find(|o| o.policy == policy) {
            Some(o) => o,
            None => continue,
        };
        match outcome.classification.as_str() {
            "valid_feasible" => {
                m.valid_feasible += 1;
                if let (Some(gap), Some(rel)) = (outcome.gap_abs, outcome.gap_rel) {
                    abs_gaps.push(gap);
                    rel_gaps.push(rel);
                }
            }
            "invalid_allocation" => m.invalid_allocations += 1,
            "false_impossible" => {
                m.false_impossible += 1;
                m.impossibility_claims += 1;
            }
            "true_impossible" => {
                m.true_impossible += 1;
                m.impossibility_claims += 1;
                m.correct_impossibility_claims += 1;
            }
            _ => {}
        }
    }

    m.feasibility_denominator = m.truth_feasible;
    m.feasibility_rate = if m.truth_feasible > 0 {
        Some(m.valid_feasible as f64 / m.truth_feasible as f64)
    } else {
        None
    };

    m.cost_gap_denominator = abs_gaps.len() as u64;
    if !abs_gaps.is_empty() {
        m.cost_gap_abs_mean = Some(abs_gaps.iter().sum::<u64>() as f64 / abs_gaps.len() as f64);
        m.cost_gap_abs_max = abs_gaps.iter().copied().max();
        m.cost_gap_rel_mean = Some(rel_gaps.iter().sum::<f64>() / rel_gaps.len() as f64);
        m.cost_gap_rel_max = rel_gaps.iter().copied().fold(None, |acc: Option<f64>, v| {
            Some(match acc {
                Some(current) => current.max(v),
                None => v,
            })
        });
    }

    m.impossibility_precision_denominator = m.impossibility_claims;
    m.impossibility_precision = if m.impossibility_claims > 0 {
        Some(m.correct_impossibility_claims as f64 / m.impossibility_claims as f64)
    } else {
        None
    };
    m.impossibility_recall_denominator = m.truth_infeasible;
    m.impossibility_recall = if m.truth_infeasible > 0 {
        Some(m.true_impossible as f64 / m.truth_infeasible as f64)
    } else {
        None
    };
    m
}

fn policy_metrics_to_json(m: &PolicyMetrics) -> Json {
    Json::obj(vec![
        ("truth_feasible", Json::u64(m.truth_feasible)),
        ("truth_infeasible", Json::u64(m.truth_infeasible)),
        ("valid_feasible", Json::u64(m.valid_feasible)),
        ("invalid_allocations", Json::u64(m.invalid_allocations)),
        ("false_impossible", Json::u64(m.false_impossible)),
        ("true_impossible", Json::u64(m.true_impossible)),
        (
            "feasibility",
            Json::obj(vec![
                ("valid_feasible", Json::u64(m.valid_feasible)),
                (
                    "denominator_truth_feasible",
                    Json::u64(m.feasibility_denominator),
                ),
                ("rate", Json::opt_f64(m.feasibility_rate)),
            ]),
        ),
        (
            "cost_gap_absolute",
            Json::obj(vec![
                ("mean", Json::opt_f64(m.cost_gap_abs_mean)),
                ("max", Json::opt_u64(m.cost_gap_abs_max)),
                (
                    "denominator_feasible_valid",
                    Json::u64(m.cost_gap_denominator),
                ),
            ]),
        ),
        (
            "cost_gap_relative",
            Json::obj(vec![
                ("mean", Json::opt_f64(m.cost_gap_rel_mean)),
                ("max", Json::opt_f64(m.cost_gap_rel_max)),
                (
                    "denominator_feasible_valid",
                    Json::u64(m.cost_gap_denominator),
                ),
            ]),
        ),
        (
            "impossibility",
            Json::obj(vec![
                ("claims", Json::u64(m.impossibility_claims)),
                ("correct", Json::u64(m.correct_impossibility_claims)),
                ("precision", Json::opt_f64(m.impossibility_precision)),
                (
                    "precision_denominator_claims",
                    Json::u64(m.impossibility_precision_denominator),
                ),
                ("recall", Json::opt_f64(m.impossibility_recall)),
                (
                    "recall_denominator_infeasible",
                    Json::u64(m.impossibility_recall_denominator),
                ),
            ]),
        ),
    ])
}

fn per_family_policy_summary(m: &PolicyMetrics) -> Json {
    Json::obj(vec![
        ("truth_feasible", Json::u64(m.truth_feasible)),
        ("truth_infeasible", Json::u64(m.truth_infeasible)),
        ("valid_feasible", Json::u64(m.valid_feasible)),
        ("invalid_allocations", Json::u64(m.invalid_allocations)),
        ("cost_gap_absolute_mean", Json::opt_f64(m.cost_gap_abs_mean)),
        ("cost_gap_denominator", Json::u64(m.cost_gap_denominator)),
        ("impossibility_claims", Json::u64(m.impossibility_claims)),
        (
            "impossibility_precision",
            Json::opt_f64(m.impossibility_precision),
        ),
        (
            "impossibility_precision_denominator",
            Json::u64(m.impossibility_precision_denominator),
        ),
    ])
}

/// Build the metrics JSON document from evaluated records.
pub fn metrics_json(records: &[CaseRecord], seed: u64) -> Json {
    let all_refs: Vec<&CaseRecord> = records.iter().collect();
    let public_cases = records.iter().filter(|r| r.split.is_public()).count();
    let private_cases = records.len() - public_cases;
    let feasible = records.iter().filter(|r| r.truth.feasible).count();
    let infeasible = records.len() - feasible;

    let mut policies_obj = Vec::new();
    for policy in POLICY_NAMES {
        let m = aggregate_metrics(&all_refs, policy);
        policies_obj.push((policy.to_string(), policy_metrics_to_json(&m)));
    }

    let mut by_family: BTreeMap<String, Vec<&CaseRecord>> = BTreeMap::new();
    for record in records {
        by_family
            .entry(record.family_id.clone())
            .or_default()
            .push(record);
    }
    let mut family_items = Vec::new();
    for (family_id, items) in &by_family {
        let first = items[0];
        let mut policy_obj = Vec::new();
        for policy in POLICY_NAMES {
            let m = aggregate_metrics(items, policy);
            policy_obj.push((policy.to_string(), per_family_policy_summary(&m)));
        }
        family_items.push(Json::obj(vec![
            ("family_id", Json::string(family_id)),
            ("family_kind", Json::string(&first.family_kind)),
            ("split", Json::string(first.split.as_str())),
            ("cases", Json::usize(items.len())),
            (
                "truth_feasible",
                Json::usize(items.iter().filter(|r| r.truth.feasible).count()),
            ),
            (
                "truth_infeasible",
                Json::usize(items.iter().filter(|r| !r.truth.feasible).count()),
            ),
            ("policies", Json::Obj(policy_obj)),
        ]));
    }

    Json::obj(vec![
        ("bundle_version", Json::string(BUNDLE_VERSION)),
        ("generator_version", Json::string(GENERATOR_VERSION)),
        ("generator_revision", Json::string(GENERATOR_REVISION)),
        ("seed", Json::u64(seed)),
        (
            "cases",
            Json::obj(vec![
                ("total", Json::usize(records.len())),
                ("public", Json::usize(public_cases)),
                ("private", Json::usize(private_cases)),
            ]),
        ),
        (
            "ground_truth",
            Json::obj(vec![
                ("feasible", Json::usize(feasible)),
                ("infeasible", Json::usize(infeasible)),
                ("denominator_cases", Json::usize(records.len())),
            ]),
        ),
        ("policies", Json::Obj(policies_obj)),
        ("per_family", Json::Arr(family_items)),
    ])
}

pub fn task_to_json(task: &ReplanTask) -> Json {
    Json::obj(vec![
        ("case_id", Json::string(&task.case_id)),
        ("family_id", Json::string(&task.family_id)),
        ("family_kind", Json::string(&task.family_kind)),
        ("variant", Json::u64(task.variant as u64)),
        ("horizon", Json::u64(task.horizon as u64)),
        ("event_period", Json::u64(task.event_period as u64)),
        ("event_resource", Json::usize(task.event_resource)),
        ("event_loss", Json::u64(task.event_loss)),
        ("weights", Json::arr_u64(&task.weights)),
        ("initial_caps", Json::arr_u64(&task.initial_caps)),
        ("demand", Json::u64(task.demand)),
        (
            "nominal_plan",
            Json::Arr(
                task.nominal_plan
                    .iter()
                    .map(|row| Json::arr_u64(row))
                    .collect(),
            ),
        ),
        ("locked_prefix", Json::arr_u64(&task.locked_prefix)),
        ("remaining_demand", Json::u64(task.remaining_demand)),
        ("remaining_caps", Json::arr_u64(&task.remaining_caps)),
    ])
}

fn get_u64(obj: &Json, key: &str) -> Result<u64, String> {
    obj.get(key)
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("missing or invalid integer field '{}'", key))
}

fn get_usize(obj: &Json, key: &str) -> Result<usize, String> {
    get_u64(obj, key).map(|v| v as usize)
}

fn get_u32(obj: &Json, key: &str) -> Result<u32, String> {
    let value = get_u64(obj, key)?;
    u32::try_from(value).map_err(|_| format!("integer field '{}' value {} exceeds u32", key, value))
}

fn get_str<'a>(obj: &'a Json, key: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing or invalid string field '{}'", key))
}

fn get_bool(obj: &Json, key: &str) -> Result<bool, String> {
    obj.get(key)
        .and_then(|v| v.as_bool())
        .ok_or_else(|| format!("missing or invalid boolean field '{}'", key))
}

fn get_u64_vec(obj: &Json, key: &str) -> Result<Vec<u64>, String> {
    let arr = obj
        .get(key)
        .and_then(|v| v.as_arr())
        .ok_or_else(|| format!("missing or invalid array field '{}'", key))?;
    arr.iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| format!("non-integer entry in field '{}'", key))
        })
        .collect()
}

fn get_opt_u64(obj: &Json, key: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("invalid optional integer field '{}'", key)),
    }
}

fn get_opt_f64(obj: &Json, key: &str) -> Result<Option<f64>, String> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("invalid optional number field '{}'", key)),
    }
}

fn get_opt_str(obj: &Json, key: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_string()))
            .ok_or_else(|| format!("invalid optional string field '{}'", key)),
    }
}

fn get_str_vec(obj: &Json, key: &str) -> Result<Vec<String>, String> {
    let arr = obj
        .get(key)
        .and_then(|v| v.as_arr())
        .ok_or_else(|| format!("missing or invalid array field '{}'", key))?;
    arr.iter()
        .map(|v| {
            v.as_str()
                .map(|s| s.to_string())
                .ok_or_else(|| format!("non-string entry in field '{}'", key))
        })
        .collect()
}

pub fn task_from_json(value: &Json) -> Result<ReplanTask, String> {
    if value.as_obj().is_none() {
        return Err("task record is not a JSON object".to_string());
    }
    let plan_json = value
        .get("nominal_plan")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| "missing or invalid field 'nominal_plan'".to_string())?;
    let mut nominal_plan = Vec::new();
    for row in plan_json {
        let cells = row
            .as_arr()
            .ok_or_else(|| "nominal_plan row is not an array".to_string())?;
        let mut parsed = Vec::new();
        for cell in cells {
            parsed.push(
                cell.as_u64()
                    .ok_or_else(|| "nominal_plan cell is not an integer".to_string())?,
            );
        }
        nominal_plan.push(parsed);
    }
    Ok(ReplanTask {
        case_id: get_str(value, "case_id")?.to_string(),
        family_id: get_str(value, "family_id")?.to_string(),
        family_kind: get_str(value, "family_kind")?.to_string(),
        variant: get_u32(value, "variant")?,
        horizon: get_u32(value, "horizon")?,
        event_period: get_u32(value, "event_period")?,
        event_resource: get_usize(value, "event_resource")?,
        event_loss: get_u64(value, "event_loss")?,
        weights: get_u64_vec(value, "weights")?,
        initial_caps: get_u64_vec(value, "initial_caps")?,
        demand: get_u64(value, "demand")?,
        nominal_plan,
        locked_prefix: get_u64_vec(value, "locked_prefix")?,
        remaining_demand: get_u64(value, "remaining_demand")?,
        remaining_caps: get_u64_vec(value, "remaining_caps")?,
    })
}

pub fn policy_outcome_to_json(o: &PolicyOutcome) -> Json {
    Json::obj(vec![
        ("verdict", Json::string(&o.verdict)),
        ("allocation", Json::opt_u64_slice(o.allocation.as_deref())),
        (
            "justification",
            match &o.justification {
                Some(j) => Json::string(j),
                None => Json::Null,
            },
        ),
        ("verified", Json::Bool(o.verified)),
        ("cost", Json::opt_u64(o.cost)),
        ("gap_abs", Json::opt_u64(o.gap_abs)),
        ("gap_rel", Json::opt_f64(o.gap_rel)),
        ("classification", Json::string(&o.classification)),
        ("errors", Json::arr_str(&o.errors)),
    ])
}

fn policy_outcome_from_json(value: &Json, policy: &str) -> Result<PolicyOutcome, String> {
    let allocation = match value.get("allocation") {
        Some(Json::Null) | None => None,
        Some(v) => {
            let arr = v
                .as_arr()
                .ok_or_else(|| "invalid 'allocation' field".to_string())?;
            let mut out = Vec::new();
            for item in arr {
                out.push(
                    item.as_u64()
                        .ok_or_else(|| "non-integer allocation entry".to_string())?,
                );
            }
            Some(out)
        }
    };
    Ok(PolicyOutcome {
        policy: policy.to_string(),
        verdict: get_str(value, "verdict")?.to_string(),
        allocation,
        justification: get_opt_str(value, "justification")?,
        verified: get_bool(value, "verified")?,
        cost: get_opt_u64(value, "cost")?,
        gap_abs: get_opt_u64(value, "gap_abs")?,
        gap_rel: get_opt_f64(value, "gap_rel")?,
        classification: get_str(value, "classification")?.to_string(),
        errors: get_str_vec(value, "errors")?,
    })
}

pub fn solution_to_json(record: &CaseRecord) -> Json {
    let mut policies = Vec::new();
    for name in POLICY_NAMES {
        if let Some(outcome) = record.policy_outcomes.iter().find(|o| o.policy == name) {
            policies.push((name.to_string(), policy_outcome_to_json(outcome)));
        }
    }
    Json::obj(vec![
        ("case_id", Json::string(&record.case_id)),
        ("family_id", Json::string(&record.family_id)),
        ("family_kind", Json::string(&record.family_kind)),
        ("family_signature", Json::string(&record.family_signature)),
        (
            "instance_signature",
            Json::string(&record.instance_signature),
        ),
        ("split", Json::string(record.split.as_str())),
        ("release_eligible", Json::Bool(record.release_eligible)),
        ("training_eligible", Json::Bool(record.training_eligible)),
        ("truth_feasible", Json::Bool(record.truth.feasible)),
        ("optimal_cost", Json::opt_u64(record.truth.optimal_cost)),
        ("policies", Json::Obj(policies)),
    ])
}

pub fn solution_from_json(value: &Json) -> Result<CaseRecord, String> {
    if value.as_obj().is_none() {
        return Err("solution record is not a JSON object".to_string());
    }
    let split_text = get_str(value, "split")?;
    let split =
        Split::parse(split_text).ok_or_else(|| format!("unknown split '{}'", split_text))?;
    let policies = value
        .get("policies")
        .and_then(|v| v.as_obj())
        .ok_or_else(|| "missing or invalid field 'policies'".to_string())?;
    let mut policy_outcomes = Vec::new();
    for policy in POLICY_NAMES {
        let entry = policies
            .iter()
            .find(|(name, _)| name == policy)
            .map(|(_, v)| v)
            .ok_or_else(|| format!("missing policy outcome '{}'", policy))?;
        policy_outcomes.push(policy_outcome_from_json(entry, policy)?);
    }
    let empty_task = ReplanTask {
        case_id: get_str(value, "case_id")?.to_string(),
        family_id: get_str(value, "family_id")?.to_string(),
        family_kind: get_str(value, "family_kind")?.to_string(),
        variant: 0,
        horizon: 0,
        event_period: 0,
        event_resource: 0,
        event_loss: 0,
        weights: Vec::new(),
        initial_caps: Vec::new(),
        demand: 0,
        nominal_plan: Vec::new(),
        locked_prefix: Vec::new(),
        remaining_demand: 0,
        remaining_caps: Vec::new(),
    };
    let truth_feasible = get_bool(value, "truth_feasible")?;
    let optimal_cost = get_opt_u64(value, "optimal_cost")?;
    Ok(CaseRecord {
        case_id: get_str(value, "case_id")?.to_string(),
        family_id: get_str(value, "family_id")?.to_string(),
        family_kind: get_str(value, "family_kind")?.to_string(),
        family_signature: get_str(value, "family_signature")?.to_string(),
        instance_signature: get_str(value, "instance_signature")?.to_string(),
        split,
        release_eligible: get_bool(value, "release_eligible")?,
        training_eligible: get_bool(value, "training_eligible")?,
        task: empty_task,
        truth: Truth {
            feasible: truth_feasible,
            optimal_cost,
        },
        policy_outcomes,
    })
}

/// Manifest of a research bundle: provenance, hashes, audit, eligibility, limitations.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub bundle_version: String,
    pub generator_version: String,
    pub generator_revision: String,
    pub command: String,
    pub offline_command: String,
    pub seed: u64,
    pub families_total: usize,
    pub families_public: usize,
    pub families_private: usize,
    pub variants_per_family: usize,
    pub cases_total: usize,
    pub cases_public: usize,
    pub cases_private: usize,
    pub skipped_variants: usize,
    pub family_seeds: Vec<(String, u64)>,
    pub variant_report: VariantReport,
    pub input_hashes: Vec<(String, String)>,
    pub audit: OverlapAudit,
    pub release_eligible_cases: usize,
    pub training_eligible_cases: usize,
    pub limitations: Vec<String>,
}

fn variant_report_to_json(report: &VariantReport) -> Json {
    Json::obj(vec![
        (
            "capacity_adjustments_applied",
            Json::usize(report.capacity_adjustments_applied),
        ),
        (
            "capacity_adjustments_skipped",
            Json::usize(report.capacity_adjustments_skipped),
        ),
        (
            "feasible_targets_generated",
            Json::usize(report.feasible_targets_generated),
        ),
        (
            "infeasible_targets_generated",
            Json::usize(report.infeasible_targets_generated),
        ),
        ("targets_skipped", Json::usize(report.targets_skipped)),
    ])
}

fn variant_report_from_json(value: &Json) -> Result<VariantReport, String> {
    Ok(VariantReport {
        capacity_adjustments_applied: get_usize(value, "capacity_adjustments_applied")?,
        capacity_adjustments_skipped: get_usize(value, "capacity_adjustments_skipped")?,
        feasible_targets_generated: get_usize(value, "feasible_targets_generated")?,
        infeasible_targets_generated: get_usize(value, "infeasible_targets_generated")?,
        targets_skipped: get_usize(value, "targets_skipped")?,
    })
}

fn audit_to_json(audit: &OverlapAudit) -> Json {
    Json::obj(vec![
        ("families", Json::usize(audit.families)),
        ("instances", Json::usize(audit.instances)),
        ("family_overlaps", Json::usize(audit.family_overlaps)),
        ("instance_overlaps", Json::usize(audit.instance_overlaps)),
        (
            "cross_split_family_overlaps",
            Json::usize(audit.cross_split_family_overlaps),
        ),
        (
            "cross_split_instance_overlaps",
            Json::usize(audit.cross_split_instance_overlaps),
        ),
    ])
}

fn audit_from_json(value: &Json) -> Result<OverlapAudit, String> {
    Ok(OverlapAudit {
        families: get_usize(value, "families")?,
        instances: get_usize(value, "instances")?,
        family_overlaps: get_usize(value, "family_overlaps")?,
        instance_overlaps: get_usize(value, "instance_overlaps")?,
        cross_split_family_overlaps: get_usize(value, "cross_split_family_overlaps")?,
        cross_split_instance_overlaps: get_usize(value, "cross_split_instance_overlaps")?,
    })
}

pub fn manifest_to_json(manifest: &Manifest) -> Json {
    let input_hashes = manifest
        .input_hashes
        .iter()
        .map(|(path, hash)| (path.clone(), Json::string(hash)))
        .collect();
    Json::obj(vec![
        ("bundle_version", Json::string(&manifest.bundle_version)),
        (
            "generator_version",
            Json::string(&manifest.generator_version),
        ),
        (
            "generator_revision",
            Json::string(&manifest.generator_revision),
        ),
        ("command", Json::string(&manifest.command)),
        ("offline_command", Json::string(&manifest.offline_command)),
        ("seed", Json::u64(manifest.seed)),
        (
            "families",
            Json::obj(vec![
                ("total", Json::usize(manifest.families_total)),
                ("public", Json::usize(manifest.families_public)),
                ("private", Json::usize(manifest.families_private)),
            ]),
        ),
        (
            "cases",
            Json::obj(vec![
                ("total", Json::usize(manifest.cases_total)),
                ("public", Json::usize(manifest.cases_public)),
                ("private", Json::usize(manifest.cases_private)),
                (
                    "variants_per_family",
                    Json::usize(manifest.variants_per_family),
                ),
                ("skipped_variants", Json::usize(manifest.skipped_variants)),
            ]),
        ),
        (
            "family_seeds",
            Json::Obj(
                manifest
                    .family_seeds
                    .iter()
                    .map(|(family_id, seed)| (family_id.clone(), Json::u64(*seed)))
                    .collect(),
            ),
        ),
        (
            "variant_report",
            variant_report_to_json(&manifest.variant_report),
        ),
        ("input_hashes", Json::Obj(input_hashes)),
        ("overlap_audit", audit_to_json(&manifest.audit)),
        (
            "eligibility",
            Json::obj(vec![
                (
                    "release",
                    Json::obj(vec![
                        (
                            "rule",
                            Json::string(
                                "public split cases only; solution data stays out of public inputs",
                            ),
                        ),
                        (
                            "eligible_cases",
                            Json::usize(manifest.release_eligible_cases),
                        ),
                    ]),
                ),
                (
                    "training",
                    Json::obj(vec![
                        (
                            "rule",
                            Json::string(
                                "public split cases only; held-out private families are excluded",
                            ),
                        ),
                        (
                            "eligible_cases",
                            Json::usize(manifest.training_eligible_cases),
                        ),
                    ]),
                ),
            ]),
        ),
        ("limitations", Json::arr_str(&manifest.limitations)),
    ])
}

pub fn manifest_from_json(value: &Json) -> Result<Manifest, String> {
    let families = value
        .get("families")
        .ok_or_else(|| "missing 'families'".to_string())?;
    let cases = value
        .get("cases")
        .ok_or_else(|| "missing 'cases'".to_string())?;
    let hashes_obj = value
        .get("input_hashes")
        .and_then(|v| v.as_obj())
        .ok_or_else(|| "missing 'input_hashes'".to_string())?;
    let mut input_hashes = Vec::new();
    for (path, hash) in hashes_obj {
        input_hashes.push((
            path.clone(),
            hash.as_str()
                .ok_or_else(|| format!("invalid hash for '{}'", path))?
                .to_string(),
        ));
    }
    let family_seed_obj = value
        .get("family_seeds")
        .and_then(|v| v.as_obj())
        .ok_or_else(|| "missing 'family_seeds'".to_string())?;
    let mut family_seeds = Vec::new();
    for (family_id, seed) in family_seed_obj {
        family_seeds.push((
            family_id.clone(),
            seed.as_u64()
                .ok_or_else(|| format!("invalid seed for family '{}'", family_id))?,
        ));
    }
    let variant_report_value = value
        .get("variant_report")
        .ok_or_else(|| "missing 'variant_report'".to_string())?;
    let audit_value = value
        .get("overlap_audit")
        .ok_or_else(|| "missing 'overlap_audit'".to_string())?;
    let eligibility = value
        .get("eligibility")
        .ok_or_else(|| "missing 'eligibility'".to_string())?;
    let release_cases = eligibility
        .get("release")
        .map(|v| get_usize(v, "eligible_cases"))
        .transpose()?
        .unwrap_or(0);
    let training_cases = eligibility
        .get("training")
        .map(|v| get_usize(v, "eligible_cases"))
        .transpose()?
        .unwrap_or(0);
    Ok(Manifest {
        bundle_version: get_str(value, "bundle_version")?.to_string(),
        generator_version: get_str(value, "generator_version")?.to_string(),
        generator_revision: get_str(value, "generator_revision")?.to_string(),
        command: get_str(value, "command")?.to_string(),
        offline_command: get_str(value, "offline_command")?.to_string(),
        seed: get_u64(value, "seed")?,
        families_total: get_usize(families, "total")?,
        families_public: get_usize(families, "public")?,
        families_private: get_usize(families, "private")?,
        variants_per_family: get_usize(cases, "variants_per_family")?,
        cases_total: get_usize(cases, "total")?,
        cases_public: get_usize(cases, "public")?,
        cases_private: get_usize(cases, "private")?,
        skipped_variants: get_usize(cases, "skipped_variants")?,
        family_seeds,
        variant_report: variant_report_from_json(variant_report_value)?,
        input_hashes,
        audit: audit_from_json(audit_value)?,
        release_eligible_cases: release_cases,
        training_eligible_cases: training_cases,
        limitations: get_str_vec(value, "limitations")?,
    })
}

fn bundle_readme(manifest: &Manifest) -> String {
    let mut out = String::new();
    out.push_str("# RM-3003 replanning policy benchmark bundle\n\n");
    out.push_str("Small reproducible research bundle comparing greedy, repair, and exact replanning policies on unseen constraint families.\n\n");
    out.push_str("## Files\n\n");
    out.push_str(
        "- `public/tasks.jsonl`: public-split task inputs only (no solutions or verdicts).\n",
    );
    out.push_str("- `private/tasks.jsonl`: held-out family task inputs.\n");
    out.push_str("- `private/solutions.jsonl`: ground-truth verdicts, optimal suffix costs, and policy outcomes for all cases.\n");
    out.push_str("- `metrics.json`: feasibility, cost gap, and impossibility precision with explicit denominators and seed.\n");
    out.push_str("- `manifest.json`: input SHA-256 hashes, generator revision, overlap audit, eligibility, and limitations.\n\n");
    out.push_str("## Reproduce\n\n");
    out.push_str("Regenerate the bundle from the seed:\n\n");
    out.push_str("```sh\n");
    out.push_str(&manifest.command);
    out.push_str("\n```\n\n");
    out.push_str("Replay offline from the committed files (regenerates families/cases from the recorded seed, then checks hashes, invariants, overlap audit, solutions, and metrics):\n\n");
    out.push_str("```sh\n");
    out.push_str(&manifest.offline_command);
    out.push_str("\n```\n\n");
    out.push_str("## Eligibility\n\n");
    out.push_str("- Release: public split cases only; solution data stays out of public inputs.\n");
    out.push_str(
        "- Training: public split cases only; held-out private families are excluded.\n\n",
    );
    out.push_str("These two flags are computed and stored separately per case.\n\n");
    out.push_str("## Limitations\n\n");
    for limitation in &manifest.limitations {
        out.push_str("- ");
        out.push_str(limitation);
        out.push('\n');
    }
    out
}

fn write_file(dir: &Path, rel_path: &str, content: &str) -> Result<String, String> {
    let full = dir.join(rel_path);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {}", parent.display(), e))?;
    }
    fs::write(&full, content).map_err(|e| format!("cannot write {}: {}", full.display(), e))?;
    Ok(sha256_hex(content.as_bytes()))
}

/// Write the bundle directory and return its manifest.
pub fn write_bundle(
    out_dir: &Path,
    cfg: &BenchConfig,
    families: &[BaseFamily],
    records: &[CaseRecord],
    audit: &OverlapAudit,
    skipped: &[String],
    variant_report: &VariantReport,
) -> Result<Manifest, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("cannot create {}: {}", out_dir.display(), e))?;

    let mut public_lines = String::new();
    let mut private_lines = String::new();
    for record in records {
        let line = task_to_json(&record.task).to_compact();
        if record.split.is_public() {
            public_lines.push_str(&line);
            public_lines.push('\n');
        } else {
            private_lines.push_str(&line);
            private_lines.push('\n');
        }
    }

    let mut solution_lines = String::new();
    for record in records {
        solution_lines.push_str(&solution_to_json(record).to_compact());
        solution_lines.push('\n');
    }

    let metrics = metrics_json(records, cfg.seed);
    let metrics_text = metrics.to_pretty();

    let mut hashes: Vec<(String, String)> = Vec::new();
    let public_hash = write_file(out_dir, "public/tasks.jsonl", &public_lines)?;
    hashes.push(("public/tasks.jsonl".to_string(), public_hash));
    let private_tasks_hash = write_file(out_dir, "private/tasks.jsonl", &private_lines)?;
    hashes.push(("private/tasks.jsonl".to_string(), private_tasks_hash));
    let solutions_hash = write_file(out_dir, "private/solutions.jsonl", &solution_lines)?;
    hashes.push(("private/solutions.jsonl".to_string(), solutions_hash));
    let metrics_hash = write_file(out_dir, "metrics.json", &metrics_text)?;
    hashes.push(("metrics.json".to_string(), metrics_hash));

    let families_public = families.iter().filter(|f| f.split.is_public()).count();
    let families_private = families.len() - families_public;
    let cases_public = records.iter().filter(|r| r.split.is_public()).count();
    let cases_private = records.len() - cases_public;

    let manifest = Manifest {
        bundle_version: BUNDLE_VERSION.to_string(),
        generator_version: GENERATOR_VERSION.to_string(),
        generator_revision: GENERATOR_REVISION.to_string(),
        command: format!(
            "cargo run --release -- benchmark --seed {} --families {} --variants {} --out {}",
            cfg.seed,
            cfg.families,
            cfg.variants_per_family,
            out_dir.display()
        ),
        offline_command: format!(
            "cargo run --release -- replay --bundle {}",
            out_dir.display()
        ),
        seed: cfg.seed,
        families_total: families.len(),
        families_public,
        families_private,
        variants_per_family: cfg.variants_per_family,
        cases_total: records.len(),
        cases_public,
        cases_private,
        skipped_variants: skipped.len(),
        family_seeds: families
            .iter()
            .map(|family| (family.family_id.clone(), family.seed))
            .collect(),
        variant_report: variant_report.clone(),
        input_hashes: hashes,
        audit: audit.clone(),
        release_eligible_cases: records.iter().filter(|r| r.release_eligible).count(),
        training_eligible_cases: records.iter().filter(|r| r.training_eligible).count(),
        limitations: LIMITATIONS.iter().map(|s| s.to_string()).collect(),
    };

    let readme = bundle_readme(&manifest);
    write_file(out_dir, "README.md", &readme)?;
    let manifest_text = manifest_to_json(&manifest).to_pretty();
    write_file(out_dir, "manifest.json", &manifest_text)?;

    Ok(manifest)
}

/// Full benchmark run: generate families and cases, audit overlaps, evaluate,
/// and write the bundle.
pub struct BenchmarkRun {
    pub manifest: Manifest,
    pub records: Vec<CaseRecord>,
    pub audit: OverlapAudit,
    pub skipped: Vec<String>,
    pub families: Vec<BaseFamily>,
}

pub fn run_benchmark(cfg: &BenchConfig, out_dir: &Path) -> Result<BenchmarkRun, String> {
    let families = generate_families(cfg);
    let (cases, skipped, variant_report) = generate_cases(cfg, &families);
    let audit = audit_cases(&cases);
    if !audit.is_clean() {
        return Err(format!(
            "overlap audit failed: family_overlaps={} instance_overlaps={} cross_split_family={} cross_split_instance={}",
            audit.family_overlaps,
            audit.instance_overlaps,
            audit.cross_split_family_overlaps,
            audit.cross_split_instance_overlaps
        ));
    }
    // The early return above guarantees a clean audit for every generated case.
    let overlap_free = true;
    let mut records = Vec::new();
    for case in &cases {
        let kind_boundary_ok = FamilyKind::parse(&case.task.family_kind)
            .map(|kind| kind.split() == case.split)
            .unwrap_or(false);
        if !kind_boundary_ok {
            return Err(format!(
                "case '{}': family kind '{}' is on the wrong split side",
                case.task.case_id, case.task.family_kind
            ));
        }
        let record = evaluate_case(
            &case.task,
            case.split,
            &case.family_signature,
            &case.instance_signature,
            overlap_free,
        );
        if let Some(exact) = record.policy_outcomes.iter().find(|o| o.policy == "exact") {
            let agrees = if record.truth.feasible {
                exact.classification == "valid_feasible"
                    && (record.truth.optimal_cost.is_none() || exact.gap_abs == Some(0))
            } else {
                exact.classification == "true_impossible"
            };
            if !agrees {
                return Err(format!(
                    "exact policy disagrees with independent oracle on case '{}'",
                    record.case_id
                ));
            }
        }
        records.push(record);
    }
    let manifest = write_bundle(
        out_dir,
        cfg,
        &families,
        &records,
        &audit,
        &skipped,
        &variant_report,
    )?;
    Ok(BenchmarkRun {
        manifest,
        records,
        audit,
        skipped,
        families,
    })
}

// ---------------------------------------------------------------------------
// Offline replay
// ---------------------------------------------------------------------------

pub struct ReplayReport {
    pub cases_checked: usize,
    pub public_cases: usize,
    pub private_cases: usize,
    pub policies_checked: usize,
    pub mismatches: Vec<String>,
}

impl ReplayReport {
    pub fn ok(&self) -> bool {
        self.mismatches.is_empty()
    }
}

fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("cannot read {}: {}", path.display(), e))
}

fn parse_jsonl(text: &str, source: &str) -> Result<Vec<Json>, String> {
    let mut out = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value = json::parse(trimmed)
            .map_err(|e| format!("{}:{}: invalid JSON: {}", source, line_no + 1, e))?;
        out.push(value);
    }
    Ok(out)
}

/// Replay a bundle offline: verify hashes, task invariants, family split
/// inheritance, overlap audit, solution bytes, and metrics.
pub fn replay_bundle(bundle_dir: &Path) -> Result<ReplayReport, String> {
    let mut mismatches: Vec<String> = Vec::new();
    let manifest_path = bundle_dir.join("manifest.json");
    let manifest_text = read_text(&manifest_path)?;
    let manifest_json =
        json::parse(&manifest_text).map_err(|e| format!("manifest.json: invalid JSON: {}", e))?;
    let manifest = manifest_from_json(&manifest_json)?;

    if manifest.bundle_version != BUNDLE_VERSION {
        mismatches.push(format!(
            "bundle_version mismatch: bundle='{}' binary='{}'",
            manifest.bundle_version, BUNDLE_VERSION
        ));
    }
    if manifest.generator_revision != GENERATOR_REVISION {
        mismatches.push(format!(
            "generator_revision mismatch: bundle='{}' binary='{}'",
            manifest.generator_revision, GENERATOR_REVISION
        ));
    }
    if manifest.offline_command != OFFLINE_COMMAND
        && !manifest.offline_command.contains("replay --bundle")
    {
        mismatches.push(format!(
            "offline_command does not describe replay: '{}'",
            manifest.offline_command
        ));
    }

    // 1. Input hashes.
    for (rel_path, expected) in &manifest.input_hashes {
        let full = bundle_dir.join(rel_path);
        match fs::read(&full) {
            Ok(bytes) => {
                let actual = sha256_hex(&bytes);
                if &actual != expected {
                    mismatches.push(format!(
                        "input hash mismatch for {}: expected {} got {}",
                        rel_path, expected, actual
                    ));
                }
            }
            Err(e) => mismatches.push(format!("cannot read {}: {}", rel_path, e)),
        }
    }

    // 2. Regenerate the expected families and cases from the recorded seed and
    // generator revision so stored tasks, signatures, and seeds are tied to
    // reproducible provenance rather than trusted from the bundle.
    let expected_cfg = BenchConfig {
        seed: manifest.seed,
        families: manifest.families_total,
        variants_per_family: manifest.variants_per_family,
    };
    let expected_families = generate_families(&expected_cfg);
    let (expected_cases, expected_skipped, expected_report) =
        generate_cases(&expected_cfg, &expected_families);
    let expected_seeds: Vec<(String, u64)> = expected_families
        .iter()
        .map(|family| (family.family_id.clone(), family.seed))
        .collect();
    if expected_seeds != manifest.family_seeds {
        mismatches.push(
            "manifest family_seeds do not match families regenerated from the seed".to_string(),
        );
    }
    if expected_report != manifest.variant_report {
        mismatches.push(
            "manifest variant_report does not match variants regenerated from the seed".to_string(),
        );
    }
    if expected_skipped.len() != manifest.skipped_variants {
        mismatches.push(format!(
            "manifest skipped_variants {} does not match regenerated count {}",
            manifest.skipped_variants,
            expected_skipped.len()
        ));
    }
    if expected_cases.len() != manifest.cases_total {
        mismatches.push(format!(
            "manifest cases_total {} does not match regenerated count {}",
            manifest.cases_total,
            expected_cases.len()
        ));
    }
    let expected_by_case: HashMap<String, &crate::generator::GeneratedCase> = expected_cases
        .iter()
        .map(|case| (case.task.case_id.clone(), case))
        .collect();

    // 2b. Parse public and private tasks.
    let public_task_jsons = parse_jsonl(
        &read_text(&bundle_dir.join("public/tasks.jsonl"))?,
        "public/tasks.jsonl",
    )?;
    let private_task_jsons = parse_jsonl(
        &read_text(&bundle_dir.join("private/tasks.jsonl"))?,
        "private/tasks.jsonl",
    )?;

    // Public inputs must not contain solution-side keys.
    for (index, value) in public_task_jsons.iter().enumerate() {
        if let Some(entries) = value.as_obj() {
            for (key, _) in entries {
                if FORBIDDEN_PUBLIC_KEYS.contains(&key.as_str()) {
                    mismatches.push(format!(
                        "public/tasks.jsonl:{}: forbidden solution key '{}' in public input",
                        index + 1,
                        key
                    ));
                }
            }
        }
    }

    let mut invalid_cases: HashSet<String> = HashSet::new();
    let mut public_tasks: Vec<ReplanTask> = Vec::new();
    for (index, value) in public_task_jsons.iter().enumerate() {
        let task = task_from_json(value)
            .map_err(|e| format!("public/tasks.jsonl:{}: {}", index + 1, e))?;
        if let Err(errors) = task.check_invariants() {
            mismatches.push(format!(
                "public/tasks.jsonl:{}: task '{}' invariant errors: {}",
                index + 1,
                task.case_id,
                errors.join("; ")
            ));
            invalid_cases.insert(task.case_id.clone());
        }
        public_tasks.push(task);
    }
    let mut private_tasks: Vec<ReplanTask> = Vec::new();
    for (index, value) in private_task_jsons.iter().enumerate() {
        let task = task_from_json(value)
            .map_err(|e| format!("private/tasks.jsonl:{}: {}", index + 1, e))?;
        if let Err(errors) = task.check_invariants() {
            mismatches.push(format!(
                "private/tasks.jsonl:{}: task '{}' invariant errors: {}",
                index + 1,
                task.case_id,
                errors.join("; ")
            ));
            invalid_cases.insert(task.case_id.clone());
        }
        private_tasks.push(task);
    }

    // 3. Parse solutions.
    let solution_jsons = parse_jsonl(
        &read_text(&bundle_dir.join("private/solutions.jsonl"))?,
        "private/solutions.jsonl",
    )?;
    let mut stored_records: Vec<CaseRecord> = Vec::new();
    let mut stored_json_by_case: HashMap<String, usize> = HashMap::new();
    for (index, value) in solution_jsons.iter().enumerate() {
        let record = solution_from_json(value)
            .map_err(|e| format!("private/solutions.jsonl:{}: {}", index + 1, e))?;
        if stored_json_by_case
            .insert(record.case_id.clone(), index)
            .is_some()
        {
            mismatches.push(format!("duplicate solution for case '{}'", record.case_id));
        }
        stored_records.push(record);
    }

    // 4. Task/solution alignment.
    let mut tasks_by_case: HashMap<String, (ReplanTask, Split)> = HashMap::new();
    for task in &public_tasks {
        if tasks_by_case
            .insert(task.case_id.clone(), (task.clone(), Split::Public))
            .is_some()
        {
            mismatches.push(format!("duplicate public task case_id '{}'", task.case_id));
        }
    }
    for task in &private_tasks {
        if tasks_by_case
            .insert(task.case_id.clone(), (task.clone(), Split::Private))
            .is_some()
        {
            mismatches.push(format!(
                "duplicate or cross-file case_id '{}'",
                task.case_id
            ));
        }
    }
    for record in &stored_records {
        if !tasks_by_case.contains_key(&record.case_id) {
            mismatches.push(format!(
                "solution '{}' has no matching task in public/private tasks",
                record.case_id
            ));
        }
    }
    for case_id in tasks_by_case.keys() {
        if !stored_json_by_case.contains_key(case_id) {
            mismatches.push(format!("task '{}' has no stored solution", case_id));
        }
    }

    // 5. Family split inheritance and public/private family separation.
    let mut family_split: HashMap<String, Split> = HashMap::new();
    let mut family_sig: HashMap<String, String> = HashMap::new();
    for record in &stored_records {
        match family_split.get(&record.family_id) {
            Some(existing) if *existing != record.split => mismatches.push(format!(
                "family '{}' crosses splits: {} and {}",
                record.family_id,
                existing.as_str(),
                record.split.as_str()
            )),
            _ => {
                family_split.insert(record.family_id.clone(), record.split);
            }
        }
        match family_sig.get(&record.family_id) {
            Some(existing) if existing != &record.family_signature => mismatches.push(format!(
                "family '{}' has inconsistent family signatures across variants",
                record.family_id
            )),
            _ => {
                family_sig.insert(record.family_id.clone(), record.family_signature.clone());
            }
        }
        if let Some((task, file_split)) = tasks_by_case.get(&record.case_id) {
            if *file_split != record.split {
                mismatches.push(format!(
                    "case '{}' is in {} task file but solution split is '{}'",
                    record.case_id,
                    file_split.as_str(),
                    record.split.as_str()
                ));
            }
            if task.family_id != record.family_id {
                mismatches.push(format!(
                    "case '{}' family_id mismatch between task and solution",
                    record.case_id
                ));
            }
            if task.family_kind != record.family_kind {
                mismatches.push(format!(
                    "case '{}' family_kind mismatch between task and solution",
                    record.case_id
                ));
            }
        }
    }

    // 6. Recompute signatures and overlap audit from task-derived values.
    // Tasks that failed invariants are never passed to the scorer.
    let mut audit_rows: Vec<(String, String, Split, String)> = Vec::new();
    let mut canonical_by_case: HashMap<String, (Split, String, String)> = HashMap::new();
    for stored in &stored_records {
        let (task, _file_split) = match tasks_by_case.get(&stored.case_id) {
            Some(pair) => pair,
            None => continue,
        };
        if invalid_cases.contains(&stored.case_id) {
            continue;
        }
        let kind_split_ok = FamilyKind::parse(&task.family_kind)
            .map(|kind| kind.split() == stored.split)
            .unwrap_or(false);
        if !kind_split_ok {
            mismatches.push(format!(
                "case '{}': family_kind '{}' is not on its declared held-out split side '{}'",
                stored.case_id,
                task.family_kind,
                stored.split.as_str()
            ));
        }
        match expected_by_case.get(&stored.case_id) {
            Some(expected) => {
                if expected.split != stored.split {
                    mismatches.push(format!(
                        "case '{}': split differs from regenerated family split",
                        stored.case_id
                    ));
                }
                if expected.family_signature != stored.family_signature {
                    mismatches.push(format!(
                        "case '{}': family_signature does not match regenerated family",
                        stored.case_id
                    ));
                }
                if expected.instance_signature != stored.instance_signature {
                    mismatches.push(format!(
                        "case '{}': instance_signature does not match regenerated case",
                        stored.case_id
                    ));
                }
                if expected.task != *task {
                    mismatches.push(format!(
                        "case '{}': task inputs differ from regenerated case",
                        stored.case_id
                    ));
                }
            }
            None => mismatches.push(format!(
                "case '{}': not produced by regenerating seed {}",
                stored.case_id, manifest.seed
            )),
        }
        let expected_family_sig = family_signature(&task.weights, task.demand, task.horizon);
        if expected_family_sig != stored.family_signature {
            mismatches.push(format!(
                "case '{}': stored family_signature does not match task inputs",
                stored.case_id
            ));
        }
        let expected_instance_sig = task_instance_signature(task);
        if expected_instance_sig != stored.instance_signature {
            mismatches.push(format!(
                "case '{}': stored instance_signature does not match task input",
                stored.case_id
            ));
        }
        audit_rows.push((
            stored.family_id.clone(),
            expected_family_sig.clone(),
            stored.split,
            expected_instance_sig.clone(),
        ));
        canonical_by_case.insert(
            stored.case_id.clone(),
            (stored.split, expected_family_sig, expected_instance_sig),
        );
    }

    let audit = audit_signatures(&audit_rows);
    if audit != manifest.audit {
        mismatches.push(format!(
            "overlap audit mismatch: manifest {:?} vs recomputed {:?}",
            manifest.audit, audit
        ));
    }
    if !audit.is_clean() {
        mismatches.push(format!(
            "overlap audit is not clean: family_overlaps={} instance_overlaps={} cross_split_family={} cross_split_instance={}",
            audit.family_overlaps,
            audit.instance_overlaps,
            audit.cross_split_family_overlaps,
            audit.cross_split_instance_overlaps
        ));
    }
    let overlap_free = audit.is_clean();

    // 7. Recompute ground truth, policy outcomes, and eligibility from the
    // canonical task-derived signatures.
    let mut recomputed_records: Vec<CaseRecord> = Vec::new();
    let mut policy_count = 0usize;
    for stored in &stored_records {
        let (task, _file_split) = match tasks_by_case.get(&stored.case_id) {
            Some(pair) => pair,
            None => continue,
        };
        if invalid_cases.contains(&stored.case_id) {
            continue;
        }
        let (split, family_sig, instance_sig) = match canonical_by_case.get(&stored.case_id) {
            Some(values) => values,
            None => continue,
        };
        let recomputed = evaluate_case(task, *split, family_sig, instance_sig, overlap_free);
        if recomputed.truth != stored.truth {
            mismatches.push(format!(
                "case '{}': ground truth mismatch (stored feasible={} cost={:?}, recomputed feasible={} cost={:?})",
                stored.case_id,
                stored.truth.feasible,
                stored.truth.optimal_cost,
                recomputed.truth.feasible,
                recomputed.truth.optimal_cost
            ));
        }
        for (got, want) in recomputed
            .policy_outcomes
            .iter()
            .zip(stored.policy_outcomes.iter())
        {
            policy_count += 1;
            if got != want {
                mismatches.push(format!(
                    "case '{}': policy '{}' outcome mismatch",
                    stored.case_id, want.policy
                ));
            }
            if got.policy != want.policy {
                mismatches.push(format!(
                    "case '{}': policy order mismatch ('{}' vs '{}')",
                    stored.case_id, got.policy, want.policy
                ));
            }
        }
        if recomputed.release_eligible != stored.release_eligible {
            mismatches.push(format!(
                "case '{}': release_eligible mismatch",
                stored.case_id
            ));
        }
        if recomputed.training_eligible != stored.training_eligible {
            mismatches.push(format!(
                "case '{}': training_eligible mismatch",
                stored.case_id
            ));
        }
        if let Some(index) = stored_json_by_case.get(&stored.case_id) {
            if solution_to_json(&recomputed) != solution_jsons[*index] {
                mismatches.push(format!(
                    "case '{}': stored solution record differs from canonical recomputation",
                    stored.case_id
                ));
            }
        }
        recomputed_records.push(recomputed);
    }

    // Cross-split family check.
    let public_families: HashSet<String> = stored_records
        .iter()
        .filter(|r| r.split.is_public())
        .map(|r| r.family_id.clone())
        .collect();
    let private_families: HashSet<String> = stored_records
        .iter()
        .filter(|r| !r.split.is_public())
        .map(|r| r.family_id.clone())
        .collect();
    for family in public_families.intersection(&private_families) {
        mismatches.push(format!(
            "family '{}' appears in both public and private splits",
            family
        ));
    }

    // 8. Metrics comparison.
    let recomputed_metrics = metrics_json(&recomputed_records, manifest.seed);
    let stored_metrics_text = read_text(&bundle_dir.join("metrics.json"))?;
    let stored_metrics = json::parse(&stored_metrics_text)
        .map_err(|e| format!("metrics.json: invalid JSON: {}", e))?;
    if recomputed_metrics != stored_metrics {
        mismatches.push("metrics.json differs from recomputed metrics".to_string());
    }

    // 9. Manifest consistency.
    let public_count = public_tasks.len();
    let private_count = private_tasks.len();
    let release_count = stored_records.iter().filter(|r| r.release_eligible).count();
    let training_count = stored_records
        .iter()
        .filter(|r| r.training_eligible)
        .count();
    let expected_total = manifest.families_total * manifest.variants_per_family;
    if manifest.cases_total != stored_records.len()
        || manifest.cases_public != public_count
        || manifest.cases_private != private_count
        || manifest.families_total != audit.families
        || manifest.families_public != public_families.len()
        || manifest.families_private != private_families.len()
        || manifest.release_eligible_cases != release_count
        || manifest.training_eligible_cases != training_count
        || manifest.skipped_variants + manifest.cases_total != expected_total
    {
        mismatches.push("manifest counts are inconsistent with bundle contents".to_string());
    }
    let expected_limitations: Vec<String> = LIMITATIONS.iter().map(|s| s.to_string()).collect();
    if manifest.limitations != expected_limitations {
        mismatches.push("manifest limitations differ from generator limitations".to_string());
    }
    let expected_hash_paths: Vec<&str> = vec![
        "public/tasks.jsonl",
        "private/tasks.jsonl",
        "private/solutions.jsonl",
        "metrics.json",
    ];
    let hash_paths: Vec<&str> = manifest
        .input_hashes
        .iter()
        .map(|(p, _)| p.as_str())
        .collect();
    if hash_paths != expected_hash_paths {
        mismatches
            .push("manifest input_hashes does not list the expected bundle files".to_string());
    }
    if manifest.generator_version != GENERATOR_VERSION {
        mismatches.push(format!(
            "manifest generator_version '{}' differs from '{}'",
            manifest.generator_version, GENERATOR_VERSION
        ));
    }

    Ok(ReplayReport {
        cases_checked: recomputed_records.len(),
        public_cases: public_count,
        private_cases: private_count,
        policies_checked: policy_count,
        mismatches,
    })
}
