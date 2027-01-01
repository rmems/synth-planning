//! Seeded generation of replanning benchmark families, variants, and overlap audits.

use std::collections::{HashMap, HashSet};

use crate::model::ReplanTask;
use crate::policies::allocate_by_marginal;
use crate::rng::{mix_seed, Rng};
use crate::sha256::sha256_hex_str;

pub const GENERATOR_VERSION: &str = "0.1.0";
pub const GENERATOR_REVISION: &str = "synth-planning 0.1.0 (rev 2)";
pub const HORIZON: u32 = 5;

/// Bundle split. The split unit is the underlying family (base scenario):
/// variants of a family never cross splits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Split {
    Public,
    Private,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Public => "public",
            Split::Private => "private",
        }
    }

    pub fn parse(text: &str) -> Option<Split> {
        match text {
            "public" => Some(Split::Public),
            "private" => Some(Split::Private),
            _ => None,
        }
    }

    pub fn is_public(self) -> bool {
        matches!(self, Split::Public)
    }
}

/// Underlying constraint families that shape base scenarios.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FamilyKind {
    Balanced,
    ExactCaps,
    Tight,
    WeightTies,
    SkewedCheap,
    WideCaps,
}

impl FamilyKind {
    pub const ALL: [FamilyKind; 6] = [
        FamilyKind::Balanced,
        FamilyKind::ExactCaps,
        FamilyKind::Tight,
        FamilyKind::WeightTies,
        FamilyKind::SkewedCheap,
        FamilyKind::WideCaps,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            FamilyKind::Balanced => "balanced",
            FamilyKind::ExactCaps => "exact_caps",
            FamilyKind::Tight => "tight",
            FamilyKind::WeightTies => "weight_ties",
            FamilyKind::SkewedCheap => "skewed_cheap",
            FamilyKind::WideCaps => "wide_caps",
        }
    }

    pub fn parse(text: &str) -> Option<FamilyKind> {
        match text {
            "balanced" => Some(FamilyKind::Balanced),
            "exact_caps" => Some(FamilyKind::ExactCaps),
            "tight" => Some(FamilyKind::Tight),
            "weight_ties" => Some(FamilyKind::WeightTies),
            "skewed_cheap" => Some(FamilyKind::SkewedCheap),
            "wide_caps" => Some(FamilyKind::WideCaps),
            _ => None,
        }
    }

    /// Held-out assignment of a constraint family kind. Public kinds are
    /// balanced, tight, and skewed_cheap; private kinds are exact_caps,
    /// weight_ties, and wide_caps.
    pub fn split(self) -> Split {
        match self {
            FamilyKind::Balanced | FamilyKind::Tight | FamilyKind::SkewedCheap => Split::Public,
            FamilyKind::ExactCaps | FamilyKind::WeightTies | FamilyKind::WideCaps => Split::Private,
        }
    }
}

/// Benchmark configuration.
#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub seed: u64,
    pub families: usize,
    pub variants_per_family: usize,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            seed: 3003,
            families: 12,
            variants_per_family: 4,
        }
    }
}

/// An underlying base scenario before any variant is derived from it.
#[derive(Clone, Debug)]
pub struct BaseFamily {
    pub family_index: usize,
    pub family_id: String,
    pub kind: FamilyKind,
    pub split: Split,
    pub weights: Vec<u64>,
    pub caps: Vec<u64>,
    pub demand: u64,
    pub horizon: u32,
    pub seed: u64,
    pub signature: String,
}

/// A generated benchmark case (public task plus split bookkeeping).
#[derive(Clone, Debug)]
pub struct GeneratedCase {
    pub task: ReplanTask,
    pub split: Split,
    pub family_index: usize,
    pub family_signature: String,
    pub instance_signature: String,
}

/// Generate base families. Splitting happens here, before any variant exists,
/// so all variants of a family inherit its split. Family signatures are kept
/// unique so no two families (e.g. one public, one private) overlap.
pub fn generate_families(cfg: &BenchConfig) -> Vec<BaseFamily> {
    let mut families = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for index in 0..cfg.families {
        let kind = FamilyKind::ALL[index % FamilyKind::ALL.len()];
        let split = kind.split();
        let mut salt = 0u64;
        loop {
            let seed = mix_seed(cfg.seed, "family", (index as u64) * 1000 + salt);
            let mut rng = Rng::new(seed);
            let (weights, caps, demand) = sample_scenario(&mut rng, kind);
            let horizon = HORIZON;
            let signature = family_signature(&weights, demand, horizon);
            if seen.insert(signature.clone()) {
                families.push(BaseFamily {
                    family_index: index,
                    family_id: format!("fam-{:02}", index + 1),
                    kind,
                    split,
                    weights,
                    caps,
                    demand,
                    horizon,
                    seed,
                    signature,
                });
                break;
            }
            salt += 1;
            assert!(
                salt <= 10_000,
                "could not generate a unique family signature for family index {}",
                index
            );
        }
    }
    families
}

fn sample_scenario(rng: &mut Rng, kind: FamilyKind) -> (Vec<u64>, Vec<u64>, u64) {
    for _attempt in 0..1000 {
        let (weights, caps, demand) = match kind {
            FamilyKind::Balanced => {
                let n = rng.range(2, 4) as usize;
                let weights: Vec<u64> = (0..n).map(|_| rng.range(1, 9)).collect();
                let caps: Vec<u64> = (0..n).map(|_| rng.range(3, 10)).collect();
                let total: u64 = caps.iter().sum();
                let slack = rng.range(1, (total / 3).max(1));
                (weights, caps, total.saturating_sub(slack))
            }
            FamilyKind::ExactCaps => {
                let n = rng.range(2, 4) as usize;
                let weights: Vec<u64> = (0..n).map(|_| rng.range(1, 9)).collect();
                let caps: Vec<u64> = (0..n).map(|_| rng.range(2, 8)).collect();
                let total: u64 = caps.iter().sum();
                (weights, caps, total)
            }
            FamilyKind::Tight => {
                let n = rng.range(2, 4) as usize;
                let weights: Vec<u64> = (0..n).map(|_| rng.range(1, 9)).collect();
                let caps: Vec<u64> = (0..n).map(|_| rng.range(3, 9)).collect();
                let total: u64 = caps.iter().sum();
                let slack = rng.range(1, 2.min(total - 1));
                (weights, caps, total - slack)
            }
            FamilyKind::WeightTies => {
                let n = rng.range(3, 4) as usize;
                let w1 = rng.range(1, 5);
                let w2 = rng.range(1, 5);
                let mut weights = Vec::with_capacity(n);
                for i in 0..n {
                    weights.push(if i % 2 == 0 { w1 } else { w2 });
                }
                if n >= 3 {
                    // Guarantee at least one explicit tie.
                    weights[2] = weights[0];
                }
                let caps: Vec<u64> = (0..n).map(|_| rng.range(3, 9)).collect();
                let total: u64 = caps.iter().sum();
                let slack = rng.range(1, (total / 3).max(1));
                (weights, caps, total.saturating_sub(slack))
            }
            FamilyKind::SkewedCheap => {
                let n = rng.range(2, 4) as usize;
                let mut weights = vec![1u64];
                for _ in 1..n {
                    weights.push(rng.range(5, 11));
                }
                let mut caps = vec![rng.range(2, 6)];
                for _ in 1..n {
                    caps.push(rng.range(3, 9));
                }
                let total: u64 = caps.iter().sum();
                let slack = rng.range(1, (total / 5).max(1));
                let mut demand = total.saturating_sub(slack);
                if demand <= caps[0] && caps[0] < total {
                    // Force the expensive resources to be needed in any solution.
                    demand = caps[0] + 1;
                }
                (weights, caps, demand)
            }
            FamilyKind::WideCaps => {
                let n = rng.range(4, 5) as usize;
                let weights: Vec<u64> = (0..n).map(|_| rng.range(1, 6)).collect();
                let caps: Vec<u64> = (0..n).map(|_| rng.range(6, 12)).collect();
                let total: u64 = caps.iter().sum();
                let slack = rng.range(1, (total / 4).max(1));
                (weights, caps, total.saturating_sub(slack))
            }
        };
        let total: u64 = caps.iter().sum();
        if !weights.is_empty()
            && weights.iter().all(|w| *w >= 1)
            && caps.iter().all(|c| *c >= 1)
            && demand >= 1
            && demand <= total
        {
            return (weights, caps, demand);
        }
    }
    // Deterministic fallback; never reached for the family kinds above.
    (vec![1, 4], vec![6, 10], 10)
}

fn split_over_horizon(x: &[u64], horizon: u32) -> Vec<Vec<u64>> {
    let h = horizon.max(1) as u64;
    let mut plan = vec![vec![0u64; x.len()]; horizon.max(1) as usize];
    for (i, &total) in x.iter().enumerate() {
        let base = total / h;
        let rem = total % h;
        for (p, row) in plan.iter_mut().enumerate() {
            row[i] = base + if (p as u64) < rem { 1 } else { 0 };
        }
    }
    plan
}

fn remaining_caps_after(
    caps: &[u64],
    locked: &[u64],
    event_resource: usize,
    event_loss: u64,
) -> Vec<u64> {
    (0..caps.len())
        .map(|i| {
            let after = if i == event_resource {
                caps[i].saturating_sub(event_loss)
            } else {
                caps[i]
            };
            after.saturating_sub(locked[i])
        })
        .collect()
}

fn candidate_losses(cap: u64, locked: u64) -> Vec<u64> {
    let mut losses = vec![
        1u64,
        2u64,
        (cap / 2).max(1),
        cap.saturating_sub(locked).max(1).min(cap.max(1)),
        cap.max(1),
    ];
    losses.retain(|l| *l >= 1 && *l <= cap.max(1));
    losses.sort_unstable();
    losses.dedup();
    losses
}

#[derive(Clone, Copy, Debug)]
struct EventChoice {
    resource: usize,
    loss: u64,
}

/// Counts of variant construction outcomes reported in the bundle manifest.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VariantReport {
    pub capacity_adjustments_applied: usize,
    pub capacity_adjustments_skipped: usize,
    pub feasible_targets_generated: usize,
    pub infeasible_targets_generated: usize,
    pub targets_skipped: usize,
}

/// Pick a deterministic capacity-loss event whose post-event feasibility matches
/// the target. Returns `None` when no candidate can realize the target (for
/// example zero-slack `exact_caps` families where any real capacity loss makes
/// the remaining demand infeasible); callers skip such variants and report it.
fn choose_event(
    caps: &[u64],
    locked: &[u64],
    planned_suffix: &[u64],
    remaining_demand: u64,
    target_feasible: bool,
    family_index: usize,
    variant: usize,
) -> Option<EventChoice> {
    let n = caps.len();
    let rotate = (family_index + variant) % n;
    let mut order: Vec<usize> = (0..n).collect();
    // Prefer resources that still carry planned suffix after the event, then
    // rotate deterministically so variants spread across resources.
    order.sort_by_key(|&i| {
        let zero_suffix = usize::from(planned_suffix[i] == 0);
        let rotated = (i + n - rotate) % n;
        (zero_suffix, rotated)
    });

    for &r in &order {
        for loss in candidate_losses(caps[r], locked[r]) {
            let remaining = remaining_caps_after(caps, locked, r, loss);
            let total: u64 = remaining
                .iter()
                .fold(0u64, |acc, cap| acc.saturating_add(*cap));
            let feasible = total >= remaining_demand;
            if feasible == target_feasible {
                return Some(EventChoice { resource: r, loss });
            }
        }
    }
    None
}

/// Generate all variants for all families. Even variants target a feasible
/// post-event suffix and odd variants target an infeasible one; variants whose
/// target cannot be realized, or whose instance signature overlaps an existing
/// case, are skipped and reported. Capacity and timing perturbations follow a
/// fixed four-variant matrix (capacity +1, -1 when still feasible, or none;
/// interruption timing cycling over early, mid, late periods).
pub fn generate_cases(
    cfg: &BenchConfig,
    families: &[BaseFamily],
) -> (Vec<GeneratedCase>, Vec<String>, VariantReport) {
    let mut cases: Vec<GeneratedCase> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut report = VariantReport::default();
    let mut seen_instances: HashSet<String> = HashSet::new();

    for family in families {
        let n = family.weights.len();
        for v in 0..cfg.variants_per_family {
            let case_id = format!("{}-v{}", family.family_id, v);

            // Capacity variant: adjust one resource's capacity, keeping the base demand feasible.
            let mut caps = family.caps.clone();
            let cv = (family.family_index + v) % n;
            let delta: i64 = match v % 4 {
                1 => 1,
                2 => -1,
                _ => 0,
            };
            if delta != 0 {
                let adjusted = (caps[cv] as i64 + delta).max(1) as u64;
                let mut candidate_caps = caps.clone();
                candidate_caps[cv] = adjusted;
                let total: u64 = candidate_caps.iter().sum();
                // A -1 adjustment is skipped when it would make the base demand
                // infeasible (for example zero-slack exact_caps families).
                if total >= family.demand && adjusted != caps[cv] {
                    caps = candidate_caps;
                    report.capacity_adjustments_applied += 1;
                } else {
                    report.capacity_adjustments_skipped += 1;
                }
            }

            let weights = family.weights.clone();
            let demand = family.demand;
            let horizon = family.horizon;
            let base_alloc = match allocate_by_marginal(&weights, &caps, &vec![0u64; n], demand) {
                Some(a) => a,
                None => {
                    skipped.push(format!(
                        "{case_id}: base demand infeasible after capacity variant"
                    ));
                    continue;
                }
            };
            let nominal_plan = split_over_horizon(&base_alloc, horizon);

            // Interruption timing variant: early, mid, late periods with demand left over.
            let timing_candidates = [1u32, 2, 3, horizon];
            let mut valid_times: Vec<u32> = Vec::new();
            for time in timing_candidates {
                let t = time.min(horizon).max(1);
                let mut locked_sum = 0u64;
                for (p, row) in nominal_plan.iter().enumerate() {
                    if (p as u32) + 1 < t {
                        locked_sum += row.iter().sum::<u64>();
                    }
                }
                if locked_sum < demand && !valid_times.contains(&t) {
                    valid_times.push(t);
                }
            }
            let event_period = match valid_times.get(v % valid_times.len().max(1)) {
                Some(t) => *t,
                None => 1,
            };

            let mut locked_prefix = vec![0u64; n];
            let mut planned_suffix = vec![0u64; n];
            for (p, row) in nominal_plan.iter().enumerate() {
                let destination = if (p as u32) + 1 < event_period {
                    &mut locked_prefix
                } else {
                    &mut planned_suffix
                };
                for (i, value) in row.iter().enumerate() {
                    destination[i] += *value;
                }
            }
            let remaining_demand: u64 = demand - locked_prefix.iter().sum::<u64>();

            let target_feasible = v % 2 == 0;
            let choice = match choose_event(
                &caps,
                &locked_prefix,
                &planned_suffix,
                remaining_demand,
                target_feasible,
                family.family_index,
                v,
            ) {
                Some(choice) => choice,
                None => {
                    report.targets_skipped += 1;
                    skipped.push(format!(
                        "{case_id}: no event candidate realizes target {}",
                        if target_feasible {
                            "feasible"
                        } else {
                            "infeasible"
                        }
                    ));
                    continue;
                }
            };
            if target_feasible {
                report.feasible_targets_generated += 1;
            } else {
                report.infeasible_targets_generated += 1;
            }
            let remaining_caps =
                remaining_caps_after(&caps, &locked_prefix, choice.resource, choice.loss);

            let instance_signature = instance_signature(
                &weights,
                &remaining_caps,
                remaining_demand,
                &locked_prefix,
                &planned_suffix,
            );
            if !seen_instances.insert(instance_signature.clone()) {
                skipped.push(format!(
                    "{case_id}: instance signature overlaps an existing case"
                ));
                continue;
            }

            let task = ReplanTask {
                case_id: case_id.clone(),
                family_id: family.family_id.clone(),
                family_kind: family.kind.as_str().to_string(),
                variant: v as u32,
                horizon,
                event_period,
                event_resource: choice.resource,
                event_loss: choice.loss,
                weights,
                initial_caps: caps,
                demand,
                nominal_plan,
                locked_prefix,
                remaining_demand,
                remaining_caps,
            };
            if let Err(errors) = task.check_invariants() {
                skipped.push(format!(
                    "{case_id}: generated task failed invariants: {}",
                    errors.join("; ")
                ));
                continue;
            }
            cases.push(GeneratedCase {
                task,
                split: family.split,
                family_index: family.family_index,
                family_signature: family.signature.clone(),
                instance_signature,
            });
        }
    }
    (cases, skipped, report)
}

/// Canonical signature of an underlying family. Built from fields that are
/// invariant across a family's variants (weights, demand, horizon), so replay
/// can recompute it from any variant task and tie stored signatures to inputs.
pub fn family_signature(weights: &[u64], demand: u64, horizon: u32) -> String {
    let mut sorted = weights.to_vec();
    sorted.sort_unstable();
    let mut text = format!("family|v2|h={}|d={}|", horizon, demand);
    for w in sorted {
        text.push_str(&format!("w{};", w));
    }
    sha256_hex_str(&text)
}

/// Canonical signature of a post-event instance (constraint structure + locked prefix).
pub fn instance_signature(
    weights: &[u64],
    remaining_caps: &[u64],
    remaining_demand: u64,
    locked: &[u64],
    planned_suffix: &[u64],
) -> String {
    let n = weights.len();
    let mut rows: Vec<(u64, u64, u64, u64)> = (0..n)
        .map(|i| {
            (
                weights.get(i).copied().unwrap_or(0),
                remaining_caps.get(i).copied().unwrap_or(0),
                locked.get(i).copied().unwrap_or(0),
                planned_suffix.get(i).copied().unwrap_or(0),
            )
        })
        .collect();
    rows.sort_unstable();
    let mut text = format!("instance|v1|r={}|", remaining_demand);
    for (w, c, l, s) in rows {
        text.push_str(&format!("w{}c{}l{}s{};", w, c, l, s));
    }
    sha256_hex_str(&text)
}

/// Instance signature recomputed from a task (used by offline replay).
pub fn task_instance_signature(task: &ReplanTask) -> String {
    let suffix = task.planned_suffix();
    instance_signature(
        &task.weights,
        &task.remaining_caps,
        task.remaining_demand,
        &task.locked_prefix,
        &suffix,
    )
}

/// Overlap audit over the family split and generated instances.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OverlapAudit {
    pub families: usize,
    pub instances: usize,
    pub family_overlaps: usize,
    pub instance_overlaps: usize,
    pub cross_split_family_overlaps: usize,
    pub cross_split_instance_overlaps: usize,
}

impl OverlapAudit {
    pub fn is_clean(&self) -> bool {
        self.family_overlaps == 0
            && self.instance_overlaps == 0
            && self.cross_split_family_overlaps == 0
            && self.cross_split_instance_overlaps == 0
    }
}

/// Audit a set of cases: (family_id, family_signature, split, instance_signature) per case.
pub fn audit_signatures(rows: &[(String, String, Split, String)]) -> OverlapAudit {
    let mut family_ids: HashSet<String> = HashSet::new();
    let mut family_split: HashMap<String, Split> = HashMap::new();
    let mut family_sig_to_ids: HashMap<String, HashSet<String>> = HashMap::new();
    let mut inst_to_splits: HashMap<String, Vec<Split>> = HashMap::new();

    for (family_id, family_sig, split, inst_sig) in rows {
        family_ids.insert(family_id.clone());
        family_split.insert(family_id.clone(), *split);
        family_sig_to_ids
            .entry(family_sig.clone())
            .or_default()
            .insert(family_id.clone());
        inst_to_splits
            .entry(inst_sig.clone())
            .or_default()
            .push(*split);
    }

    let family_overlaps: usize = family_sig_to_ids
        .values()
        .map(|ids| ids.len().saturating_sub(1))
        .sum();
    let cross_split_family_overlaps = family_sig_to_ids
        .values()
        .filter(|ids| {
            let mut has_public = false;
            let mut has_private = false;
            for id in ids.iter() {
                match family_split.get(id) {
                    Some(Split::Public) => has_public = true,
                    Some(Split::Private) => has_private = true,
                    None => {}
                }
            }
            has_public && has_private
        })
        .count();
    let instance_overlaps: usize = inst_to_splits
        .values()
        .map(|splits| splits.len().saturating_sub(1))
        .sum();
    let cross_split_instance_overlaps = inst_to_splits
        .values()
        .filter(|splits| splits.contains(&Split::Public) && splits.contains(&Split::Private))
        .count();

    OverlapAudit {
        families: family_ids.len(),
        instances: inst_to_splits.len(),
        family_overlaps,
        instance_overlaps,
        cross_split_family_overlaps,
        cross_split_instance_overlaps,
    }
}

/// Audit generated cases.
pub fn audit_cases(cases: &[GeneratedCase]) -> OverlapAudit {
    let rows: Vec<(String, String, Split, String)> = cases
        .iter()
        .map(|c| {
            (
                c.task.family_id.clone(),
                c.family_signature.clone(),
                c.split,
                c.instance_signature.clone(),
            )
        })
        .collect();
    audit_signatures(&rows)
}
