//! Replanning policies (greedy, repair, exact), allocation cost, and suffix verification.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::model::ReplanInput;

/// Output of a replanning policy for the remaining suffix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolicyOutput {
    Allocation(Vec<u64>),
    Impossible { justification: String },
}

impl PolicyOutput {
    pub fn verdict_str(&self) -> &'static str {
        match self {
            PolicyOutput::Allocation(_) => "feasible",
            PolicyOutput::Impossible { .. } => "impossible",
        }
    }

    pub fn allocation(&self) -> Option<&[u64]> {
        match self {
            PolicyOutput::Allocation(a) => Some(a),
            PolicyOutput::Impossible { .. } => None,
        }
    }

    pub fn justification(&self) -> Option<&str> {
        match self {
            PolicyOutput::Allocation(_) => None,
            PolicyOutput::Impossible { justification } => Some(justification),
        }
    }
}

/// Quadratic cost of an allocation: sum_i weights[i] * alloc[i]^2.
/// Returns None on overflow or mismatched lengths.
pub fn allocation_cost(weights: &[u64], alloc: &[u64]) -> Option<u64> {
    if weights.len() != alloc.len() {
        return None;
    }
    let mut total: u64 = 0;
    for (w, x) in weights.iter().zip(alloc.iter()) {
        let sq = x.checked_mul(*x)?;
        let term = w.checked_mul(sq)?;
        total = total.checked_add(term)?;
    }
    Some(total)
}

/// Allocate `need` additional units starting from `start`, always taking the
/// smallest available marginal quadratic cost. For separable convex quadratic
/// integer allocation this yields an exact optimum. Returns None if the total
/// headroom is smaller than `need`.
pub fn allocate_by_marginal(
    weights: &[u64],
    caps: &[u64],
    start: &[u64],
    need: u64,
) -> Option<Vec<u64>> {
    let n = weights.len();
    if caps.len() != n || start.len() != n {
        return None;
    }
    let mut alloc = start.to_vec();
    let mut headroom = 0u64;
    for i in 0..n {
        if alloc[i] > caps[i] {
            return None;
        }
        headroom = headroom.saturating_add(caps[i] - alloc[i]);
    }
    if headroom < need {
        return None;
    }

    // (next_unit)^2 - (next_unit - 1)^2 == 2*next_unit - 1, computed with
    // checked arithmetic so overflow is rejected instead of saturating to an
    // incorrect ordering between resources.
    let marginal = |i: usize, next_unit: u64| -> Option<u64> {
        let increment = next_unit.checked_mul(2)?.checked_sub(1)?;
        weights[i].checked_mul(increment)
    };

    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for i in 0..n {
        if alloc[i] < caps[i] {
            heap.push(Reverse((marginal(i, alloc[i] + 1)?, i)));
        }
    }

    let mut added = 0u64;
    while added < need {
        let Reverse((cost, i)) = heap.pop()?;
        let expected = marginal(i, alloc[i] + 1)?;
        if cost != expected {
            return None;
        }
        alloc[i] += 1;
        added += 1;
        if alloc[i] < caps[i] {
            heap.push(Reverse((marginal(i, alloc[i] + 1)?, i)));
        }
    }
    Some(alloc)
}

fn total_capacity(remaining_caps: &[u64]) -> u64 {
    remaining_caps
        .iter()
        .fold(0u64, |acc, c| acc.saturating_add(*c))
}

/// Greedy policy: fill remaining demand from the lowest-weight resource first,
/// ignoring the convexity of the quadratic cost. Declares impossible when total
/// remaining capacity is below remaining demand.
pub fn greedy_policy(input: &ReplanInput) -> PolicyOutput {
    let n = input.weights.len();
    if input.remaining_caps.len() != n {
        return PolicyOutput::Impossible {
            justification: "input dimensions are inconsistent".to_string(),
        };
    }
    let total = total_capacity(&input.remaining_caps);
    if total < input.remaining_demand {
        return PolicyOutput::Impossible {
            justification: format!(
                "total remaining capacity {} is below remaining demand {}",
                total, input.remaining_demand
            ),
        };
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| input.weights[a].cmp(&input.weights[b]).then(a.cmp(&b)));

    let mut alloc = vec![0u64; n];
    let mut need = input.remaining_demand;
    for i in order {
        if need == 0 {
            break;
        }
        let give = need.min(input.remaining_caps[i]);
        alloc[i] = give;
        need -= give;
    }
    if need > 0 {
        PolicyOutput::Impossible {
            justification: format!(
                "remaining demand {} cannot be met after filling capacities",
                input.remaining_demand
            ),
        }
    } else {
        PolicyOutput::Allocation(alloc)
    }
}

/// Repair policy: keep the pre-event planned suffix where it still fits after
/// the capacity loss, clip overflow on disrupted resources, then refill the
/// clipped units from the lowest-weight resources with remaining headroom.
/// Declares impossible when total remaining capacity is below remaining demand.
pub fn repair_policy(input: &ReplanInput) -> PolicyOutput {
    let n = input.weights.len();
    if input.remaining_caps.len() != n || input.planned_suffix.len() != n {
        return PolicyOutput::Impossible {
            justification: "input dimensions are inconsistent".to_string(),
        };
    }
    let total = total_capacity(&input.remaining_caps);
    if total < input.remaining_demand {
        return PolicyOutput::Impossible {
            justification: format!(
                "total remaining capacity {} is below remaining demand {} after preserving the locked prefix",
                total, input.remaining_demand
            ),
        };
    }

    let mut alloc = vec![0u64; n];
    let mut assigned: u64 = 0;
    for i in 0..n {
        alloc[i] = input.planned_suffix[i].min(input.remaining_caps[i]);
        assigned = assigned.saturating_add(alloc[i]);
    }
    if assigned > input.remaining_demand {
        return PolicyOutput::Impossible {
            justification: format!(
                "planned suffix {} exceeds remaining demand {}; input is inconsistent",
                assigned, input.remaining_demand
            ),
        };
    }

    let mut need = input.remaining_demand - assigned;
    if need > 0 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| input.weights[a].cmp(&input.weights[b]).then(a.cmp(&b)));
        for i in order {
            if need == 0 {
                break;
            }
            let headroom = input.remaining_caps[i] - alloc[i];
            let give = need.min(headroom);
            alloc[i] += give;
            need -= give;
        }
    }

    if need > 0 {
        PolicyOutput::Impossible {
            justification: format!(
                "total remaining capacity {} is below remaining demand {} after repairing the planned suffix",
                total, input.remaining_demand
            ),
        }
    } else {
        PolicyOutput::Allocation(alloc)
    }
}

/// Exact policy: minimize the separable convex quadratic suffix cost subject to
/// capacities and remaining demand by taking the globally cheapest marginal
/// unit increments. For integer allocations this is exact.
pub fn exact_policy(input: &ReplanInput) -> PolicyOutput {
    let n = input.weights.len();
    if input.remaining_caps.len() != n {
        return PolicyOutput::Impossible {
            justification: "input dimensions are inconsistent".to_string(),
        };
    }
    let total = total_capacity(&input.remaining_caps);
    if total < input.remaining_demand {
        return PolicyOutput::Impossible {
            justification: format!(
                "total remaining capacity {} is below remaining demand {}",
                total, input.remaining_demand
            ),
        };
    }
    let start = vec![0u64; n];
    match allocate_by_marginal(
        &input.weights,
        &input.remaining_caps,
        &start,
        input.remaining_demand,
    ) {
        Some(alloc) => PolicyOutput::Allocation(alloc),
        None => PolicyOutput::Impossible {
            justification: format!(
                "remaining demand {} cannot be met by available capacity",
                input.remaining_demand
            ),
        },
    }
}

/// Verification of a suffix allocation against the replanning input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verification {
    pub valid: bool,
    pub cost: Option<u64>,
    pub errors: Vec<String>,
}

/// Verify dimensions, nonnegativity, caps, demand, and that the locked prefix is
/// untouched. Feasibility is checked before cost is computed.
pub fn verify_allocation(input: &ReplanInput, alloc: &[u64]) -> Verification {
    let mut errors: Vec<String> = Vec::new();
    let n = input.weights.len();
    if alloc.len() != n {
        errors.push(format!(
            "allocation length {} does not match {} resources",
            alloc.len(),
            n
        ));
    }
    if input.remaining_caps.len() != n {
        errors.push(format!(
            "remaining_caps length {} does not match {} resources",
            input.remaining_caps.len(),
            n
        ));
    }
    if input.locked_prefix.len() != n {
        errors.push(format!(
            "locked_prefix length {} does not match {} resources",
            input.locked_prefix.len(),
            n
        ));
    }
    if !errors.is_empty() {
        return Verification {
            valid: false,
            cost: None,
            errors,
        };
    }

    let mut total: u64 = 0;
    for i in 0..n {
        if alloc[i] > input.remaining_caps[i] {
            errors.push(format!(
                "resource {}: suffix allocation {} exceeds remaining capacity {} (locked prefix of {} units must stay locked)",
                i, alloc[i], input.remaining_caps[i], input.locked_prefix[i]
            ));
        }
        total = total.saturating_add(alloc[i]);
    }
    if total != input.remaining_demand {
        errors.push(format!(
            "suffix total {} does not match remaining demand {}",
            total, input.remaining_demand
        ));
    }

    if !errors.is_empty() {
        return Verification {
            valid: false,
            cost: None,
            errors,
        };
    }
    // Feasibility is separate from score overflow: an allocation that meets the
    // constraints stays valid even when its u64 cost cannot be represented.
    let cost = allocation_cost(&input.weights, alloc);
    if cost.is_none() {
        errors.push("cost computation overflowed u64".to_string());
    }
    Verification {
        valid: true,
        cost,
        errors,
    }
}
