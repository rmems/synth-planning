//! Independent exhaustive enumerator for small integer allocations.
//!
//! The enumerator walks the coarse grid directly instead of calling the analytic
//! solver or the seeded generator, so solver results can be cross-checked
//! against an independent oracle.

use crate::Problem;

/// Outcome of enumerating every allocation on a coarse grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Enumeration {
    /// At least one grid allocation satisfies demand and caps.
    Feasible {
        /// Exact integer cost `sum(weights[i] * x[i]^2)`.
        cost: u128,
        /// Cheapest grid allocation; ties prefer the lexicographically smallest vector.
        allocation: Vec<u32>,
    },
    /// Total capacity covers demand, but no grid point sums to demand within caps.
    EmptyGrid,
    /// Total capacity is below demand, so no allocation exists at any resolution.
    PhysicallyInfeasible,
}

/// Enumerate allocations whose entries are multiples of `step`.
///
/// `step = 1` visits every integer allocation. A larger step visits a coarse
/// grid; the result distinguishes a grid without a valid point
/// ([`Enumeration::EmptyGrid`]) from a problem whose total capacity is below
/// demand ([`Enumeration::PhysicallyInfeasible`]).
pub fn enumerate(problem: &Problem, step: u32) -> Result<Enumeration, &'static str> {
    if step == 0 {
        return Err("grid step must be positive");
    }
    if problem.weights.is_empty() || problem.weights.len() != problem.caps.len() {
        return Err("invalid problem dimensions");
    }
    let demand = u64::from(problem.demand);
    let capacity = problem
        .caps
        .iter()
        .map(|&cap| u64::from(cap))
        .fold(0u64, u64::saturating_add);
    if capacity < demand {
        return Ok(Enumeration::PhysicallyInfeasible);
    }
    let step_u64 = u64::from(step);
    let grid_capacity = problem
        .caps
        .iter()
        .map(|&cap| (u64::from(cap) / step_u64) * step_u64)
        .fold(0u64, u64::saturating_add);
    if demand % step_u64 != 0 || grid_capacity < demand {
        return Ok(Enumeration::EmptyGrid);
    }
    let mut current = vec![0u32; problem.caps.len()];
    let mut best: Option<(u128, Vec<u32>)> = None;
    search(problem, step, 0, demand, 0, &mut current, &mut best);
    Ok(match best {
        Some((cost, allocation)) => Enumeration::Feasible { cost, allocation },
        None => Enumeration::EmptyGrid,
    })
}

/// Enumerate every integer allocation (`step = 1`).
pub fn enumerate_integer(problem: &Problem) -> Result<Enumeration, &'static str> {
    enumerate(problem, 1)
}

fn search(
    problem: &Problem,
    step: u32,
    index: usize,
    remaining: u64,
    cost: u128,
    current: &mut [u32],
    best: &mut Option<(u128, Vec<u32>)>,
) {
    if index == problem.caps.len() {
        if remaining == 0 {
            let replace = match best {
                None => true,
                Some((best_cost, best_allocation)) => {
                    cost < *best_cost
                        || (cost == *best_cost && current.iter().lt(best_allocation.iter()))
                }
            };
            if replace {
                *best = Some((cost, current.to_vec()));
            }
        }
        return;
    }
    let step_u64 = u64::from(step);
    let max_units = u64::from(problem.caps[index] / step).min(remaining / step_u64);
    let weight = u128::from(problem.weights[index]);
    let step_squared = u128::from(step) * u128::from(step);
    for units in 0..=max_units {
        let value = units as u32 * step;
        current[index] = value;
        let added_cost = weight * u128::from(units) * u128::from(units) * step_squared;
        search(
            problem,
            step,
            index + 1,
            remaining - u64::from(value),
            cost + added_cost,
            current,
            best,
        );
    }
    current[index] = 0;
}
