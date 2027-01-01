//! Frozen cross-check cases and a deliberately faulty policy for reporting.
//!
//! The frozen fixture records small allocation cases across exact caps, ties
//! and impossible demands. Verification compares the independent enumerator,
//! the analytic solver and a deliberately faulty policy against enumeration.

use std::collections::BTreeMap;

use crate::Problem;
use crate::enumerator::{Enumeration, enumerate_integer};
use serde::{Deserialize, Serialize};

/// Kind of edge case represented by a frozen fixture entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    ExactCaps,
    Ties,
    General,
    Impossible,
}

impl Category {
    /// Stable fixture name for reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExactCaps => "exact_caps",
            Self::Ties => "ties",
            Self::General => "general",
            Self::Impossible => "impossible",
        }
    }
}

/// One frozen small allocation problem.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenCase {
    pub seed: u64,
    pub category: Category,
    pub demand: u32,
    pub weights: Vec<u32>,
    pub caps: Vec<u32>,
}

impl FrozenCase {
    pub fn problem(&self) -> Problem {
        Problem {
            demand: self.demand,
            weights: self.weights.clone(),
            caps: self.caps.clone(),
        }
    }
}

/// Frozen fixture metadata and cases.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenFixture {
    pub milestone: String,
    pub description: String,
    pub faulty_policy: String,
    pub rejection_count: usize,
    pub smallest_failing_seed: u64,
    pub cases: Vec<FrozenCase>,
}

/// A case where the deliberately faulty policy was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection {
    pub seed: u64,
    pub category: Category,
    pub reason: String,
}

/// Summary of cross-checking the frozen fixture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossCheckReport {
    pub total_cases: usize,
    pub category_counts: BTreeMap<Category, usize>,
    pub feasible_cases: usize,
    pub physically_infeasible_cases: usize,
    pub empty_grid_cases: usize,
    pub rejection_count: usize,
    pub rejections: Vec<Rejection>,
    pub smallest_failing_seed: Option<u64>,
}

impl CrossCheckReport {
    /// Human-readable report for the example binary and test logs.
    pub fn summary(&self) -> String {
        let categories = self
            .category_counts
            .iter()
            .map(|(category, count)| format!("{}={count}", category.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        let smallest = self
            .smallest_failing_seed
            .map_or_else(|| "none".to_owned(), |seed| seed.to_string());
        format!(
            "cases: {}\ncategories: {categories}\nfeasible integer cases: {}\nphysically infeasible cases: {}\nempty integer grids: {}\nfaulty policy rejections: {} (smallest failing seed: {smallest})",
            self.total_cases,
            self.feasible_cases,
            self.physically_infeasible_cases,
            self.empty_grid_cases,
            self.rejection_count,
        )
    }
}

/// Deliberately faulty policy used as a negative control.
///
/// Fills resources in index order up to their caps, ignoring weights. It is
/// feasible when capacity covers demand but misses the cheapest integer
/// allocation whenever weight order matters. On impossible demands it returns
/// an allocation that is short of demand.
pub fn faulty_index_greedy_policy(problem: &Problem) -> Vec<u32> {
    let mut remaining = problem.demand;
    problem
        .caps
        .iter()
        .map(|&cap| {
            let take = remaining.min(cap);
            remaining -= take;
            take
        })
        .collect()
}

/// Exact integer cost of a feasible allocation.
pub fn integer_cost(problem: &Problem, allocation: &[u32]) -> Result<u128, String> {
    if allocation.len() != problem.caps.len() {
        return Err(format!(
            "invalid allocation dimensions: expected {}, got {}",
            problem.caps.len(),
            allocation.len()
        ));
    }
    let mut total = 0u64;
    for (index, (&value, &cap)) in allocation.iter().zip(&problem.caps).enumerate() {
        if value > cap {
            return Err(format!(
                "capacity exceeded at index {index}: {value} > {cap}"
            ));
        }
        total += u64::from(value);
    }
    if total != u64::from(problem.demand) {
        return Err(format!(
            "demand mismatch: expected {}, got {total}",
            problem.demand
        ));
    }
    Ok(problem
        .weights
        .iter()
        .zip(allocation)
        .map(|(&weight, &value)| u128::from(weight) * u128::from(value) * u128::from(value))
        .sum())
}

/// Check a candidate integer allocation against the independent enumerator.
pub fn check_allocation_against_enumeration(
    problem: &Problem,
    allocation: &[u32],
) -> Result<(), String> {
    match enumerate_integer(problem).map_err(str::to_string)? {
        Enumeration::Feasible { cost, .. } => {
            let candidate = integer_cost(problem, allocation)?;
            if candidate == cost {
                Ok(())
            } else if candidate > cost {
                Err(format!(
                    "suboptimal integer cost {candidate} exceeds enumerated optimum {cost}"
                ))
            } else {
                Err(format!(
                    "allocation cost {candidate} is below enumerated optimum {cost}"
                ))
            }
        }
        Enumeration::EmptyGrid => Err("enumeration found no integer grid point".to_owned()),
        Enumeration::PhysicallyInfeasible => {
            Err("enumeration reports physically infeasible demand".to_owned())
        }
    }
}

/// Cross-check every frozen case and report faulty policy rejections.
pub fn cross_check(fixture: &FrozenFixture) -> Result<CrossCheckReport, String> {
    let mut category_counts = BTreeMap::new();
    let mut feasible_cases = 0usize;
    let mut physically_infeasible_cases = 0usize;
    let mut empty_grid_cases = 0usize;
    let mut rejections = Vec::new();
    for case in &fixture.cases {
        *category_counts.entry(case.category).or_insert(0) += 1;
        let problem = case.problem();
        match enumerate_integer(&problem).map_err(str::to_string)? {
            Enumeration::Feasible { .. } => feasible_cases += 1,
            Enumeration::EmptyGrid => empty_grid_cases += 1,
            Enumeration::PhysicallyInfeasible => physically_infeasible_cases += 1,
        }
        let allocation = faulty_index_greedy_policy(&problem);
        if let Err(reason) = check_allocation_against_enumeration(&problem, &allocation) {
            rejections.push(Rejection {
                seed: case.seed,
                category: case.category,
                reason,
            });
        }
    }
    let rejection_count = rejections.len();
    let smallest_failing_seed = rejections.iter().map(|rejection| rejection.seed).min();
    Ok(CrossCheckReport {
        total_cases: fixture.cases.len(),
        category_counts,
        feasible_cases,
        physically_infeasible_cases,
        empty_grid_cases,
        rejection_count,
        rejections,
        smallest_failing_seed,
    })
}
