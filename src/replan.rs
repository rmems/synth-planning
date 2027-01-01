use crate::{EPS, Problem, decimal_within_cap};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const REPLAN_VERSION: &str = "replan-v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Day {
    pub day: u32,
    pub problem: Problem,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Initial {
    pub version: String,
    pub seed: u64,
    pub days: Vec<Day>,
}

impl Initial {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.version != REPLAN_VERSION {
            return Err("unsupported version");
        }
        if self.days.is_empty() {
            return Err("invalid initial observation");
        }
        for (index, day) in self.days.iter().enumerate() {
            if day.day != index as u32 + 1 {
                return Err("invalid day sequence");
            }
            day.problem.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub day: u32,
    pub resource: usize,
    pub new_cap: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub version: String,
    pub seed: u64,
    pub initial_sha256: String,
    pub event: Event,
    pub locked: Vec<Vec<f64>>,
}

impl Request {
    pub fn validate(&self, initial: &Initial) -> Result<(), &'static str> {
        if self.version != REPLAN_VERSION {
            return Err("unsupported version");
        }
        if self.seed != initial.seed {
            return Err("seed mismatch");
        }
        if self.initial_sha256.len() != 64
            || !self.initial_sha256.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("invalid initial digest");
        }
        let suffix_start = self
            .event
            .day
            .checked_sub(1)
            .ok_or("event day out of horizon")? as usize;
        if suffix_start >= initial.days.len() {
            return Err("event day out of horizon");
        }
        for day in &initial.days[suffix_start..] {
            let width = day.problem.caps.len();
            if self.event.resource >= width {
                return Err("event resource out of bounds");
            }
            if self.event.new_cap > day.problem.caps[self.event.resource] {
                return Err("capacity change must not increase capacity");
            }
        }
        if self.locked.len() != suffix_start {
            return Err("locked prefix length mismatch");
        }
        for (day, allocation) in initial.days.iter().zip(&self.locked) {
            day.problem.feasible(allocation)?;
        }
        Ok(())
    }

    /// Apply the dated capacity change to a day on or after the event day.
    pub fn effective_problem(&self, day: &Day) -> Result<Problem, &'static str> {
        let mut problem = day.problem.clone();
        if day.day >= self.event.day {
            let cap = problem
                .caps
                .get_mut(self.event.resource)
                .ok_or("event resource out of bounds")?;
            *cap = (*cap).min(self.event.new_cap);
        }
        Ok(problem)
    }

    pub fn suffix_days<'a>(&self, initial: &'a Initial) -> Result<&'a [Day], &'static str> {
        let start = self
            .event
            .day
            .checked_sub(1)
            .ok_or("event day out of horizon")? as usize;
        initial.days.get(start..).ok_or("event day out of horizon")
    }

    /// Ground-truth answer: optimal suffix allocations when feasible, otherwise
    /// an impossible verdict justified by an infeasible suffix day.
    pub fn ground_truth(&self, initial: &Initial) -> Result<Answer, String> {
        initial.validate().map_err(str::to_string)?;
        self.validate(initial).map_err(str::to_string)?;
        let mut suffix = Vec::new();
        let mut possible = true;
        for day in self.suffix_days(initial).map_err(str::to_string)? {
            let problem = self.effective_problem(day).map_err(str::to_string)?;
            match problem.solve() {
                Ok(allocation) => suffix.push(allocation),
                Err(_) => {
                    possible = false;
                    break;
                }
            }
        }
        let (verdict, suffix) = if possible {
            (Verdict::Planned, Some(suffix))
        } else {
            (Verdict::Impossible, None)
        };
        Ok(Answer {
            version: REPLAN_VERSION.into(),
            seed: initial.seed,
            initial_sha256: self.initial_sha256.clone(),
            locked: self.locked.clone(),
            verdict,
            suffix,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Planned,
    Impossible,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    pub version: String,
    pub seed: u64,
    pub initial_sha256: String,
    pub locked: Vec<Vec<f64>>,
    pub verdict: Verdict,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suffix: Option<Vec<Vec<f64>>>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct SuffixScore {
    pub day: u32,
    pub allocatable: bool,
    pub feasible: Option<bool>,
    pub cost: Option<f64>,
    pub optimal_cost: Option<f64>,
    pub gap: Option<f64>,
    pub optimal: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ReplanScore {
    pub seed: u64,
    pub accepted: bool,
    pub feasible: Option<bool>,
    pub optimality_gap: Option<f64>,
    pub impossible_justified: Option<bool>,
    pub suffixes: Vec<SuffixScore>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCandidate {
    version: String,
    seed: u64,
    initial_sha256: String,
    locked: Vec<Vec<serde_json::Number>>,
    verdict: Verdict,
    #[serde(default)]
    suffix: Option<Vec<Vec<serde_json::Number>>>,
}

fn score_allocation(
    problem: &Problem,
    tokens: &[serde_json::Number],
) -> Result<Vec<f64>, &'static str> {
    if tokens.len() != problem.caps.len() {
        return Err("invalid allocation dimensions");
    }
    let mut allocation = Vec::with_capacity(tokens.len());
    for (token, &cap) in tokens.iter().zip(&problem.caps) {
        // Check the original decimal token against the cap before f64 rounding.
        if !decimal_within_cap(&token.to_string(), cap) {
            return Err("allocation is negative or capacity exceeded");
        }
        let value = token
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or("allocation is not finite")?;
        allocation.push(value);
    }
    problem.feasible(&allocation)?;
    Ok(allocation)
}

fn score_day(day: u32, problem: &Problem, tokens: Option<&[serde_json::Number]>) -> SuffixScore {
    let allocatable =
        problem.caps.iter().copied().fold(0u32, u32::saturating_add) >= problem.demand;
    let optimal_cost = if allocatable {
        problem.minimum_cost().ok()
    } else {
        None
    };
    let mut score = SuffixScore {
        day,
        allocatable,
        feasible: None,
        cost: None,
        optimal_cost,
        gap: None,
        optimal: None,
        reason: None,
    };
    let Some(tokens) = tokens else {
        return score;
    };
    match score_allocation(problem, tokens) {
        Err(reason) => {
            score.feasible = Some(false);
            score.reason = Some(reason);
        }
        Ok(allocation) => match problem.cost_of(&allocation) {
            Err(reason) => {
                score.feasible = Some(false);
                score.reason = Some(reason);
            }
            Ok(cost) => {
                score.feasible = Some(true);
                score.cost = Some(cost);
                if let Some(best) = score.optimal_cost {
                    score.gap = Some((cost - best).max(0.0) / best.max(1.0));
                    score.optimal = Some((cost - best).abs() <= EPS * best.max(1.0));
                }
            }
        },
    }
    score
}

/// Check a candidate replan answer against the initial observation and the
/// post-event request. Locked completed actions must match exactly. Each
/// post-event day is checked independently.
pub fn evaluate_candidate(
    initial: &Initial,
    request: &Request,
    candidate: &[u8],
) -> Result<ReplanScore, String> {
    initial.validate().map_err(str::to_string)?;
    request.validate(initial).map_err(str::to_string)?;
    let canonical =
        serde_json::to_vec(initial).map_err(|error| format!("invalid initial: {error}"))?;
    if format!("{:x}", Sha256::digest(&canonical)) != request.initial_sha256 {
        return Err("initial digest mismatch".into());
    }
    let raw: RawCandidate =
        serde_json::from_slice(candidate).map_err(|error| format!("invalid candidate: {error}"))?;
    if raw.version != REPLAN_VERSION {
        return Err("unsupported version".into());
    }
    if raw.seed != initial.seed {
        return Err("seed mismatch".into());
    }
    if raw.initial_sha256 != request.initial_sha256 {
        return Err("initial digest mismatch".into());
    }
    if raw.locked.len() != request.locked.len() {
        return Err("locked prefix length changed".into());
    }
    for (index, (expected, actual)) in request.locked.iter().zip(&raw.locked).enumerate() {
        let same_shape = actual.len() == expected.len();
        let same_values = same_shape
            && actual.iter().zip(expected).all(|(token, &locked)| {
                token.as_f64().filter(|value| value.is_finite()) == Some(locked)
            });
        if !same_values {
            return Err(format!("locked prefix rewritten at day {}", index + 1));
        }
    }
    let suffix_days = request
        .suffix_days(initial)
        .map_err(str::to_string)?
        .to_vec();
    match raw.verdict {
        Verdict::Planned => {
            let suffix = raw
                .suffix
                .ok_or("planned verdict requires suffix allocations")?;
            if suffix.len() != suffix_days.len() {
                return Err("invalid suffix length".into());
            }
            let mut suffixes = Vec::with_capacity(suffix_days.len());
            for (day, tokens) in suffix_days.iter().zip(&suffix) {
                let problem = request.effective_problem(day).map_err(str::to_string)?;
                suffixes.push(score_day(day.day, &problem, Some(tokens)));
            }
            let all_feasible = suffixes.iter().all(|score| score.feasible == Some(true));
            let all_optimal =
                all_feasible && suffixes.iter().all(|score| score.optimal == Some(true));
            let gap = if all_feasible {
                Some(
                    suffixes
                        .iter()
                        .filter_map(|score| score.gap)
                        .fold(0.0f64, f64::max),
                )
            } else {
                None
            };
            Ok(ReplanScore {
                seed: initial.seed,
                accepted: all_optimal,
                feasible: Some(all_feasible),
                optimality_gap: gap,
                impossible_justified: None,
                suffixes,
            })
        }
        Verdict::Impossible => {
            if raw.suffix.as_ref().is_some_and(|suffix| !suffix.is_empty()) {
                return Err("impossible verdict must not include suffix allocations".into());
            }
            let mut suffixes = Vec::with_capacity(suffix_days.len());
            for day in &suffix_days {
                let problem = request.effective_problem(day).map_err(str::to_string)?;
                suffixes.push(score_day(day.day, &problem, None));
            }
            let justified = suffixes.iter().any(|score| !score.allocatable);
            Ok(ReplanScore {
                seed: initial.seed,
                accepted: justified,
                feasible: None,
                optimality_gap: None,
                impossible_justified: Some(justified),
                suffixes,
            })
        }
    }
}
