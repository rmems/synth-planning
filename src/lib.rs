use serde::{Deserialize, Serialize};

pub mod replan;

pub const VERSION: &str = "allocation-v1";
pub(crate) const EPS: f64 = 1e-9;

fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut correction = 0.0;
    for value in values {
        let adjusted = value - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    sum
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Problem {
    pub demand: u32,
    pub weights: Vec<u32>,
    pub caps: Vec<u32>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct Score {
    pub cost: f64,
    pub optimal: bool,
}

impl Problem {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if self.weights.is_empty() || self.weights.len() != self.caps.len() {
            return Err("invalid problem dimensions");
        }
        if self.caps.iter().copied().fold(0u32, u32::saturating_add) < self.demand {
            return Err("insufficient capacity");
        }
        Ok(())
    }

    pub fn feasible(&self, x: &[f64]) -> Result<(), &'static str> {
        self.validate()?;
        if x.len() != self.caps.len() {
            return Err("invalid allocation dimensions");
        }
        if x.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("expected finite nonnegative allocation");
        }
        if x.iter()
            .zip(&self.caps)
            .any(|(&v, &cap)| v > f64::from(cap))
        {
            return Err("capacity exceeded");
        }
        if (compensated_sum(x.iter().copied()) - f64::from(self.demand)).abs()
            > EPS.max(f64::from(self.demand) * 1e-14)
        {
            return Err("demand mismatch");
        }
        Ok(())
    }

    /// Fill free resources first. Pin saturated shares and redistribute the rest.
    pub fn solve(&self) -> Result<Vec<f64>, &'static str> {
        self.validate()?;
        let mut x = vec![0.0; self.weights.len()];
        let mut remaining = f64::from(self.demand);
        let mut free = Vec::new();
        for (i, &w) in self.weights.iter().enumerate() {
            if w == 0 {
                x[i] = remaining.min(f64::from(self.caps[i]));
                remaining -= x[i];
            } else {
                free.push(i);
            }
        }
        while remaining > 0.0 && !free.is_empty() {
            let inverse_sum =
                compensated_sum(free.iter().map(|&i| 1.0 / f64::from(self.weights[i])));
            let level = remaining / inverse_sum;
            let before = free.len();
            // Equal weights have an exact symmetric share without reciprocal rounding.
            let equal_share = free
                .iter()
                .all(|&i| self.weights[i] == self.weights[free[0]])
                .then_some(remaining / before as f64);
            free.retain(|&i| {
                let share = equal_share.unwrap_or_else(|| level / f64::from(self.weights[i]));
                let cap = f64::from(self.caps[i]);
                x[i] = share.min(cap);
                if share >= cap {
                    remaining -= cap;
                    false
                } else {
                    true
                }
            });
            if free.len() == before {
                break;
            }
        }
        self.feasible(&x)?;
        Ok(x)
    }

    fn cost(&self, x: &[f64]) -> f64 {
        compensated_sum(
            self.weights
                .iter()
                .zip(x)
                .map(|(&w, &v)| f64::from(w) * v * v),
        )
    }

    pub fn minimum_cost(&self) -> Result<f64, &'static str> {
        let allocation = self.solve()?;
        Ok(self.cost(&allocation))
    }

    pub fn cost_of(&self, x: &[f64]) -> Result<f64, &'static str> {
        self.feasible(x)?;
        Ok(self.cost(x))
    }

    pub fn evaluate(&self, x: &[f64]) -> Result<Score, &'static str> {
        self.feasible(x)?;
        let cost = self.cost(x);
        let best = self.cost(&self.solve()?);
        Ok(Score {
            cost,
            optimal: (cost - best).abs() <= EPS * best.max(1.0),
        })
    }
}

// Compare an original JSON decimal token to an integer cap before f64 rounding.
pub fn decimal_within_cap(token: &str, cap: u32) -> bool {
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
