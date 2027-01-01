//! Independent oracle for suffix optimal cost, separate from the marginal-cost policy.

/// Upper bound on remaining demand handled by the dynamic-programming oracle.
pub const ORACLE_MAX_DEMAND: u64 = 100_000;

/// Exact minimum suffix cost computed by dynamic programming over resources and
/// integer demand: `dp[i][d]` is the cheapest cost of allocating exactly `d`
/// units among the first `i` resources within their capacities.
/// Returns `None` when the instance is infeasible or demand exceeds the DP limit.
pub fn min_cost_oracle(weights: &[u64], caps: &[u64], demand: u64) -> Option<u64> {
    let n = weights.len();
    if caps.len() != n {
        return None;
    }
    let total_cap: u64 = caps.iter().fold(0u64, |acc, cap| acc.saturating_add(*cap));
    if total_cap < demand || demand > ORACLE_MAX_DEMAND {
        return None;
    }
    let demand_usize = demand as usize;
    let inf = u64::MAX;
    let mut dp = vec![inf; demand_usize + 1];
    dp[0] = 0;

    for i in 0..n {
        let mut next = vec![inf; demand_usize + 1];
        for (used, &base) in dp.iter().enumerate() {
            if base == inf {
                continue;
            }
            let max_take = caps[i].min((demand_usize - used) as u64);
            for take in 0..=max_take {
                let square = take.checked_mul(take)?;
                let term = weights[i].checked_mul(square)?;
                let cost = base.checked_add(term)?;
                let index = used + take as usize;
                if cost < next[index] {
                    next[index] = cost;
                }
            }
        }
        dp = next;
    }

    let best = dp[demand_usize];
    if best == inf {
        None
    } else {
        Some(best)
    }
}
