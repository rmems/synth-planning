//! Data model for replanning tasks, replanning inputs, and policy outputs.

/// A public replanning task: an initial observation, a dated capacity loss,
/// a locked prefix of completed allocations, and the remaining suffix problem.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplanTask {
    pub case_id: String,
    pub family_id: String,
    pub family_kind: String,
    pub variant: u32,
    pub horizon: u32,
    pub event_period: u32,
    pub event_resource: usize,
    pub event_loss: u64,
    pub weights: Vec<u64>,
    pub initial_caps: Vec<u64>,
    pub demand: u64,
    pub nominal_plan: Vec<Vec<u64>>,
    pub locked_prefix: Vec<u64>,
    pub remaining_demand: u64,
    pub remaining_caps: Vec<u64>,
}

/// The post-event problem a replanning policy sees. It never contains future
/// events or optimality information.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplanInput {
    pub weights: Vec<u64>,
    pub remaining_caps: Vec<u64>,
    pub remaining_demand: u64,
    pub locked_prefix: Vec<u64>,
    pub planned_suffix: Vec<u64>,
    pub horizon: u32,
    pub event_period: u32,
}

impl ReplanTask {
    /// Resource count derived from the weight vector.
    pub fn n_resources(&self) -> usize {
        self.weights.len()
    }

    /// The pre-event planned suffix for the remaining periods. Derived from the
    /// nominal plan and the event period, so it is part of the public input.
    pub fn planned_suffix(&self) -> Vec<u64> {
        let n = self.n_resources();
        let mut suffix = vec![0u64; n];
        let event_period = self.event_period.min(self.horizon);
        let start = (event_period as usize).saturating_sub(1);
        for row in self.nominal_plan.iter().skip(start) {
            for (i, value) in row.iter().enumerate() {
                if let Some(slot) = suffix.get_mut(i) {
                    *slot = slot.saturating_add(*value);
                }
            }
        }
        suffix
    }

    /// Build the policy input for this task.
    pub fn input(&self) -> ReplanInput {
        ReplanInput {
            weights: self.weights.clone(),
            remaining_caps: self.remaining_caps.clone(),
            remaining_demand: self.remaining_demand,
            locked_prefix: self.locked_prefix.clone(),
            planned_suffix: self.planned_suffix(),
            horizon: self.horizon,
            event_period: self.event_period,
        }
    }

    /// Check structural, capacity, and locked-prefix invariants of the task.
    pub fn check_invariants(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        let n = self.weights.len();
        if n == 0 {
            errors.push("task has no resources".to_string());
        }
        if self.initial_caps.len() != n {
            errors.push(format!(
                "initial_caps length {} does not match weights length {}",
                self.initial_caps.len(),
                n
            ));
        }
        if self.locked_prefix.len() != n {
            errors.push(format!(
                "locked_prefix length {} does not match weights length {}",
                self.locked_prefix.len(),
                n
            ));
        }
        if self.remaining_caps.len() != n {
            errors.push(format!(
                "remaining_caps length {} does not match weights length {}",
                self.remaining_caps.len(),
                n
            ));
        }
        if self.horizon == 0 {
            errors.push("horizon must be positive".to_string());
        }
        if self.event_period == 0 || self.event_period > self.horizon {
            errors.push(format!(
                "event_period {} is outside 1..={}",
                self.event_period, self.horizon
            ));
        }
        if self.event_resource >= n && n > 0 {
            errors.push(format!(
                "event_resource {} is outside 0..{}",
                self.event_resource, n
            ));
        }
        if self.event_loss == 0 {
            errors.push("event_loss must be positive".to_string());
        }
        if self.demand == 0 {
            errors.push("demand must be positive".to_string());
        }
        if self.weights.contains(&0) {
            errors.push("weights must be positive".to_string());
        }
        if self.nominal_plan.len() != self.horizon as usize {
            errors.push(format!(
                "nominal_plan has {} periods but horizon is {}",
                self.nominal_plan.len(),
                self.horizon
            ));
        }

        // Nominal plan dimensions, totals, and per-resource caps. Accumulate in
        // u128 so malformed plans with huge values cannot wrap or panic.
        let mut period_totals = vec![0u128; self.nominal_plan.len()];
        let mut resource_totals = vec![0u128; n];
        let mut prefix_sums = vec![0u128; n];
        for (p, row) in self.nominal_plan.iter().enumerate() {
            if row.len() != n {
                errors.push(format!(
                    "nominal_plan period {} has {} resources, expected {}",
                    p,
                    row.len(),
                    n
                ));
                continue;
            }
            for (i, value) in row.iter().enumerate() {
                period_totals[p] += *value as u128;
                resource_totals[i] += *value as u128;
                if p + 1 < self.event_period as usize {
                    prefix_sums[i] += *value as u128;
                }
            }
        }
        let plan_total: u128 = period_totals.iter().sum();
        if plan_total != self.demand as u128 {
            errors.push(format!(
                "nominal_plan total {} does not match demand {}",
                plan_total, self.demand
            ));
        }
        for (i, total) in resource_totals.iter().enumerate() {
            if let Some(cap) = self.initial_caps.get(i) {
                if *total > *cap as u128 {
                    errors.push(format!(
                        "nominal_plan uses {} units on resource {} but initial capacity is {}",
                        total, i, cap
                    ));
                }
            }
        }
        if n > 0 && self.locked_prefix.len() == n {
            for i in 0..n {
                if self.locked_prefix[i] as u128 != prefix_sums[i] {
                    errors.push(format!(
                        "locked_prefix[{}]={} does not match completed nominal_plan sum {}",
                        i, self.locked_prefix[i], prefix_sums[i]
                    ));
                }
            }
        }
        let locked_total: u128 = self.locked_prefix.iter().map(|v| *v as u128).sum();
        if locked_total > self.demand as u128 {
            errors.push(format!(
                "locked prefix total {} exceeds demand {}",
                locked_total, self.demand
            ));
        } else if self.demand as u128 - locked_total != self.remaining_demand as u128 {
            errors.push(format!(
                "remaining_demand {} does not equal demand {} minus locked {}",
                self.remaining_demand, self.demand, locked_total
            ));
        }

        // Remaining capacities after the event and the locked prefix.
        if n > 0 && self.initial_caps.len() == n && self.locked_prefix.len() == n {
            for i in 0..n {
                let cap_after = if i == self.event_resource {
                    self.initial_caps[i].saturating_sub(self.event_loss)
                } else {
                    self.initial_caps[i]
                };
                let expected = cap_after.saturating_sub(self.locked_prefix[i]);
                if let Some(actual) = self.remaining_caps.get(i) {
                    if *actual != expected {
                        errors.push(format!(
                            "remaining_caps[{}]={} does not equal expected {}",
                            i, actual, expected
                        ));
                    }
                }
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}
