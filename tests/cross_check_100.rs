use std::collections::BTreeMap;

use synth_planning::Problem;
use synth_planning::crosscheck::{
    Category, FrozenFixture, check_allocation_against_enumeration, cross_check,
    faulty_index_greedy_policy,
};
use synth_planning::enumerator::{Enumeration, enumerate, enumerate_integer};

const FIXTURE_JSON: &str = include_str!("fixtures/cross_check_100.json");

fn load_fixture() -> FrozenFixture {
    serde_json::from_str(FIXTURE_JSON).expect("frozen fixture is valid JSON")
}

fn close(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-9 * left.abs().max(right.abs()).max(1.0)
}

fn exact_cost(problem: &Problem, allocation: &[u32]) -> u128 {
    problem
        .weights
        .iter()
        .zip(allocation)
        .map(|(&weight, &value)| u128::from(weight) * u128::from(value) * u128::from(value))
        .sum()
}

#[test]
fn frozen_fixture_has_100_varied_cases() {
    let fixture = load_fixture();
    assert_eq!(fixture.milestone, "RM-2990");
    assert_eq!(fixture.faulty_policy, "index_order_greedy");
    assert_eq!(fixture.cases.len(), 100);
    let seeds: Vec<u64> = fixture.cases.iter().map(|case| case.seed).collect();
    assert_eq!(seeds, (0..100).collect::<Vec<_>>());
    let mut counts = BTreeMap::new();
    for case in &fixture.cases {
        *counts.entry(case.category).or_insert(0usize) += 1;
        assert!(!case.caps.is_empty(), "seed {}", case.seed);
        assert!(case.caps.len() <= 4, "seed {}", case.seed);
        assert_eq!(case.weights.len(), case.caps.len());
        assert!(case.caps.iter().all(|&cap| cap <= 5));
        assert!(case.weights.iter().all(|&weight| weight <= 5));
        assert!(case.demand <= 12);
        let capacity: u32 = case.caps.iter().sum();
        match case.category {
            Category::ExactCaps => assert_eq!(case.demand, capacity, "seed {}", case.seed),
            Category::Impossible => {
                assert!(case.demand > capacity, "seed {}", case.seed);
            }
            Category::Ties => {
                let has_tie = case
                    .weights
                    .iter()
                    .enumerate()
                    .any(|(index, weight)| case.weights[index + 1..].contains(weight));
                assert!(has_tie, "seed {} is not a tie", case.seed);
                assert!(case.demand <= capacity, "seed {}", case.seed);
            }
            Category::General => assert!(case.demand <= capacity, "seed {}", case.seed),
        }
    }
    assert_eq!(counts.get(&Category::ExactCaps), Some(&20));
    assert_eq!(counts.get(&Category::Ties), Some(&20));
    assert_eq!(counts.get(&Category::Impossible), Some(&20));
    assert_eq!(counts.get(&Category::General), Some(&40));
}

#[test]
fn integer_optima_match_enumeration_and_bound_continuous_optima() {
    let fixture = load_fixture();
    let mut feasible_cases = 0usize;
    let mut integral_continuous_cases = 0usize;
    for case in &fixture.cases {
        let problem = case.problem();
        let enumeration = enumerate_integer(&problem).unwrap();
        match case.category {
            Category::Impossible => {
                assert_eq!(
                    enumeration,
                    Enumeration::PhysicallyInfeasible,
                    "seed {}",
                    case.seed
                );
                assert_eq!(
                    problem.solve(),
                    Err("insufficient capacity"),
                    "seed {}",
                    case.seed
                );
                let zeros = vec![0u32; problem.caps.len()];
                assert!(check_allocation_against_enumeration(&problem, &zeros).is_err());
                continue;
            }
            Category::ExactCaps => {
                let Enumeration::Feasible { cost, allocation } = &enumeration else {
                    panic!("seed {} should be feasible: {enumeration:?}", case.seed);
                };
                assert_eq!(allocation, &problem.caps, "seed {}", case.seed);
                assert_eq!(
                    *cost,
                    exact_cost(&problem, allocation),
                    "seed {}",
                    case.seed
                );
            }
            Category::Ties | Category::General => {
                assert!(
                    matches!(&enumeration, Enumeration::Feasible { .. }),
                    "seed {}: {enumeration:?}",
                    case.seed
                );
            }
        }
        let Enumeration::Feasible { cost, allocation } = enumeration else {
            continue;
        };
        feasible_cases += 1;
        assert_eq!(
            exact_cost(&problem, &allocation),
            cost,
            "seed {}",
            case.seed
        );
        assert!(
            check_allocation_against_enumeration(&problem, &allocation).is_ok(),
            "seed {}",
            case.seed
        );
        let integer_cost = cost as f64;
        let continuous = problem
            .solve()
            .unwrap_or_else(|error| panic!("seed {}: {error}", case.seed));
        assert_eq!(continuous.len(), problem.caps.len());
        problem
            .feasible(&continuous)
            .unwrap_or_else(|error| panic!("seed {}: {error}", case.seed));
        for (index, (&value, &cap)) in continuous.iter().zip(&problem.caps).enumerate() {
            assert!(
                value.is_finite() && value >= 0.0,
                "seed {} index {index}",
                case.seed
            );
            assert!(
                value <= f64::from(cap),
                "seed {} index {index}: {value} > {cap}",
                case.seed
            );
        }
        let continuous_score = problem.evaluate(&continuous).unwrap();
        assert!(continuous_score.optimal, "seed {}", case.seed);
        assert!(
            continuous_score.cost <= integer_cost + 1e-9 * integer_cost.max(1.0),
            "seed {}: continuous {} exceeds integer {}",
            case.seed,
            continuous_score.cost,
            integer_cost
        );
        let allocation_f64: Vec<f64> = allocation.iter().map(|&value| f64::from(value)).collect();
        let integer_score = problem.evaluate(&allocation_f64).unwrap();
        assert!(
            close(integer_score.cost, integer_cost),
            "seed {}",
            case.seed
        );
        let integer_is_optimal = close(continuous_score.cost, integer_cost);
        assert_eq!(
            integer_score.optimal, integer_is_optimal,
            "seed {}",
            case.seed
        );
        if integer_is_optimal {
            integral_continuous_cases += 1;
        }
    }
    assert_eq!(feasible_cases, 80);
    assert!(integral_continuous_cases > 0);
    assert!(integral_continuous_cases < feasible_cases);
}

#[test]
fn coarse_grid_optima_compare_to_enumeration_and_empty_grids_are_not_infeasible() {
    let fixture = load_fixture();
    for case in &fixture.cases {
        let problem = case.problem();
        let enumeration = enumerate_integer(&problem).unwrap();
        if let Enumeration::Feasible {
            cost: integer_cost, ..
        } = &enumeration
        {
            let continuous = problem.solve().unwrap();
            let continuous_cost = problem.evaluate(&continuous).unwrap().cost;
            for step in [2u32, 3, 4] {
                let grid_capacity: u64 = problem
                    .caps
                    .iter()
                    .map(|&cap| u64::from(cap / step) * u64::from(step))
                    .sum();
                let expected_feasible =
                    problem.demand % step == 0 && grid_capacity >= u64::from(problem.demand);
                let coarse = enumerate(&problem, step).unwrap();
                if expected_feasible {
                    let Enumeration::Feasible {
                        cost: coarse_cost,
                        allocation,
                    } = &coarse
                    else {
                        panic!(
                            "seed {} step {step} expected feasible, got {coarse:?}",
                            case.seed
                        );
                    };
                    assert!(
                        coarse_cost >= integer_cost,
                        "seed {} step {step}",
                        case.seed
                    );
                    assert_eq!(exact_cost(&problem, allocation), *coarse_cost);
                    for (&value, &cap) in allocation.iter().zip(&problem.caps) {
                        assert_eq!(value % step, 0, "seed {} step {step}", case.seed);
                        assert!(value <= cap, "seed {} step {step}", case.seed);
                    }
                    assert!(
                        continuous_cost
                            <= *coarse_cost as f64 + 1e-9 * (*coarse_cost as f64).max(1.0),
                        "seed {} step {step}",
                        case.seed
                    );
                    let allocation_f64: Vec<f64> =
                        allocation.iter().map(|&value| f64::from(value)).collect();
                    assert!(problem.feasible(&allocation_f64).is_ok());
                } else {
                    assert_eq!(
                        coarse,
                        Enumeration::EmptyGrid,
                        "seed {} step {step}",
                        case.seed
                    );
                }
            }
        } else {
            assert_eq!(enumeration, Enumeration::PhysicallyInfeasible);
            for step in [2u32, 3, 4] {
                assert_eq!(
                    enumerate(&problem, step).unwrap(),
                    Enumeration::PhysicallyInfeasible,
                    "seed {} step {step}",
                    case.seed
                );
            }
        }
    }

    // An empty coarse grid is not physical infeasibility: total capacity still
    // covers demand and the continuous solver succeeds.
    let odd_demand = Problem {
        demand: 3,
        weights: vec![1, 1],
        caps: vec![2, 2],
    };
    assert_eq!(enumerate(&odd_demand, 2).unwrap(), Enumeration::EmptyGrid);
    assert!(odd_demand.solve().is_ok());

    let capped_coarse = Problem {
        demand: 4,
        weights: vec![1, 1, 1],
        caps: vec![1, 1, 2],
    };
    assert_eq!(
        enumerate(&capped_coarse, 2).unwrap(),
        Enumeration::EmptyGrid
    );
    assert!(capped_coarse.solve().is_ok());

    let impossible = Problem {
        demand: 5,
        weights: vec![1, 1],
        caps: vec![2, 2],
    };
    assert_eq!(
        enumerate_integer(&impossible).unwrap(),
        Enumeration::PhysicallyInfeasible
    );
    assert_eq!(
        enumerate(&impossible, 2).unwrap(),
        Enumeration::PhysicallyInfeasible
    );
    assert_eq!(impossible.solve(), Err("insufficient capacity"));
}

#[test]
fn enumerator_matches_hand_checked_ties_and_limits() {
    let reference = Problem {
        demand: 10,
        weights: vec![1, 4],
        caps: vec![6, 10],
    };
    assert_eq!(
        enumerate_integer(&reference).unwrap(),
        Enumeration::Feasible {
            cost: 100,
            allocation: vec![6, 4],
        }
    );

    let tie_choice = Problem {
        demand: 2,
        weights: vec![1, 1, 1],
        caps: vec![2, 2, 2],
    };
    assert_eq!(
        enumerate_integer(&tie_choice).unwrap(),
        Enumeration::Feasible {
            cost: 2,
            allocation: vec![0, 1, 1],
        }
    );

    let zero_weight = Problem {
        demand: 3,
        weights: vec![0, 2, 1],
        caps: vec![1, 2, 2],
    };
    assert_eq!(
        enumerate_integer(&zero_weight).unwrap(),
        Enumeration::Feasible {
            cost: 3,
            allocation: vec![1, 1, 1],
        }
    );

    assert_eq!(enumerate(&reference, 0), Err("grid step must be positive"));
    assert_eq!(
        enumerate_integer(&Problem {
            demand: 1,
            weights: vec![],
            caps: vec![],
        }),
        Err("invalid problem dimensions")
    );
    assert_eq!(
        enumerate_integer(&Problem {
            demand: 1,
            weights: vec![1],
            caps: vec![1, 1],
        }),
        Err("invalid problem dimensions")
    );
}

#[test]
fn faulty_policy_rejections_are_reported() {
    let fixture = load_fixture();
    let report = cross_check(&fixture).unwrap();
    assert_eq!(report.total_cases, 100);
    assert_eq!(report.feasible_cases, 80);
    assert_eq!(report.physically_infeasible_cases, 20);
    assert_eq!(report.empty_grid_cases, 0);
    assert_eq!(report.rejection_count, fixture.rejection_count);
    assert_eq!(report.rejection_count, 45);
    assert_eq!(report.rejections.len(), 45);
    assert_eq!(
        report.smallest_failing_seed,
        Some(fixture.smallest_failing_seed)
    );
    assert_eq!(report.smallest_failing_seed, Some(1));
    let by_category = |category| {
        report
            .rejections
            .iter()
            .filter(|rejection| rejection.category == category)
            .count()
    };
    assert_eq!(by_category(Category::Impossible), 20);
    assert_eq!(by_category(Category::ExactCaps), 0);
    assert_eq!(by_category(Category::Ties), 5);
    assert_eq!(by_category(Category::General), 20);
    assert!(
        report
            .summary()
            .contains("faulty policy rejections: 45 (smallest failing seed: 1)")
    );
    println!("{}", report.summary());
}

#[test]
fn smallest_failing_seed_is_retained_as_regression() {
    let fixture = load_fixture();
    let case = fixture
        .cases
        .iter()
        .find(|case| case.seed == 1)
        .expect("regression seed is frozen");
    assert_eq!(case.category, Category::Ties);
    let problem = case.problem();
    assert_eq!(problem.demand, 6);
    assert_eq!(problem.weights, vec![3, 3, 3, 3]);
    assert_eq!(problem.caps, vec![2, 2, 3, 4]);
    let faulty = faulty_index_greedy_policy(&problem);
    assert_eq!(faulty, vec![2, 2, 2, 0]);
    let reason = check_allocation_against_enumeration(&problem, &faulty).unwrap_err();
    assert!(reason.contains("suboptimal"), "{reason}");
    assert_eq!(
        enumerate_integer(&problem).unwrap(),
        Enumeration::Feasible {
            cost: 30,
            allocation: vec![1, 1, 2, 2],
        }
    );
    let report = cross_check(&fixture).unwrap();
    assert_eq!(report.smallest_failing_seed, Some(case.seed));
}
