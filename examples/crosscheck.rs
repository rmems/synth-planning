use synth_planning::crosscheck::{FrozenFixture, cross_check};

const FIXTURE_JSON: &str = include_str!("../tests/fixtures/cross_check_100.json");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture: FrozenFixture = serde_json::from_str(FIXTURE_JSON)?;
    let report = cross_check(&fixture)?;
    println!("{}", report.summary());
    for rejection in &report.rejections {
        println!(
            "rejected seed {} ({}): {}",
            rejection.seed,
            rejection.category.as_str(),
            rejection.reason
        );
    }
    Ok(())
}
