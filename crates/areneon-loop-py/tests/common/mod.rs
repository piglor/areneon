//! The real engine's inputs for the tests that need it: the format export `make ninjask` wrote, and a pool of packed
//! synthetic teams (`ARENEON_LOOP_TEAMS`, one per line, made by `make native-loop-py-teams` from the committed fixtures, packed by the pinned Showdown).
//! Absent inputs skip the test unless `ARENEON_REQUIRE_NINJASK=1`, which fails it (the `ninjask` CI job sets it).

use std::fs;
use std::path::PathBuf;

/// The active format id, from the one reviewed record (`config/regulation/active.json`), so a regulation switch changes no source file.
fn format() -> String {
    let record: serde_json::Value =
        serde_json::from_str(include_str!("../../../../config/regulation/active.json"))
            .expect("the active regulation record is JSON");
    record["format_id"]
        .as_str()
        .expect("the active regulation record names a format_id")
        .to_owned()
}

pub struct Inputs {
    pub dex_path: String,
    #[allow(dead_code)]
    pub teams: Vec<String>,
    /// The teams of the pool as Showdown set JSON (an array of teams, each an array of sets), the file
    /// `team-sets.json` beside the packed teams (`make native-loop-py-teams` writes both).
    /// Read by the encoder test only; each test crate compiles this module on its own.
    #[allow(dead_code)]
    pub team_sets: String,
}

pub fn inputs() -> Option<Inputs> {
    let required = std::env::var("ARENEON_REQUIRE_NINJASK").is_ok_and(|v| v == "1");
    let found = (|| {
        let data = PathBuf::from(std::env::var("ARENEON_NINJASK_DATA").ok()?);
        let dex = data.join("format").join(format!("{}.json", format()));
        let teams_path = PathBuf::from(std::env::var("ARENEON_LOOP_TEAMS").ok()?);
        let teams = fs::read_to_string(&teams_path).ok()?;
        let team_sets = fs::read_to_string(teams_path.with_file_name("team-sets.json")).ok()?;
        let teams: Vec<String> = teams
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect();
        dex.is_file().then(|| Inputs {
            dex_path: dex.to_string_lossy().into_owned(),
            teams,
            team_sets,
        })
    })();
    assert!(
        found.is_some() || !required,
        "ARENEON_NINJASK_DATA and ARENEON_LOOP_TEAMS are required here"
    );
    if found.is_none() {
        eprintln!(
            "skipped: no engine export or team pool (ARENEON_NINJASK_DATA, ARENEON_LOOP_TEAMS)"
        );
    }
    found
}

#[allow(dead_code)]
pub fn seed(index: u32) -> String {
    format!(
        "sodium,{:032x}",
        u128::from(index) * 0x9E37_79B9_7F4A_7C15 + 1
    )
}
