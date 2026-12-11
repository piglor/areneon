//! What a move's request target type hits among the foes, as `foesHit` and `foeTargetKind` of `damage-aware-view.ts` read it
//! (the engine's `MoveTarget` names; any other name fails closed).

/// The target types that name one foe by location.
const SINGLE: [&str; 3] = ["normal", "any", "adjacentFoe"];
/// The target type whose foe the engine draws.
const RANDOM_FOE: [&str; 1] = ["randomNormal"];
/// The target types that hit every foe.
const EVERY_FOE: [&str; 2] = ["allAdjacentFoes", "allAdjacent"];
/// The target types that hit no foe.
const NO_FOE: [&str; 9] = [
    "self",
    "adjacentAlly",
    "adjacentAllyOrSelf",
    "allySide",
    "allyTeam",
    "allies",
    "foeSide",
    "all",
    "scripted",
];

/// What a target type hits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Single,
    Random,
    Every,
    None,
}

/// The reference's `DamageAwareError` words for a target type outside the sets.
pub const UNKNOWN: &str = "a move target type the baseline does not know";

/// The kind of `name` (`None` for a move with no target type, a locked move), or the unknown-type refusal.
///
/// # Errors
/// [`UNKNOWN`] for a name in none of the sets.
pub fn kind_of(name: Option<&str>) -> Result<Kind, &'static str> {
    let Some(name) = name else {
        return Ok(Kind::None);
    };
    if SINGLE.contains(&name) {
        Ok(Kind::Single)
    } else if RANDOM_FOE.contains(&name) {
        Ok(Kind::Random)
    } else if EVERY_FOE.contains(&name) {
        Ok(Kind::Every)
    } else if NO_FOE.contains(&name) {
        Ok(Kind::None)
    } else {
        Err(UNKNOWN)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_set_has_its_kind() {
        assert_eq!(kind_of(None), Ok(Kind::None));
        for name in SINGLE {
            assert_eq!(kind_of(Some(name)), Ok(Kind::Single));
        }
        assert_eq!(kind_of(Some("randomNormal")), Ok(Kind::Random));
        for name in EVERY_FOE {
            assert_eq!(kind_of(Some(name)), Ok(Kind::Every));
        }
        for name in NO_FOE {
            assert_eq!(kind_of(Some(name)), Ok(Kind::None));
        }
        assert_eq!(kind_of(Some("invented")), Err(UNKNOWN));
    }
}
