//! Which shop the company is: what it sells and its rules for returns (`BL3_REGISTRATION.md`).

use bizlab_log::Body;
use serde::{Deserialize, Serialize};

use crate::catalog::{Range, catalogue};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Shop {
    #[default]
    Meridian,
    /// Other products at the same positions. With the same seed everything else is as in Meridian.
    Maserlund,
    /// The products of Maserlund with other return rules.
    MaserlundRules,
}

/// One set of return rules. Kinds of product are given by their position in the catalogue, from 1.
struct Rules {
    window_days: i64,
    exempt: &'static [usize],
    approval_over_cents: i64,
}

const MERIDIAN: [Rules; 2] = [
    Rules { window_days: 30, exempt: &[6], approval_over_cents: 15_000 },
    Rules { window_days: 14, exempt: &[6, 7, 13], approval_over_cents: 10_000 },
];
const OTHER: [Rules; 2] = [
    Rules { window_days: 7, exempt: &[2, 9, 18], approval_over_cents: 15_000 },
    Rules { window_days: 60, exempt: &[2, 9, 18], approval_over_cents: 10_000 },
];

impl Shop {
    pub const ALL: [Self; 3] = [Self::Meridian, Self::Maserlund, Self::MaserlundRules];

    pub fn name(self) -> &'static str {
        match self {
            Self::Meridian => "meridian",
            Self::Maserlund => "maserlund",
            Self::MaserlundRules => "maserlund-rules",
        }
    }

    /// Meridian is left out of a stored configuration, so that its logs keep their digests.
    pub(crate) fn is_meridian(&self) -> bool {
        *self == Self::Meridian
    }

    pub(crate) fn range(self) -> Range {
        if self.is_meridian() { Range::Meridian } else { Range::Maserlund }
    }

    /// The rules at the opening, and those that replace them halfway.
    pub fn policies(self) -> [Body; 2] {
        self.policies_of(if self == Self::MaserlundRules { OTHER } else { MERIDIAN })
    }

    /// Meridian's rules, for the products of this shop.
    pub fn policies_as_in_meridian(self) -> [Body; 2] {
        self.policies_of(MERIDIAN)
    }

    fn policies_of(self, rules: [Rules; 2]) -> [Body; 2] {
        let kinds = catalogue(self.range()).kinds;
        let [first, second] = rules;
        [("returns-v1", first), ("returns-v2", second)].map(|(name, r)| Body::PolicySet {
            policy: name.into(),
            window_days: r.window_days,
            exempt_families: r.exempt.iter().map(|p| kinds[p - 1].key.clone()).collect(),
            approval_over_cents: r.approval_over_cents,
        })
    }
}
