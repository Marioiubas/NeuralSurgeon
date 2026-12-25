//! Deliberate defects (`BL0_REGISTRATION.md`, `B4B_REGISTRATION.md`; B26 is control K2 of `B6_REGISTRATION.md`). Without the feature, [`Bugs::has`] is a constant
//! `false` and a defect cannot be switched on.

macro_rules! bugs {
    ($($id:ident),+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Bug { $($id),+ }
        impl Bug { pub const ALL: &'static [Bug] = &[$(Bug::$id),+]; }
    };
}
bugs!(
    B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B13, B14, B15, B16, B17, B18, B19, B20, B21, B22, B23,
    B24, B25, B26
);

#[derive(Debug, Clone, Copy, Default)]
pub struct Bugs {
    #[cfg(feature = "planted-bugs")]
    active: Option<Bug>,
}

impl Bugs {
    #[cfg(feature = "planted-bugs")]
    pub fn planted(bug: Bug) -> Self {
        Self { active: Some(bug) }
    }

    #[cfg(feature = "planted-bugs")]
    pub(crate) fn has(self, bug: Bug) -> bool {
        self.active == Some(bug)
    }

    #[cfg(not(feature = "planted-bugs"))]
    pub(crate) fn has(self, _: Bug) -> bool {
        false
    }
}
