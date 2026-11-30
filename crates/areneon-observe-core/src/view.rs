//! The views the bit-equality harness compares (ADR-033 sections 3, 4, 5, 6 and 8).

/// One comparison of the harness: a reader view, the encoder, the assumed sets or the feature rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum View {
    /// Python `ChannelReducer`, `state.to_dict()`.
    Reducer,
    /// `interpretChannel` frames with their flags.
    Public,
    /// `worldFactsAtRequests`.
    WorldFacts,
    /// `historyFactsAtRequests`.
    HistoryFacts,
    /// `Encoder.encode` and `encoder_version`.
    Encoder,
    /// `buildAssumedSet` outcomes.
    AssumedSets,
    /// The TS feature builders' rows.
    Rows,
}

impl View {
    /// Every view, in the order of the harness report.
    pub const ALL: [View; 7] = [
        View::Reducer,
        View::Public,
        View::WorldFacts,
        View::HistoryFacts,
        View::Encoder,
        View::AssumedSets,
        View::Rows,
    ];

    /// The name the drivers and `bit-equality.json` use.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            View::Reducer => "reducer",
            View::Public => "public",
            View::WorldFacts => "world-facts",
            View::HistoryFacts => "history-facts",
            View::Encoder => "encoder",
            View::AssumedSets => "assumed-sets",
            View::Rows => "rows",
        }
    }

    /// The view called `name`, if any.
    #[must_use]
    pub fn parse(name: &str) -> Option<View> {
        View::ALL.into_iter().find(|v| v.name() == name)
    }
}
