//! Immutable Qwen4 text source pairs. Resolve names only at selection; the
//! model authenticates both manifests and binds the actual roles and tensors.

pub const TARGET: &str = "qwen4-35b-a3b";
pub const TEXT: &str = "56e00ea50c18cb0bc3040d9d097bb0813b8a569aadfd22e96480127f91350f69";

const WEIGHTS: &[(&str, &str)] = &[
    (
        TARGET,
        "43a39ce4be7d17432dbce8fe8a0b7e6b8bb749e838b549b7d7fdee19743311f5",
    ),
    (
        "qwen4-35b-a3b-q8",
        "d7b2af17fffc6b2a2052118d33fcea7fcdb088bd0db72acc992c9dfefc8ba604",
    ),
    (
        "qwen4-35b-a3b-q4",
        "2d74ff0e4c5eb76e6f93d5b239129abc0db17bc0b52cacaf734d4bfbfcc39d44",
    ),
    (
        "qwen4-35b-a3b-iq1",
        "6c11506cbc70b3dc36f72f515feca0aa3b9c80b88d14bd30fe667f563465af0f",
    ),
    (
        "qwen4-35b-a3b-iq2",
        "77d4308632364d9bd5e3bd696de1dbccf2a2f072ae5229d35399717ef8fbe5e6",
    ),
];

pub fn for_snapshot(snapshot: &str) -> Option<&'static str> {
    WEIGHTS
        .iter()
        .find(|(_, digest)| *digest == snapshot)
        .map(|(name, _)| *name)
}

pub fn snapshot_for_name(name: &str) -> Option<&'static str> {
    WEIGHTS
        .iter()
        .find(|(alias, _)| *alias == name)
        .map(|(_, digest)| *digest)
}
