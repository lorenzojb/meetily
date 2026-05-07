pub mod commands;
pub mod embedder;
pub mod fbank;
pub mod registry;
pub mod state;

pub use embedder::SpeakerEmbedder;
pub use registry::{cluster, SpeakerRegistry};

/// Tuned on three real Meetily recordings (1-, 2- and 3-remote-speaker cases).
/// Same-person sub-clusters land at centroid cosine ~0.84-0.96; different
/// people at ~0.62-0.77. 0.80 separates them with margin on this hardware.
pub const DEFAULT_STOP_SIM: f32 = 0.80;
/// Clusters smaller than this share of total segments are absorbed into the
/// nearest neighbour (handles short/noisy outlier segments).
pub const DEFAULT_MIN_SHARE: f32 = 0.08;
/// Segments shorter than this are embedded but excluded from clustering and
/// back-filled to the nearest centroid afterwards.
pub const DEFAULT_MIN_DUR_S: f64 = 1.5;
