//! Process-wide diarization state: holds the speaker embedder, an online
//! registry for live provisional labels, and a stash of (sequence_id,
//! embedding, duration) for offline re-clustering at stop.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{anyhow, Result};
use log::{info, warn};
use tauri::{AppHandle, Manager, Runtime};

use super::embedder::SpeakerEmbedder;
use super::registry::{cluster, SpeakerRegistry};
use super::{DEFAULT_MIN_DUR_S, DEFAULT_MIN_SHARE, DEFAULT_STOP_SIM};

const MODEL_FILENAME: &str = "nemo_en_titanet_large.onnx";
const MODEL_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_large.onnx";

pub struct DiarizationState {
    embedder: SpeakerEmbedder,
    registry: SpeakerRegistry,
    /// (sequence_id, embedding, duration_s) for every System segment seen this
    /// recording, used for offline re-clustering on stop.
    stash: Vec<(u64, Vec<f32>, f32)>,
    /// User-assigned display names: canonical id ("Speaker 1") -> name.
    names: HashMap<String, String>,
}

static DIARIZATION: Mutex<Option<DiarizationState>> = Mutex::new(None);

/// Locate (or download) the speaker-embedding model and load the embedder.
/// Safe to call multiple times; no-ops if already initialized.
pub fn init<R: Runtime>(app: &AppHandle<R>) -> Result<()> {
    let mut guard = DIARIZATION.lock().unwrap();
    if guard.is_some() {
        return Ok(());
    }
    let model_path = ensure_model(app)?;
    info!("🗣️ Loading speaker embedder from {}", model_path.display());
    let embedder = SpeakerEmbedder::new(&model_path)?;
    *guard = Some(DiarizationState {
        embedder,
        registry: SpeakerRegistry::new(0.65),
        stash: Vec::new(),
        names: HashMap::new(),
    });
    info!("🗣️ Diarization ready ({}-dim embeddings)", guard.as_ref().unwrap().embedder.dim());
    Ok(())
}

pub fn is_ready() -> bool {
    DIARIZATION.lock().unwrap().is_some()
}

/// Clear per-recording state (registry + stash). Names are kept so renames
/// survive across recordings in a session; callers can pass `clear_names=true`
/// when starting a fresh meeting.
pub fn reset(clear_names: bool) {
    if let Some(state) = DIARIZATION.lock().unwrap().as_mut() {
        state.registry = SpeakerRegistry::new(0.65);
        state.stash.clear();
        if clear_names {
            state.names.clear();
        }
    }
}

/// Embed a 16 kHz mono System-audio segment, stash it for finalize, and return
/// a live provisional speaker label (display name if the user has set one).
/// Returns `None` if diarization isn't initialized or embedding fails.
pub fn process_segment(samples_16k: &[f32], duration_s: f32, sequence_id: u64) -> Option<String> {
    let mut guard = DIARIZATION.lock().unwrap();
    let state = guard.as_mut()?;
    let emb = match state.embedder.embed(samples_16k) {
        Ok(e) => e,
        Err(e) => {
            warn!("speaker embed failed for seq {}: {}", sequence_id, e);
            return None;
        }
    };
    let (id, _sim) = state.registry.assign(&emb, duration_s);
    state.stash.push((sequence_id, emb, duration_s));
    Some(state.names.get(&id).cloned().unwrap_or(id))
}

/// Run offline clustering over everything stashed this recording. Returns a
/// `sequence_id -> display_label` map. Does NOT clear the stash (so a second
/// finalize after a rename can re-emit); call `reset()` when the recording is
/// fully closed.
pub fn finalize() -> HashMap<u64, String> {
    let mut out = HashMap::new();
    let mut guard = DIARIZATION.lock().unwrap();
    let Some(state) = guard.as_mut() else { return out; };
    if state.stash.is_empty() {
        return out;
    }

    // Cluster only segments >= MIN_DUR; backfill short ones to nearest centroid.
    let mut long_embs: Vec<Vec<f32>> = Vec::new();
    let mut long_ids: Vec<u64> = Vec::new();
    let mut short: Vec<(u64, Vec<f32>)> = Vec::new();
    for (sid, emb, dur) in &state.stash {
        if (*dur as f64) >= DEFAULT_MIN_DUR_S {
            long_embs.push(emb.clone());
            long_ids.push(*sid);
        } else {
            short.push((*sid, emb.clone()));
        }
    }
    if long_embs.is_empty() {
        return out;
    }

    let labels = cluster(&long_embs, DEFAULT_STOP_SIM, DEFAULT_MIN_SHARE);
    let n_clusters = labels.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    let dim = long_embs[0].len();

    // Build centroids for backfill.
    let mut cents = vec![vec![0.0f32; dim]; n_clusters];
    for (e, &l) in long_embs.iter().zip(&labels) {
        for d in 0..dim {
            cents[l][d] += e[d];
        }
    }
    for c in cents.iter_mut() {
        let norm = c.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        c.iter_mut().for_each(|x| *x /= norm);
    }

    let label_name = |l: usize| -> String {
        let id = format!("Speaker {}", l + 1);
        state.names.get(&id).cloned().unwrap_or(id)
    };

    for (sid, l) in long_ids.into_iter().zip(labels.into_iter()) {
        out.insert(sid, label_name(l));
    }
    for (sid, emb) in short {
        let mut best = (0usize, -1.0f32);
        for (l, c) in cents.iter().enumerate() {
            let s: f32 = emb.iter().zip(c).map(|(a, b)| a * b).sum();
            if s > best.1 {
                best = (l, s);
            }
        }
        out.insert(sid, label_name(best.0));
    }

    info!("🗣️ Diarization finalize: {} segments → {} speakers", out.len(), n_clusters);
    out
}

/// Record a user-chosen display name for a canonical speaker id.
pub fn rename(speaker_id: &str, display_name: &str) {
    if let Some(state) = DIARIZATION.lock().unwrap().as_mut() {
        state
            .names
            .insert(speaker_id.to_string(), display_name.to_string());
    }
}

pub fn names() -> HashMap<String, String> {
    DIARIZATION
        .lock()
        .unwrap()
        .as_ref()
        .map(|s| s.names.clone())
        .unwrap_or_default()
}

fn ensure_model<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| anyhow!("app_data_dir: {e}"))?
        .join("models")
        .join("diarization");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(MODEL_FILENAME);
    if path.exists() && std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) > 1_000_000 {
        return Ok(path);
    }
    info!("🗣️ Downloading speaker model (~23 MB) to {}", path.display());
    let bytes = reqwest::blocking::get(MODEL_URL)?
        .error_for_status()?
        .bytes()?;
    std::fs::write(&path, &bytes)?;
    Ok(path)
}
