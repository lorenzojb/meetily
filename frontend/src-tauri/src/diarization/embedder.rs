//! Speaker embedding extractor backed by an ONNX model (NeMo SpeakerNet via
//! sherpa-onnx export). Input: 16 kHz mono f32 waveform. Output: L2-normalized
//! embedding vector.

use anyhow::{anyhow, Result};
use ndarray::{Array1, Array3};
use ort::execution_providers::CPUExecutionProvider;
use ort::inputs;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;

use super::fbank::{Fbank, FbankOpts};

#[allow(unused_imports)]
use super::registry::cluster; // re-exported via mod.rs

pub struct SpeakerEmbedder {
    session: Session,
    fbank: Fbank,
    emb_dim: usize,
}

impl SpeakerEmbedder {
    pub fn new<P: AsRef<Path>>(model_path: P) -> Result<Self> {
        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_execution_providers([CPUExecutionProvider::default().build()])?
            .commit_from_file(model_path.as_ref())?;

        // Auto-detect mel count from input shape [B, n_mels, T] and embedding
        // dim from output shape [B, emb_dim]. Works for SpeakerNet (64/256)
        // and TitaNet (80/192).
        let n_mels = session
            .inputs
            .iter()
            .find(|i| i.name == "audio_signal")
            .and_then(|i| i.input_type.tensor_shape())
            .and_then(|s| s.get(1).copied())
            .filter(|&d| d > 0)
            .map(|d| d as usize)
            .unwrap_or(64);
        let emb_dim = session
            .outputs
            .iter()
            .find(|o| o.name == "embs")
            .and_then(|o| o.output_type.tensor_shape())
            .and_then(|s| s.last().copied())
            .filter(|&d| d > 0)
            .map(|d| d as usize)
            .unwrap_or(256);

        // Match preprocessing to what the checkpoint was trained on:
        // 80-mel models (TitaNet) use NeMo's AudioToMelSpectrogramPreprocessor
        // (Hann, power, per-feature CMVN); 64-mel (SpeakerNet) uses
        // kaldi-style fbank (povey, magnitude, CMN only).
        let opts = if n_mels == 80 {
            FbankOpts::nemo(n_mels)
        } else {
            FbankOpts { n_mels, ..Default::default() }
        };
        log::info!(
            "speaker embedder: {} mel bins ({}), {}-dim embeddings",
            n_mels,
            if n_mels == 80 { "nemo preset" } else { "kaldi preset" },
            emb_dim,
        );

        Ok(Self {
            session,
            fbank: Fbank::with_opts(opts),
            emb_dim,
        })
    }

    pub fn dim(&self) -> usize {
        self.emb_dim
    }

    /// Compute an L2-normalized speaker embedding from a 16 kHz mono waveform.
    pub fn embed(&mut self, wav_16k: &[f32]) -> Result<Vec<f32>> {
        let (feats, n_frames) = self.fbank.compute(wav_16k);
        if n_frames == 0 {
            return Err(anyhow!("waveform too short for fbank"));
        }
        // Shape [1, 64, T]
        let n_mels = feats.len() / n_frames;
        let audio_signal = Array3::from_shape_vec((1, n_mels, n_frames), feats)?;
        let length = Array1::from_vec(vec![n_frames as i64]);

        let outputs = self.session.run(inputs![
            "audio_signal" => TensorRef::from_array_view(audio_signal.view())?,
            "length" => TensorRef::from_array_view(length.view())?,
        ])?;

        let embs = outputs
            .get("embs")
            .ok_or_else(|| anyhow!("model output 'embs' not found"))?
            .try_extract_array::<f32>()?;
        let mut v: Vec<f32> = embs.iter().copied().collect();

        // L2 normalize so cosine == dot product
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        v.iter_mut().for_each(|x| *x /= norm);
        Ok(v)
    }
}
