//! Kaldi/NeMo-compatible log-mel filterbank features for speaker embedding.
//! Matches the preprocessing the sherpa-onnx NeMo SpeakerNet export expects:
//! 16 kHz, 25 ms frames, 10 ms hop, 512-point FFT, 64 mel bins, log energies,
//! per-utterance mean normalization.

use realfft::RealFftPlanner;
use std::f32::consts::PI;

const SAMPLE_RATE: f32 = 16_000.0;
const FRAME_LEN: usize = 400; // 25 ms
const FRAME_SHIFT: usize = 160; // 10 ms
const N_FFT: usize = 512;
const N_BINS: usize = N_FFT / 2 + 1;
#[derive(Clone, Copy)]
pub enum Window { Povey, Hann }

pub struct FbankOpts {
    pub n_mels: usize,
    pub preemph: f32,
    pub cmn: bool,
    /// Normalize variance to 1 per mel band (CMVN) in addition to mean removal.
    pub cvn: bool,
    pub use_power: bool,
    pub window: Window,
}
impl Default for FbankOpts {
    fn default() -> Self {
        // Tuned against kaldi-native-fbank reference on real recordings:
        // no pre-emphasis, per-utterance CMN, magnitude (not power) spectrum.
        Self { n_mels: 64, preemph: 0.0, cmn: true, cvn: false, use_power: false, window: Window::Povey }
    }
}
impl FbankOpts {
    /// Match NeMo's `AudioToMelSpectrogramPreprocessor` defaults used by the
    /// TitaNet/SpeakerNet checkpoints: Hann window, power spectrum, per-feature
    /// CMVN (mean+variance), no pre-emphasis.
    pub fn nemo(n_mels: usize) -> Self {
        Self { n_mels, preemph: 0.0, cmn: true, cvn: true, use_power: true, window: Window::Hann }
    }
}

pub struct Fbank {
    planner: RealFftPlanner<f32>,
    window: [f32; FRAME_LEN],
    mel_banks: Vec<[f32; N_BINS]>,
    opts: FbankOpts,
}

impl Fbank {
    pub fn new() -> Self {
        Self::with_opts(FbankOpts::default())
    }
    pub fn with_opts(opts: FbankOpts) -> Self {
        let mut window = [0.0f32; FRAME_LEN];
        for (i, w) in window.iter_mut().enumerate() {
            let h = 0.5 - 0.5 * (2.0 * PI * i as f32 / (FRAME_LEN - 1) as f32).cos();
            *w = match opts.window {
                Window::Hann => h,
                Window::Povey => h.powf(0.85),
            };
        }
        Self {
            planner: RealFftPlanner::new(),
            window,
            mel_banks: build_mel_banks(opts.n_mels),
            opts,
        }
    }

    pub fn n_mels(&self) -> usize {
        self.opts.n_mels
    }

    /// Compute log-mel features. Returns (features[n_mels * n_frames] row-major
    /// as [n_mels][n_frames], n_frames).
    pub fn compute(&mut self, wav: &[f32]) -> (Vec<f32>, usize) {
        let n_mels = self.opts.n_mels;
        if wav.len() < FRAME_LEN {
            return (vec![0.0; n_mels], 1);
        }
        let n_frames = 1 + (wav.len() - FRAME_LEN) / FRAME_SHIFT;
        let fft = self.planner.plan_fft_forward(N_FFT);
        let mut in_buf = fft.make_input_vec();
        let mut out_buf = fft.make_output_vec();

        // feats laid out [mel][frame]
        let mut feats = vec![0.0f32; n_mels * n_frames];

        for f in 0..n_frames {
            let start = f * FRAME_SHIFT;
            let frame = &wav[start..start + FRAME_LEN];

            // (Optional pre-emphasis) + DC removal + window into FFT buffer
            let mean: f32 = frame.iter().sum::<f32>() / FRAME_LEN as f32;
            in_buf.iter_mut().for_each(|x| *x = 0.0);
            let pe = self.opts.preemph;
            let mut prev = frame[0] - mean;
            in_buf[0] = prev * self.window[0];
            for i in 1..FRAME_LEN {
                let s = frame[i] - mean;
                in_buf[i] = (s - pe * prev) * self.window[i];
                prev = s;
            }

            fft.process(&mut in_buf, &mut out_buf).unwrap();

            // Power or magnitude spectrum
            let mut power = [0.0f32; N_BINS];
            for (i, c) in out_buf.iter().enumerate() {
                let p = c.re * c.re + c.im * c.im;
                power[i] = if self.opts.use_power { p } else { p.sqrt() };
            }

            // Mel filterbank + log
            for (m, bank) in self.mel_banks.iter().enumerate() {
                let mut e = 0.0f32;
                for i in 0..power.len() {
                    e += power[i] * bank[i];
                }
                feats[m * n_frames + f] = e.max(1e-10).ln();
            }
        }

        if self.opts.cmn {
            // Per-utterance mean (and optional variance) normalization per band.
            for m in 0..n_mels {
                let row = &mut feats[m * n_frames..(m + 1) * n_frames];
                let mean: f32 = row.iter().sum::<f32>() / n_frames as f32;
                row.iter_mut().for_each(|x| *x -= mean);
                if self.opts.cvn {
                    let var: f32 = row.iter().map(|x| x * x).sum::<f32>() / n_frames as f32;
                    let inv_std = 1.0 / (var.sqrt() + 1e-5);
                    row.iter_mut().for_each(|x| *x *= inv_std);
                }
            }
        }

        (feats, n_frames)
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * ((mel / 1127.0).exp() - 1.0)
}

fn build_mel_banks(n_mels: usize) -> Vec<[f32; N_BINS]> {
    let fft_bin_hz = SAMPLE_RATE / N_FFT as f32;
    let mel_lo = hz_to_mel(0.0);
    let mel_hi = hz_to_mel(SAMPLE_RATE / 2.0);
    let mel_step = (mel_hi - mel_lo) / (n_mels + 1) as f32;

    let mut banks = vec![[0.0f32; N_BINS]; n_mels];
    for m in 0..n_mels {
        let left = mel_to_hz(mel_lo + mel_step * m as f32);
        let center = mel_to_hz(mel_lo + mel_step * (m + 1) as f32);
        let right = mel_to_hz(mel_lo + mel_step * (m + 2) as f32);
        for b in 0..N_BINS {
            let hz = b as f32 * fft_bin_hz;
            let w = if hz <= left || hz >= right {
                0.0
            } else if hz <= center {
                (hz - left) / (center - left)
            } else {
                (right - hz) / (right - center)
            };
            banks[m][b] = w;
        }
    }
    banks
}
