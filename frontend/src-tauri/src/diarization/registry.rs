//! Speaker clustering.
//!
//! Two modes:
//! - `cluster()`: offline complete-linkage agglomerative clustering over a
//!   batch of embeddings. This is the reliable path — run it when recording
//!   stops (or on re-transcription).
//! - `SpeakerRegistry`: online greedy assignment for live provisional labels.
//!   These should be re-clustered with `cluster()` at stop.

/// Offline complete-linkage agglomerative clustering.
///
/// `embs` must be L2-normalized. Stops merging when the next merge would join
/// two clusters whose centroid cosine is below `stop_sim`. Clusters smaller
/// than `min_share` of the total are then absorbed into their nearest
/// neighbour. Returns a label (0-based, size-ordered) per input embedding.
pub fn cluster(embs: &[Vec<f32>], stop_sim: f32, min_share: f32) -> Vec<usize> {
    let n = embs.len();
    if n == 0 { return vec![]; }
    let dim = embs[0].len();

    // Each item starts as its own cluster; track members + centroid.
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut cents: Vec<Vec<f32>> = embs.iter().map(|e| e.clone()).collect();
    let mut alive: Vec<bool> = vec![true; n];

    // Pairwise item sims (immutable) and complete-linkage min-sim cache.
    let mut cmin = vec![0.0f32; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let s = cosine(&embs[i], &embs[j]);
            cmin[i * n + j] = s;
            cmin[j * n + i] = s;
        }
    }

    loop {
        // Among all pairs whose centroid cosine ≥ stop_sim, merge the one with
        // the highest complete-linkage value (anti-chain). Stop when none
        // qualify.
        let mut best: Option<(usize, usize, f32)> = None;
        for i in 0..n {
            if !alive[i] { continue; }
            for j in (i + 1)..n {
                if !alive[j] { continue; }
                let cs = cosine(&cents[i], &cents[j]);
                if cs < stop_sim { continue; }
                let ms = cmin[i * n + j];
                if best.map_or(true, |(_, _, bs)| ms > bs) {
                    best = Some((i, j, ms));
                }
            }
        }
        let (i, j, _) = match best { Some(b) => b, None => break };

        // Merge j into i.
        let (mi, mj) = (members[i].len() as f32, members[j].len() as f32);
        for d in 0..dim {
            cents[i][d] = (cents[i][d] * mi + cents[j][d] * mj) / (mi + mj);
        }
        let norm = cents[i].iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        cents[i].iter_mut().for_each(|x| *x /= norm);
        let moved = std::mem::take(&mut members[j]);
        members[i].extend(moved);
        alive[j] = false;

        // Update complete-linkage min-sim of i vs every other alive cluster.
        for k in 0..n {
            if !alive[k] || k == i { continue; }
            let v = cmin[i * n + k].min(cmin[j * n + k]);
            cmin[i * n + k] = v;
            cmin[k * n + i] = v;
        }
    }

    // Absorb tiny clusters into nearest (by centroid). A cluster survives only
    // if it has at least `min_share` of the total AND at least 4 segments —
    // the share floor handles long recordings, the absolute floor handles
    // short ones where 8% rounds to 1-2 noisy segments.
    let total: usize = members.iter().enumerate().filter(|(k, _)| alive[*k]).map(|(_, m)| m.len()).sum();
    let min_count = (((total as f32) * min_share).ceil() as usize).max(4);
    loop {
        let mut victim: Option<(usize, usize)> = None; // (small, into)
        for i in 0..n {
            if !alive[i] || members[i].len() >= min_count.max(2) { continue; }
            let mut best_j = None;
            for j in 0..n {
                if !alive[j] || j == i { continue; }
                let s = cosine(&cents[i], &cents[j]);
                if best_j.map_or(true, |(_, bs)| s > bs) { best_j = Some((j, s)); }
            }
            if let Some((j, _)) = best_j { victim = Some((i, j)); break; }
        }
        match victim {
            Some((i, j)) => {
                let moved = std::mem::take(&mut members[i]);
                members[j].extend(moved);
                alive[i] = false;
            }
            None => break,
        }
    }

    // Compact labels, ordered by descending size.
    let mut order: Vec<usize> = (0..n).filter(|&k| alive[k]).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(members[k].len()));
    let mut labels = vec![0usize; n];
    for (new_id, &k) in order.iter().enumerate() {
        for &m in &members[k] { labels[m] = new_id; }
    }
    labels
}


pub struct SpeakerRegistry {
    threshold: f32,
    speakers: Vec<Speaker>,
}

struct Speaker {
    id: String,
    centroid: Vec<f32>,
    count: usize,
}

impl SpeakerRegistry {
    pub fn new(threshold: f32) -> Self {
        Self { threshold, speakers: Vec::new() }
    }

    pub fn set_threshold(&mut self, t: f32) {
        self.threshold = t;
    }

    /// Assign an L2-normalized embedding to a speaker; returns (id, similarity).
    /// `duration_s` gates new-speaker creation: short segments are force-assigned
    /// to the nearest existing centroid (without updating it) rather than
    /// spawning a singleton.
    pub fn assign(&mut self, emb: &[f32], duration_s: f32) -> (String, f32) {
        const MIN_DUR_FOR_NEW: f32 = 2.5;
        let mut best: Option<(usize, f32)> = None;
        for (i, sp) in self.speakers.iter().enumerate() {
            let s = cosine(emb, &sp.centroid);
            if best.map_or(true, |(_, bs)| s > bs) {
                best = Some((i, s));
            }
        }

        // Short segment with at least one known speaker: snap to nearest, don't
        // pollute the centroid.
        if duration_s < MIN_DUR_FOR_NEW {
            if let Some((idx, sim)) = best {
                return (self.speakers[idx].id.clone(), sim);
            }
        }

        match best {
            Some((idx, sim)) if sim >= self.threshold => {
                let sp = &mut self.speakers[idx];
                // Running mean centroid, then re-normalize.
                let n = sp.count as f32;
                for (c, e) in sp.centroid.iter_mut().zip(emb) {
                    *c = (*c * n + e) / (n + 1.0);
                }
                let norm = sp.centroid.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                sp.centroid.iter_mut().for_each(|x| *x /= norm);
                sp.count += 1;
                (sp.id.clone(), sim)
            }
            _ => {
                let id = format!("Speaker {}", self.speakers.len() + 1);
                self.speakers.push(Speaker {
                    id: id.clone(),
                    centroid: emb.to_vec(),
                    count: 1,
                });
                let sim = best.map(|(_, s)| s).unwrap_or(0.0);
                (id, sim)
            }
        }
    }

    pub fn len(&self) -> usize {
        self.speakers.len()
    }

    pub fn debug_centroid_sims(&self) {
        let n = self.speakers.len();
        eprintln!("--- centroid pairwise cosine ({} speakers) ---", n);
        for i in 0..n {
            for j in (i + 1)..n {
                let s = cosine(&self.speakers[i].centroid, &self.speakers[j].centroid);
                eprintln!("  {} ({}) <-> {} ({}): {:.3}",
                    self.speakers[i].id, self.speakers[i].count,
                    self.speakers[j].id, self.speakers[j].count, s);
            }
        }
    }

    /// Post-hoc cleanup: merge speakers whose centroids are closer than
    /// `merge_threshold`, and absorb tiny speakers (< `min_share` of total
    /// segments) into their nearest neighbour. Returns a remap from old id →
    /// surviving id.
    pub fn finalize(&mut self, merge_threshold: f32, min_share: f32) -> std::collections::HashMap<String, String> {
        use std::collections::HashMap;
        let mut remap: HashMap<String, String> = HashMap::new();
        let total: usize = self.speakers.iter().map(|s| s.count).sum();

        loop {
            let n = self.speakers.len();
            if n <= 1 { break; }
            // Find the closest pair, or a tiny speaker to absorb.
            let mut victim: Option<(usize, usize, f32)> = None; // (from, into, sim)
            for i in 0..n {
                let small = (self.speakers[i].count as f32) < (total as f32 * min_share);
                for j in 0..n {
                    if i == j { continue; }
                    let s = cosine(&self.speakers[i].centroid, &self.speakers[j].centroid);
                    let trigger = s >= merge_threshold || small;
                    if trigger && victim.map_or(true, |(_, _, vs)| s > vs) {
                        victim = Some((i, j, s));
                    }
                }
            }
            match victim {
                Some((i, j, _)) => {
                    let (from_id, from_centroid, from_count) = {
                        let f = &self.speakers[i];
                        (f.id.clone(), f.centroid.clone(), f.count)
                    };
                    let into = &mut self.speakers[j];
                    let nj = into.count as f32;
                    let ni = from_count as f32;
                    for (c, e) in into.centroid.iter_mut().zip(&from_centroid) {
                        *c = (*c * nj + e * ni) / (nj + ni);
                    }
                    let norm = into.centroid.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                    into.centroid.iter_mut().for_each(|x| *x /= norm);
                    into.count += from_count;
                    let into_id = into.id.clone();
                    // redirect anything already mapped to from_id
                    for v in remap.values_mut() {
                        if *v == from_id { *v = into_id.clone(); }
                    }
                    remap.insert(from_id, into_id);
                    self.speakers.remove(i);
                }
                None => break,
            }
        }
        remap
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}
