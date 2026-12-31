//! Token sampling strategies: greedy argmax, temperature, top-k, and nucleus top-p.

use crate::ops::softmax;
use serde::{Deserialize, Serialize};

/// Hyperparameter configuration for autoregressive token sampling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingConfig {
    /// Softmax temperature scaling (0.0 = greedy argmax).
    pub temperature: f32,
    /// Top-K candidate truncation (0 = disabled).
    pub top_k: usize,
    /// Nucleus cumulative probability threshold (1.0 = disabled).
    pub top_p: f32,
    /// Random seed for stochastic sampling.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    /// Creates a deterministic greedy sampling configuration.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 0,
        }
    }
}

/// Autoregressive token sampler with fast xorshift64 PRNG.
pub struct Sampler {
    config: SamplingConfig,
    rng_state: u64,
}

impl Sampler {
    /// Constructs a new Sampler from configuration.
    pub fn new(config: SamplingConfig) -> Self {
        let initial_state = if config.seed == 0 { 0x5EED_C0DE_1234_5678 } else { config.seed };
        Self {
            config,
            rng_state: initial_state,
        }
    }

    /// Fast 64-bit xorshift pseudo-random number generator.
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        (x as f32) / (u64::MAX as f32)
    }

    /// Whether this sampler runs deterministic greedy argmax.
    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.config.temperature <= 0.0 || self.config.top_k == 1
    }

    /// Computes the normalized post-temperature, post-top-k, post-top-p probability distribution over the vocabulary.
    pub fn distribution(&self, logits: &[f32]) -> Vec<f32> {
        let vocab = logits.len();
        let mut out = vec![0.0f32; vocab];
        if self.is_greedy() {
            let mut max_idx = 0;
            let mut max_val = logits[0];
            for (i, &v) in logits.iter().enumerate().skip(1) {
                if v > max_val {
                    max_val = v;
                    max_idx = i;
                }
            }
            out[max_idx] = 1.0;
            return out;
        }
        let inv_temp = 1.0 / self.config.temperature;
        let mut scaled_logits: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v * inv_temp)).collect();
        let truncate_k = self.config.top_k > 0 && self.config.top_k < scaled_logits.len();
        if truncate_k || self.config.top_p < 1.0 {
            scaled_logits.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        if truncate_k {
            scaled_logits.truncate(self.config.top_k);
        }
        let mut probs: Vec<f32> = scaled_logits.iter().map(|&(_, v)| v).collect();
        softmax(&mut probs);
        let mut cutoff_idx = probs.len();
        if self.config.top_p < 1.0 {
            let mut cum_prob = 0.0f32;
            for (i, &p) in probs.iter().enumerate() {
                cum_prob += p;
                if cum_prob >= self.config.top_p {
                    cutoff_idx = i + 1;
                    break;
                }
            }
        }
        probs.truncate(cutoff_idx);
        scaled_logits.truncate(cutoff_idx);
        let prob_sum: f32 = probs.iter().sum();
        if prob_sum > 0.0 {
            let inv_sum = 1.0 / prob_sum;
            for (&(idx, _), &p) in scaled_logits.iter().zip(probs.iter()) {
                out[idx] = p * inv_sum;
            }
        } else if let Some(&(idx, _)) = scaled_logits.first() {
            out[idx] = 1.0;
        }
        out
    }

    /// Samples a token ID from a normalized probability vector over the vocabulary.
    pub fn sample_from_probs(&mut self, probs: &[f32]) -> u32 {
        let r = self.next_f32();
        let mut acc = 0.0f32;
        let mut last_nonzero = 0usize;
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                last_nonzero = i;
                acc += p;
                if r <= acc {
                    return i as u32;
                }
            }
        }
        last_nonzero as u32
    }

    /// Verifies `draft_tokens` against `target_logits` (length `draft_tokens.len() + 1`) using exact speculative
    /// decoding: deterministic argmax match when greedy, or Leviathan et al. rejection sampling when stochastic.
    ///
    /// Returns `(accepted_draft_tokens, bonus_or_correction_token)`.
    pub fn verify_speculative(
        &mut self,
        draft_tokens: &[u32],
        draft_probs: &[Vec<f32>],
        target_logits: &[Vec<f32>],
    ) -> (Vec<u32>, u32) {
        assert_eq!(target_logits.len(), draft_tokens.len() + 1);
        let mut accepted = Vec::with_capacity(draft_tokens.len());
        if self.is_greedy() {
            for (i, &d) in draft_tokens.iter().enumerate() {
                let tgt = self.sample(&target_logits[i]);
                if tgt == d {
                    accepted.push(d);
                } else {
                    return (accepted, tgt);
                }
            }
            let bonus = self.sample(&target_logits[draft_tokens.len()]);
            return (accepted, bonus);
        }

        assert_eq!(draft_probs.len(), draft_tokens.len());
        for (i, &d) in draft_tokens.iter().enumerate() {
            let p = self.distribution(&target_logits[i]);
            let q = &draft_probs[i];
            let p_d = p[d as usize];
            let q_d = q[d as usize];
            let accept = if q_d <= 0.0 {
                p_d > 0.0
            } else if p_d >= q_d {
                true
            } else {
                self.next_f32() < (p_d / q_d)
            };
            if accept {
                accepted.push(d);
            } else {
                // Sample from the normalized residual distribution max(0, p - q).
                let mut residual: Vec<f32> = p.iter().zip(q.iter()).map(|(&pv, &qv)| (pv - qv).max(0.0)).collect();
                let sum: f32 = residual.iter().sum();
                let correction = if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for v in &mut residual {
                        *v *= inv;
                    }
                    self.sample_from_probs(&residual)
                } else {
                    self.sample_from_probs(&p)
                };
                return (accepted, correction);
            }
        }
        let p_bonus = self.distribution(&target_logits[draft_tokens.len()]);
        let bonus = self.sample_from_probs(&p_bonus);
        (accepted, bonus)
    }

    /// Samples the next token ID from raw output logits.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        assert!(!logits.is_empty(), "Logits slice cannot be empty");

        // 1. Greedy argmax if temperature is zero or top_k is 1
        if self.config.temperature <= 0.0 || self.config.top_k == 1 {
            #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
            if crate::spacemit_k3::enabled() {
                return crate::spacemit_k3::argmax_fast(logits);
            }
            let mut max_idx = 0;
            let mut max_val = logits[0];
            for (i, &v) in logits.iter().enumerate().skip(1) {
                if v > max_val {
                    max_val = v;
                    max_idx = i;
                }
            }
            return max_idx as u32;
        }

        // 2. Temperature scaling
        let inv_temp = 1.0 / self.config.temperature;
        let mut scaled_logits: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_temp))
            .collect();

        // 3. Order the candidates by descending logit whenever top-k or top-p truncates the list: the nucleus filter
        //    below accumulates probabilities from the front, so it must see the most likely tokens first (also when
        //    top-k is disabled or larger than the vocabulary). Ties keep the lower token id first.
        let truncate_k = self.config.top_k > 0 && self.config.top_k < scaled_logits.len();
        if truncate_k || self.config.top_p < 1.0 {
            scaled_logits.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        if truncate_k {
            scaled_logits.truncate(self.config.top_k);
        }

        // 4. Softmax over remaining candidates
        let mut probs: Vec<f32> = scaled_logits.iter().map(|&(_, v)| v).collect();
        softmax(&mut probs);

        // 5. Nucleus (Top-P) cumulative filtering
        let mut cutoff_idx = probs.len();
        if self.config.top_p < 1.0 {
            let mut cum_prob = 0.0f32;
            for (i, &p) in probs.iter().enumerate() {
                cum_prob += p;
                if cum_prob >= self.config.top_p {
                    cutoff_idx = i + 1;
                    break;
                }
            }
        }
        probs.truncate(cutoff_idx);
        scaled_logits.truncate(cutoff_idx);

        // Renormalize probabilities after truncation
        let prob_sum: f32 = probs.iter().sum();
        if prob_sum > 0.0 {
            let inv_sum = 1.0 / prob_sum;
            for p in probs.iter_mut() {
                *p *= inv_sum;
            }
        }

        // 6. Stochastic categorical sampling
        let r = self.next_f32();
        let mut acc = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            acc += p;
            if r <= acc || i == probs.len() - 1 {
                return scaled_logits[i].0 as u32;
            }
        }

        scaled_logits[0].0 as u32
    }
}
