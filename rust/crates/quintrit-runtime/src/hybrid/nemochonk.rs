//! Text inference for the NemoChonk Nano GGUF layout.

#[cfg(feature = "cuda")]
pub(crate) mod cuda;

use super::{
    Hadamard, HadamardSpec, HybridModel, Proj, ProjScratch, Weights, causal_conv_step,
    select_sigmoid_experts,
};
use crate::config::ModelConfig;
use crate::kv_cache::KVCache;
use crate::layer::BlockScaledLayer;
use crate::ops::{
    f16_to_f32, f32_to_f16_slice, ggml_vec_dot_f32, rms_norm, sigmoid_f32, silu, softmax,
    softplus_f32,
};
use crate::quant::{K45Layer, Q6KLayer};
use quintrit_format::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_PTQ1_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0, GgufFile, GgufMetadataValue, MappedTensor,
};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};

pub(crate) const METADATA_KEYS: &[&str] = &[
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "expert_gating_func",
    "hyper_connection.count",
    "moe_latent_size",
    "router_bias_space",
];

const HOUSEHOLDER_STEPS: usize = 3;
const CACHED_EXPERTS_PER_LAYER: usize = 32;

#[derive(Clone)]
pub(crate) struct Decoder {
    layers: Vec<Layer>,
    streams: usize,
    output_read: Vec<f32>,
    weight_bytes: usize,
}

#[derive(Clone)]
struct Layer {
    attention: HyperConnection,
    mixer: Mixer,
    ffn: Option<(HyperConnection, FeedForward)>,
}

#[derive(Clone)]
struct HyperConnection {
    read: Vec<f32>,
    write: Vec<f32>,
    mix: Vec<f32>,
    norm: Vec<f32>,
}

impl HyperConnection {
    fn read(&self, streams: &[f32], eps: f32, out: &mut [f32]) {
        read_streams(streams, &self.read, out);
        let input = out.to_vec();
        rms_norm(&input, &self.norm, eps, out);
    }

    fn write(&self, streams: &mut [f32], update: &[f32]) {
        let n = self.write.len();
        let mut next = vec![0.0; n];
        for (row, &value) in streams.chunks_exact_mut(n).zip(update) {
            for ((dst, weights), &write) in next
                .iter_mut()
                .zip(self.mix.chunks_exact(n))
                .zip(&self.write)
            {
                *dst = ggml_vec_dot_f32(row, weights) + write * value;
            }
            row.copy_from_slice(&next);
        }
    }
}

fn read_streams(streams: &[f32], weights: &[f32], out: &mut [f32]) {
    for (out, streams) in out.iter_mut().zip(streams.chunks_exact(weights.len())) {
        *out = ggml_vec_dot_f32(streams, weights);
    }
}

#[derive(Clone)]
enum Mixer {
    Recurrent(Box<GatedDeltaProduct>),
    Sparse(Box<SparseAttention>),
}

#[derive(Clone)]
struct Projection {
    #[cfg(feature = "cuda")]
    name: String,
    cpu: Proj,
}

struct Execution<'a> {
    cpu: &'a mut ProjScratch,
    #[cfg(feature = "cuda")]
    cuda: Option<&'a mut cuda::Work>,
}

impl Projection {
    fn forward(
        &self,
        x: &[f32],
        out: &mut [f32],
        execution: &mut Execution<'_>,
    ) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = execution.cuda.as_mut()
            && let Some(result) = cuda.forward(&self.name, x, out, self.cpu.hadamard.as_ref())
        {
            return result;
        }
        self.cpu.forward(x, out, execution.cpu);
        Ok(())
    }
}

#[derive(Clone)]
struct GatedDeltaProduct {
    q: Projection,
    k: Projection,
    v: Projection,
    gate: Projection,
    output: Projection,
    alpha: Projection,
    beta: Projection,
    conv: Vec<f32>,
    decay: Vec<f32>,
    bias: Vec<f32>,
    norm: Vec<f32>,
    slot: usize,
    heads: usize,
    key_dim: usize,
    value_dim: usize,
    kernel: usize,
}

fn project(
    projection: &Projection,
    input: &[f32],
    execution: &mut Execution<'_>,
) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0; projection.cpu.rows];
    projection.forward(input, &mut out, execution)?;
    Ok(out)
}

impl GatedDeltaProduct {
    fn forward(
        &self,
        x: &[f32],
        kv: &mut KVCache,
        eps: f32,
        out: &mut [f32],
        s: &mut Execution<'_>,
    ) -> Result<(), String> {
        let q_width = self.heads * self.key_dim;
        let v_width = self.heads * self.value_dim;
        let mut qkv = project(&self.q, x, s)?;
        qkv.extend(project(&self.k, x, s)?);
        qkv.extend(project(&self.v, x, s)?);
        let beta = project(&self.beta, x, s)?;
        let alpha = project(&self.alpha, x, s)?;
        let gate = project(&self.gate, x, s)?;
        let (conv, state) = kv.recurrent_state_mut(self.slot);
        let mut mixed = vec![0.0; qkv.len()];
        causal_conv_step(conv, &self.conv, self.kernel, &qkv, None, &mut mixed);
        silu(&mixed, &mut qkv);
        let (q, rest) = qkv.split_at_mut(q_width);
        let (k, v) = rest.split_at_mut(q_width * HOUSEHOLDER_STEPS);
        let unit = vec![1.0; self.key_dim];
        let mut normalized_head = vec![0.0; self.key_dim];
        let scale = (self.key_dim as f32).sqrt().recip();
        for head in q
            .chunks_exact_mut(self.key_dim)
            .chain(k.chunks_exact_mut(self.key_dim))
        {
            rms_norm(
                head,
                &unit,
                1e-6 / self.key_dim as f32,
                &mut normalized_head,
            );
            for (dst, &value) in head.iter_mut().zip(&normalized_head) {
                *dst = value * scale;
            }
        }

        let mut values = vec![0.0; v_width];
        let mut normalized = vec![0.0; v_width];
        let ones = vec![1.0; self.value_dim];
        for (head, st) in state
            .chunks_exact_mut(self.key_dim * self.value_dim)
            .enumerate()
        {
            let q = &q[head * self.key_dim..(head + 1) * self.key_dim];
            let out_values = &mut values[head * self.value_dim..(head + 1) * self.value_dim];
            let decay = (softplus_f32(alpha[head] + self.bias[head]) * self.decay[head]).exp();
            for w in st.iter_mut() {
                *w *= decay;
            }
            for step in 0..HOUSEHOLDER_STEPS {
                let index = step * self.heads + head;
                let k = &k[index * self.key_dim..(index + 1) * self.key_dim];
                let v = &v[index * self.value_dim..(index + 1) * self.value_dim];
                let beta = sigmoid_f32(beta[index]);
                for (row, &target) in st.chunks_exact_mut(self.key_dim).zip(v) {
                    let delta = (target - ggml_vec_dot_f32(row, k)) * beta;
                    update_row(row, k, delta);
                }
            }
            for (dst, row) in out_values.iter_mut().zip(st.chunks_exact(self.key_dim)) {
                *dst = ggml_vec_dot_f32(row, q) * scale;
            }
        }
        let mut activated = vec![0.0; v_width];
        silu(&gate, &mut activated);
        for (value, g) in values.iter_mut().zip(activated) {
            *value *= g;
        }
        for (value, norm) in values
            .chunks_exact(self.value_dim)
            .zip(normalized.chunks_exact_mut(self.value_dim))
        {
            rms_norm(value, &ones, eps, norm);
        }
        for (v, &w) in normalized.iter_mut().zip(&self.norm) {
            *v *= w;
        }
        self.output.forward(&normalized, out, s)
    }
}

crate::dispatch::multiversion! {
    fn update_row(row: &mut [f32], key: &[f32], delta: f32) {
        for (w, &k) in row.iter_mut().zip(key) {
            *w = k.mul_add(delta, *w);
        }
    }
}

#[derive(Clone)]
struct SparseAttention {
    q: Projection,
    k: Projection,
    v: Projection,
    output: Projection,
    index_q: Projection,
    index_k: Projection,
    index_weights: Projection,
    q_norm: LayerNorm,
    k_norm: LayerNorm,
    slot: usize,
    key_dim: usize,
    index_dim: usize,
    index_top_k: usize,
}

#[derive(Clone)]
struct LayerNorm {
    weights: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl LayerNorm {
    fn apply(&self, x: &mut [f32]) {
        let mean = (x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64) as f32;
        for v in x.iter_mut() {
            *v -= mean;
        }
        let variance = ggml_vec_dot_f32(x, x) / x.len() as f32;
        let scale = (variance + self.eps).sqrt().recip();
        for ((v, &w), &b) in x.iter_mut().zip(&self.weights).zip(&self.bias) {
            *v = *v * scale * w + b;
        }
    }
}

impl SparseAttention {
    fn positions(
        &self,
        x: &[f32],
        pos: usize,
        kv: &KVCache,
        s: &mut Execution<'_>,
    ) -> Result<Vec<usize>, String> {
        let mut positions: Vec<_> = (0..=pos).collect();
        if positions.len() <= self.index_top_k {
            return Ok(positions);
        }
        let mut normalized = x.to_vec();
        self.q_norm.apply(&mut normalized);
        let q = project(&self.index_q, &normalized, s)?;
        let weights = project(&self.index_weights, x, s)?;
        let scale = ((self.index_dim * weights.len()) as f32).sqrt().recip();
        let scores: Vec<f32> = positions
            .iter()
            .map(|&p| {
                let k = &kv.get_key(self.slot + 1, p, 0)[..self.index_dim];
                q.chunks_exact(self.index_dim)
                    .zip(&weights)
                    .map(|(q, &w)| {
                        let dot = q
                            .iter()
                            .zip(k)
                            .map(|(&q, &k)| q * f16_to_f32(k))
                            .sum::<f32>();
                        dot.max(0.0) * (w * scale)
                    })
                    .sum()
            })
            .collect();
        positions.select_nth_unstable_by(self.index_top_k, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        positions.truncate(self.index_top_k);
        positions.sort_unstable();
        Ok(positions)
    }

    fn forward(
        &self,
        x: &[f32],
        pos: usize,
        kv: &mut KVCache,
        out: &mut [f32],
        s: &mut Execution<'_>,
    ) -> Result<(), String> {
        let q = project(&self.q, x, s)?;
        let k = project(&self.k, x, s)?;
        let v = project(&self.v, x, s)?;
        let mut index = project(&self.index_k, x, s)?;
        self.k_norm.apply(&mut index);
        let mut k16 = vec![0; self.key_dim];
        let mut v16 = vec![0; self.key_dim];
        let mut idx16 = vec![0; self.key_dim];
        f32_to_f16_slice(&k, &mut k16);
        f32_to_f16_slice(&v, &mut v16);
        f32_to_f16_slice(&index, &mut idx16[..self.index_dim]);
        kv.append(self.slot, pos, &k16, &v16);
        kv.append(self.slot + 1, pos, &idx16, &idx16);

        let positions = self.positions(x, pos, kv, s)?;
        let mut combined = vec![0.0; q.len()];
        let mut scores = vec![0.0; positions.len()];
        let scale = (self.key_dim as f32).sqrt().recip();
        for (head, out) in q
            .chunks_exact(self.key_dim)
            .zip(combined.chunks_exact_mut(self.key_dim))
        {
            for (&p, score) in positions.iter().zip(&mut scores) {
                *score = head
                    .iter()
                    .zip(kv.get_key(self.slot, p, 0))
                    .map(|(&q, &k)| q * f16_to_f32(k))
                    .sum::<f32>()
                    * scale;
            }
            softmax(&mut scores);
            for (&p, &score) in positions.iter().zip(&scores) {
                for (dst, &v) in out.iter_mut().zip(kv.get_val(self.slot, p, 0)) {
                    *dst += f16_to_f32(v) * score;
                }
            }
        }
        self.output.forward(&combined, out, s)
    }
}

#[derive(Clone)]
enum FeedForward {
    Dense(Box<Dense>),
    Routed(Box<Routed>),
}

#[derive(Clone)]
struct Dense {
    up: Projection,
    down: Projection,
}

impl Dense {
    fn forward(&self, x: &[f32], out: &mut [f32], s: &mut Execution<'_>) -> Result<(), String> {
        let mut hidden = project(&self.up, x, s)?;
        clamped_relu_sqr(&mut hidden);
        self.down.forward(&hidden, out, s)
    }
}

fn clamped_relu_sqr(values: &mut [f32]) {
    for value in values {
        let clamped = (16.0 * (*value / 16.0).tanh()).max(0.0);
        *value = clamped * clamped;
    }
}

#[derive(Clone)]
struct Routed {
    read: Vec<f32>,
    pre_norm: Vec<f32>,
    router: Projection,
    bias: Vec<f32>,
    latent_down: Projection,
    latent_up: Projection,
    latent_norm: Vec<f32>,
    shared: Dense,
    experts: Experts,
    used: usize,
    norm: bool,
    scale: f32,
}

#[derive(Clone)]
struct ExpertTensor {
    #[cfg(feature = "cuda")]
    name: String,
    data: Option<MappedTensor>,
    hadamard: Option<Hadamard>,
    rows: usize,
    cols: usize,
    bytes_per_expert: usize,
}

impl ExpertTensor {
    fn prepare(&self, expert: usize, threads: usize) -> Projection {
        let start = expert * self.bytes_per_expert;
        let bytes = &self.data.as_ref().expect("mapped expert array").as_ref()
            [start..start + self.bytes_per_expert];
        let layer = BlockScaledLayer::from_ptq1_0(bytes, self.rows, self.cols, threads)
            .expect("validated expert array");
        Projection {
            #[cfg(feature = "cuda")]
            name: self.name.clone(),
            cpu: Proj {
                weights: Weights::Ternary(crate::layer::LinearLayer::BlockScaled(layer)),
                rows: self.rows,
                cols: self.cols,
                hadamard: self.hadamard.clone(),
            },
        }
    }
}

#[derive(Clone)]
struct Experts {
    up: ExpertTensor,
    down: ExpertTensor,
    threads: usize,
    cache: Arc<Mutex<VecDeque<(usize, Arc<Dense>)>>>,
}

impl Experts {
    fn forward(
        &self,
        id: usize,
        x: &[f32],
        out: &mut [f32],
        execution: &mut Execution<'_>,
    ) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = execution.cuda.as_mut() {
            let mut hidden = vec![0.0; self.up.rows];
            cuda.expert(&self.up, id, x, &mut hidden)?;
            clamped_relu_sqr(&mut hidden);
            return cuda.expert(&self.down, id, &hidden, out);
        }
        self.get(id).forward(x, out, execution)
    }

    fn get(&self, id: usize) -> Arc<Dense> {
        let mut cache = self.cache.lock().unwrap();
        if let Some(index) = cache.iter().position(|(existing, _)| *existing == id) {
            let entry = cache.remove(index).unwrap();
            let weights = Arc::clone(&entry.1);
            cache.push_back(entry);
            return weights;
        }
        let weights = Arc::new(Dense {
            up: self.up.prepare(id, self.threads),
            down: self.down.prepare(id, self.threads),
        });
        if cache.len() == CACHED_EXPERTS_PER_LAYER {
            cache.pop_front();
        }
        cache.push_back((id, Arc::clone(&weights)));
        weights
    }
}

impl Routed {
    fn forward(
        &self,
        shared_in: &[f32],
        routed_in: &[f32],
        eps: f32,
        out: &mut [f32],
        s: &mut Execution<'_>,
    ) -> Result<(), String> {
        let logits = project(&self.router, routed_in, s)?;
        let (chosen, weights) =
            select_sigmoid_experts(&logits, &self.bias, self.used, self.norm, self.scale);
        let latent = project(&self.latent_down, routed_in, s)?;
        let mut mixed = vec![0.0; latent.len()];
        let mut expert = vec![0.0; latent.len()];
        for (id, w) in chosen.into_iter().zip(weights) {
            self.experts.forward(id, &latent, &mut expert, s)?;
            for (dst, &v) in mixed.iter_mut().zip(&expert) {
                *dst += v * w;
            }
        }
        rms_norm(&mixed, &self.latent_norm, eps, &mut expert);
        let routed = project(&self.latent_up, &expert, s)?;
        self.shared.forward(shared_in, out, s)?;
        for (dst, v) in out.iter_mut().zip(routed) {
            *dst += v;
        }
        Ok(())
    }
}

impl Decoder {
    pub(super) fn forward(
        &self,
        x: &mut [f32],
        pos: usize,
        kv: &mut KVCache,
        eps: f32,
        scratch: &mut ProjScratch,
        observer: &mut dyn FnMut(usize, &[f32]),
    ) {
        let mut execution = Execution {
            cpu: scratch,
            #[cfg(feature = "cuda")]
            cuda: None,
        };
        self.execute(x, pos, kv, eps, &mut execution, observer)
            .expect("CPU projections are infallible");
    }

    fn execute(
        &self,
        x: &mut [f32],
        pos: usize,
        kv: &mut KVCache,
        eps: f32,
        execution: &mut Execution<'_>,
        observer: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), String> {
        let mut streams = vec![0.0; x.len() * self.streams];
        for (row, &v) in streams.chunks_exact_mut(self.streams).zip(x.iter()) {
            row.fill(v);
        }
        let mut input = vec![0.0; x.len()];
        let mut update = vec![0.0; x.len()];
        let mut shortcut = vec![0.0; x.len()];
        for (index, layer) in self.layers.iter().enumerate() {
            layer.attention.read(&streams, eps, &mut input);
            if let Some((_, FeedForward::Routed(r))) = &layer.ffn {
                read_streams(&streams, &r.read, &mut shortcut);
                rms_norm(&shortcut, &r.pre_norm, eps, x);
                shortcut.copy_from_slice(x);
            }
            match &layer.mixer {
                Mixer::Recurrent(m) => m.forward(&input, kv, eps, &mut update, execution)?,
                Mixer::Sparse(m) => m.forward(&input, pos, kv, &mut update, execution)?,
            }
            layer.attention.write(&mut streams, &update);
            if let Some((hc, ffn)) = &layer.ffn {
                hc.read(&streams, eps, &mut input);
                match ffn {
                    FeedForward::Dense(d) => d.forward(&input, &mut update, execution)?,
                    FeedForward::Routed(r) => {
                        r.forward(&input, &shortcut, eps, &mut update, execution)?
                    }
                }
                hc.write(&mut streams, &update);
            }
            read_streams(&streams, &self.output_read, x);
            observer(index, x);
        }
        Ok(())
    }

    fn visit(
        &mut self,
        mut projection: impl FnMut(&mut Proj),
        mut experts: impl FnMut(&mut Experts),
    ) {
        for layer in &mut self.layers {
            match &mut layer.mixer {
                Mixer::Recurrent(m) => {
                    for p in [
                        &mut m.q,
                        &mut m.k,
                        &mut m.v,
                        &mut m.gate,
                        &mut m.output,
                        &mut m.alpha,
                        &mut m.beta,
                    ] {
                        projection(&mut p.cpu);
                    }
                }
                Mixer::Sparse(m) => {
                    for p in [
                        &mut m.q,
                        &mut m.k,
                        &mut m.v,
                        &mut m.output,
                        &mut m.index_q,
                        &mut m.index_k,
                        &mut m.index_weights,
                    ] {
                        projection(&mut p.cpu);
                    }
                }
            }
            match &mut layer.ffn {
                Some((_, FeedForward::Dense(d))) => {
                    projection(&mut d.up.cpu);
                    projection(&mut d.down.cpu);
                }
                Some((_, FeedForward::Routed(r))) => {
                    for p in [
                        &mut r.router,
                        &mut r.latent_down,
                        &mut r.latent_up,
                        &mut r.shared.up,
                        &mut r.shared.down,
                    ] {
                        projection(&mut p.cpu);
                    }
                    experts(&mut r.experts);
                }
                None => {}
            }
        }
    }

    pub(super) fn set_num_threads(&mut self, threads: usize) {
        self.visit(
            |p| p.set_num_threads(threads),
            |e| {
                if e.threads != threads {
                    e.threads = threads;
                    e.cache = Arc::default();
                }
            },
        );
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.weight_bytes
    }
}

struct Reader<'a> {
    g: &'a GgufFile,
    used: HashSet<String>,
    threads: Option<usize>,
    hadamard: Option<HadamardSpec>,
}

impl Reader<'_> {
    fn tensor(&mut self, name: &str, dims: &[usize], types: &[u32]) -> Result<u32, String> {
        let t = self
            .g
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing NemoChonk tensor '{name}'"))?;
        if dims.contains(&0)
            || !t.shape.starts_with(dims)
            || t.shape[dims.len()..].iter().any(|&d| d != 1)
            || !types.contains(&t.tensor_type)
            || t.byte_len().is_none()
        {
            return Err(format!(
                "invalid NemoChonk tensor '{name}': shape {:?}, type {}; expected {dims:?}, types {types:?}",
                t.shape, t.tensor_type
            ));
        }
        let block = match t.tensor_type {
            GGML_TYPE_Q4_K | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K => 256,
            GGML_TYPE_Q8_0 => 32,
            GGML_TYPE_PTQ1_0 => 128,
            _ => 1,
        };
        if !dims[0].is_multiple_of(block) {
            return Err(format!(
                "NemoChonk tensor '{name}' row width must be divisible by {block}"
            ));
        }
        self.used.insert(name.to_string());
        Ok(t.tensor_type)
    }

    fn values(&mut self, name: &str, dims: &[usize], types: &[u32]) -> Result<Vec<f32>, String> {
        self.tensor(name, dims, types)?;
        if self.threads.is_none() {
            return Ok(Vec::new());
        }
        self.g
            .get_tensor_f32_cast(name)
            .ok_or_else(|| format!("cannot read NemoChonk tensor '{name}'"))
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        self.values(name, &[len], &[GGML_TYPE_F32, GGML_TYPE_F16])
    }

    fn transform(&self, name: &str, cols: usize) -> Result<Option<Hadamard>, String> {
        self.hadamard
            .as_ref()
            .filter(|h| h.weights.contains_key(name))
            .map(|h| h.transform_for(cols))
            .transpose()
    }

    fn projection(&mut self, name: &str, rows: usize, cols: usize) -> Result<Projection, String> {
        let ty = self.tensor(
            name,
            &[cols, rows],
            &[
                GGML_TYPE_F32,
                GGML_TYPE_F16,
                GGML_TYPE_Q4_K,
                GGML_TYPE_Q5_K,
                GGML_TYPE_Q6_K,
                GGML_TYPE_Q8_0,
            ],
        )?;
        let hadamard = self.transform(name, cols)?;
        let mut weights = Weights::F32(Vec::new());
        if let Some(threads) = self.threads {
            let bytes = self
                .g
                .get_tensor_data(name)
                .ok_or_else(|| format!("cannot read NemoChonk tensor '{name}'"))?;
            weights = match ty {
                GGML_TYPE_F32 => Weights::F32(
                    bytes
                        .chunks_exact(4)
                        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
                        .collect(),
                ),
                GGML_TYPE_F16 => Weights::F16(crate::quant::F16Layer::from_f16_bytes(
                    bytes, rows, cols, threads,
                )?),
                GGML_TYPE_Q4_K => Weights::Q4K(K45Layer::from_q4_k(bytes, rows, cols, threads)?),
                GGML_TYPE_Q5_K => Weights::Q4K(K45Layer::from_q5_k(bytes, rows, cols, threads)?),
                GGML_TYPE_Q6_K => Weights::Q6K(Q6KLayer::from_q6_k(bytes, rows, cols, threads)?),
                GGML_TYPE_Q8_0 => {
                    let mut qs = Vec::with_capacity(rows * cols);
                    let mut d = Vec::with_capacity(rows * cols / 32);
                    for block in bytes.chunks_exact(34) {
                        d.push(f16_to_f32(u16::from_le_bytes([block[0], block[1]])));
                        qs.extend(block[2..].iter().map(|&v| v as i8));
                    }
                    Weights::Q8 { qs, d, threads }
                }
                _ => unreachable!("checked projection type"),
            };
        }
        Ok(Projection {
            #[cfg(feature = "cuda")]
            name: name.to_string(),
            cpu: Proj {
                weights,
                rows,
                cols,
                hadamard,
            },
        })
    }

    fn experts(
        &mut self,
        name: &str,
        count: usize,
        rows: usize,
        cols: usize,
    ) -> Result<ExpertTensor, String> {
        self.tensor(name, &[cols, rows, count], &[GGML_TYPE_PTQ1_0])?;
        let bytes_per_expert = self.g.tensors[name].byte_len().unwrap() / count;
        let data = if self.threads.is_some() {
            Some(
                self.g
                    .map_tensor(name)
                    .ok_or_else(|| format!("cannot map NemoChonk tensor '{name}'"))?,
            )
        } else {
            None
        };
        let hadamard = self.transform(name, cols)?;
        Ok(ExpertTensor {
            #[cfg(feature = "cuda")]
            name: name.to_string(),
            data,
            hadamard,
            rows,
            cols,
            bytes_per_expert,
        })
    }

    fn hyper(
        &mut self,
        name: impl Fn(&str) -> String,
        sublayer: &str,
        streams: usize,
        hidden: usize,
    ) -> Result<HyperConnection, String> {
        Ok(HyperConnection {
            read: self.vector(&name(&format!("hc_{sublayer}_read.weight")), streams)?,
            write: self.vector(&name(&format!("hc_{sublayer}_write.weight")), streams)?,
            mix: self.values(
                &name(&format!("hc_{sublayer}_mix.weight")),
                &[streams, streams],
                &[GGML_TYPE_F16, GGML_TYPE_F32],
            )?,
            norm: self.vector(&name(&format!("{sublayer}_norm.weight")), hidden)?,
        })
    }

    fn size(&self, key: &str, range: std::ops::RangeInclusive<usize>) -> Result<usize, String> {
        let full = format!("nemochonk.{key}");
        self.g
            .metadata
            .get(&full)
            .and_then(GgufMetadataValue::as_usize)
            .filter(|v| range.contains(v))
            .ok_or_else(|| format!("invalid '{full}' (expected {range:?})"))
    }

    fn per_layer(&self, key: &str, layers: usize) -> Result<Vec<usize>, String> {
        let full = format!("nemochonk.{key}");
        let v = self.g.metadata.get(&full);
        if let Some(GgufMetadataValue::Array(a)) = v
            && a.len() == layers
            && let Some(values) = a.iter().map(GgufMetadataValue::as_usize).collect()
        {
            return Ok(values);
        }
        if let Some(n) = v.and_then(GgufMetadataValue::as_usize) {
            return Ok(vec![n; layers]);
        }
        Err(format!(
            "invalid '{full}' (expected one size or {layers} sizes)"
        ))
    }
}

fn build(
    g: &GgufFile,
    config: &ModelConfig,
    threads: Option<usize>,
) -> Result<HybridModel, String> {
    let hadamard = HadamardSpec::from_gguf(g)?;
    let mut r = Reader {
        g,
        used: HashSet::new(),
        threads,
        hadamard,
    };
    let hidden = config.hidden_size;
    let attn_dim = config.head_dim;
    let count = config.num_hidden_layers;
    let streams = r.size("hyper_connection.count", 1..=16)?;
    let kv_heads = r.per_layer("attention.head_count_kv", count)?;
    let ff = r.per_layer("feed_forward_length", count)?;
    let expert_ff = r.per_layer("expert_feed_forward_length", count)?;
    let ne = r.size("expert_count", 1..=4096)?;
    let used = r.size("expert_used_count", 1..=ne)?;
    let latent = r.size("moe_latent_size", 1..=hidden)?;
    let kernel = r.size("ssm.conv_kernel", 2..=64)?;
    let heads = r.size("ssm.group_count", 1..=256)?;
    let key_dim = r.size("ssm.state_size", 1..=1024)?;
    let v_width = r.size("ssm.inner_size", heads..=hidden)?;
    let index_dim = r.size("attention.indexer.key_length", 1..=attn_dim)?;
    let index_heads = r.size("attention.indexer.head_count", 1..=256)?;
    let index_top_k = r.size(
        "attention.indexer.top_k",
        1..=config.max_position_embeddings,
    )?;
    if !v_width.is_multiple_of(heads)
        || v_width / heads > key_dim
        || !kv_heads.contains(&1)
        || kv_heads.iter().any(|&n| n > 1)
        || ff
            .iter()
            .zip(&expert_ff)
            .any(|(&f, &e)| f > 65536 || e > 65536 || (f > 0 && e > 0))
    {
        return Err("unsupported NemoChonk head or feed-forward dimensions".into());
    }
    let meta = |key: &str| g.metadata.get(&format!("nemochonk.{key}"));
    if r.size("expert_gating_func", 2..=2)? != 2
        || meta("router_bias_space").and_then(GgufMetadataValue::as_str) != Some("score")
        || r.size("expert_shared_count", 1..=1)? != 1
        || r.size("ssm.time_step_rank", heads..=heads)? != heads
    {
        return Err("expected NemoChonk Nano sigmoid routing with bias in score space and one shared expert".into());
    }
    let eps = meta("attention.layer_norm_epsilon")
        .and_then(GgufMetadataValue::as_f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("invalid NemoChonk indexer LayerNorm epsilon")?;
    let norm = meta("expert_weights_norm")
        .and_then(GgufMetadataValue::as_bool)
        .unwrap_or(false);
    let scale = meta("expert_weights_scale")
        .and_then(GgufMetadataValue::as_f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("invalid NemoChonk expert weight scale")?;

    let embedding = r.projection("token_embd.weight", config.vocab_size, hidden)?;
    let output = r.projection("output.weight", config.vocab_size, hidden)?;
    let output_read = r.vector("hc_head_read.weight", streams)?;
    r.tensor(
        "output_norm.weight",
        &[hidden],
        &[GGML_TYPE_F32, GGML_TYPE_F16],
    )?;
    let embedding_inverse = r
        .hadamard
        .as_ref()
        .filter(|h| h.inverse.contains_key("token_embd.weight"))
        .map(|h| h.transform_for(hidden))
        .transpose()?;
    let mut attn_layers = 0;
    let mut recurrent_lens = Vec::new();
    let mut layers = Vec::with_capacity(count);
    let q_width = heads * key_dim;
    let channels = q_width + HOUSEHOLDER_STEPS * (q_width + v_width);
    let attn_width = config.num_attention_heads * attn_dim;

    for i in 0..count {
        let name = |suffix: &str| format!("blk.{i}.{suffix}");
        let attention = r.hyper(name, "attn", streams, hidden)?;
        let mixer = if kv_heads[i] == 0 {
            let slot = recurrent_lens.len();
            recurrent_lens.push((channels * (kernel - 1), q_width * (v_width / heads)));
            Mixer::Recurrent(Box::new(GatedDeltaProduct {
                q: r.projection(&name("attn_q.weight"), q_width, hidden)?,
                k: r.projection(&name("attn_k.weight"), q_width * HOUSEHOLDER_STEPS, hidden)?,
                v: r.projection(&name("attn_v.weight"), v_width * HOUSEHOLDER_STEPS, hidden)?,
                gate: r.projection(&name("attn_gate.weight"), v_width, hidden)?,
                output: r.projection(&name("attn_output.weight"), hidden, v_width)?,
                alpha: r.projection(&name("ssm_alpha.weight"), heads, hidden)?,
                beta: r.projection(&name("ssm_beta.weight"), heads * HOUSEHOLDER_STEPS, hidden)?,
                conv: r.values(
                    &name("ssm_conv1d.weight"),
                    &[kernel, channels],
                    &[GGML_TYPE_F32, GGML_TYPE_F16],
                )?,
                decay: r.vector(&name("ssm_a.weight"), heads)?,
                bias: r.vector(&name("ssm_dt.bias"), heads)?,
                norm: r.vector(&name("ssm_norm.weight"), v_width)?,
                slot,
                heads,
                key_dim,
                value_dim: v_width / heads,
                kernel,
            }))
        } else {
            let slot = attn_layers;
            attn_layers += 2;
            Mixer::Sparse(Box::new(SparseAttention {
                q: r.projection(&name("attn_q.weight"), attn_width, hidden)?,
                k: r.projection(&name("attn_k.weight"), attn_dim, hidden)?,
                v: r.projection(&name("attn_v.weight"), attn_dim, hidden)?,
                output: r.projection(&name("attn_output.weight"), hidden, attn_width)?,
                index_q: r.projection(
                    &name("indexer.attn_q_b.weight"),
                    index_dim * index_heads,
                    hidden,
                )?,
                index_k: r.projection(&name("indexer.attn_k.weight"), index_dim, hidden)?,
                index_weights: r.projection(&name("indexer.proj.weight"), index_heads, hidden)?,
                q_norm: LayerNorm {
                    weights: r.vector(&name("indexer.q_norm.weight"), hidden)?,
                    bias: r.vector(&name("indexer.q_norm.bias"), hidden)?,
                    eps,
                },
                k_norm: LayerNorm {
                    weights: r.vector(&name("indexer.k_norm.weight"), index_dim)?,
                    bias: r.vector(&name("indexer.k_norm.bias"), index_dim)?,
                    eps,
                },
                slot,
                key_dim: attn_dim,
                index_dim,
                index_top_k,
            }))
        };
        let ffn = if ff[i] > 0 {
            let hc = r.hyper(name, "ffn", streams, hidden)?;
            Some((
                hc,
                FeedForward::Dense(Box::new(Dense {
                    up: r.projection(&name("ffn_up.weight"), ff[i], hidden)?,
                    down: r.projection(&name("ffn_down.weight"), hidden, ff[i])?,
                })),
            ))
        } else if expert_ff[i] > 0 {
            let f = expert_ff[i];
            let hc = r.hyper(name, "ffn", streams, hidden)?;
            Some((
                hc,
                FeedForward::Routed(Box::new(Routed {
                    read: r.vector(&name("hc_moe_read.weight"), streams)?,
                    pre_norm: r.vector(&name("ffn_pre_exp_norm.weight"), hidden)?,
                    router: r.projection(&name("ffn_gate_inp.weight"), ne, hidden)?,
                    bias: r.vector(&name("exp_probs_b.bias"), ne)?,
                    latent_down: r.projection(&name("ffn_latent_down.weight"), latent, hidden)?,
                    latent_up: r.projection(&name("ffn_latent_up.weight"), hidden, latent)?,
                    latent_norm: r.vector(&name("ffn_routed_norm.weight"), latent)?,
                    shared: Dense {
                        up: r.projection(&name("ffn_up_shexp.weight"), f, hidden)?,
                        down: r.projection(&name("ffn_down_shexp.weight"), hidden, f)?,
                    },
                    experts: Experts {
                        up: r.experts(&name("ffn_up_exps.weight"), ne, f, latent)?,
                        down: r.experts(&name("ffn_down_exps.weight"), ne, latent, f)?,
                        threads: threads.unwrap_or(1),
                        cache: Arc::default(),
                    },
                    used,
                    norm,
                    scale,
                })),
            ))
        } else {
            None
        };
        layers.push(Layer {
            attention,
            mixer,
            ffn,
        });
    }
    if let Some(name) = g
        .tensors
        .keys()
        .filter(|name| !r.used.contains(*name))
        .min()
    {
        return Err(format!("unrecognized NemoChonk tensor '{name}'"));
    }
    if let Some(name) = r.hadamard.as_ref().and_then(|h| {
        h.weights
            .keys()
            .filter(|name| !r.used.contains(*name))
            .min()
    }) {
        return Err(format!("unknown NemoChonk Hadamard weight '{name}'"));
    }
    let weight_bytes = g
        .tensors
        .iter()
        .filter(|(name, _)| !matches!(name.as_str(), "token_embd.weight" | "output.weight"))
        .filter_map(|(_, t)| t.byte_len())
        .sum();
    Ok(HybridModel {
        layers: Vec::new(),
        embedding: embedding.cpu,
        embedding_inverse,
        output: output.cpu,
        attn_layers,
        recurrent_lens,
        mtp: None,
        vortiax: None,
        qwen3next: None,
        nemochonk: Some(Decoder {
            layers,
            streams,
            output_read,
            weight_bytes,
        }),
        udream: None,
    })
}

pub(crate) fn validate(g: &GgufFile, config: &ModelConfig) -> Result<(), String> {
    build(g, config, None).map(|_| ())
}

pub(crate) fn load(
    g: &GgufFile,
    config: &ModelConfig,
    threads: usize,
) -> Result<(HybridModel, KVCache), String> {
    let model = build(g, config, Some(threads))?;
    let cache = model.new_kv_cache(config, super::context_len(config))?;
    Ok((model, cache))
}
