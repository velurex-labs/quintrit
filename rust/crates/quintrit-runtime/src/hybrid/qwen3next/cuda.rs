//! Device-resident Qwen3-Next (`qwen3next`) and Qwen3.5 MoE (`qwen35moe`) projections and experts
//! with host-managed DeltaNet, gated attention, and MoE routing state.
//!
//! Supported device-resident tensor types: `Q2_0`, `PTQ1_0`, `TQ1_0`, `TQ2_0` (`BlockScaledMatrix` /
//! `BlockScaledExperts`), `F16`, and `F32`. Other types (`Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`, etc.) run on
//! the host through the shared [`ProjScratch`] fallback.

use super::{load, read_hparams, Execution, ProjScratch};
use crate::config::ModelConfig;
use crate::hybrid::{HostEmbedding, HybridModel};
use crate::kv_cache::KVCache;
use crate::ops::{f32_to_f16, rms_norm};
use quintrit_cuda::{
    device::{Device, DeviceBuffer, PinnedBuffer, Stream},
    hybrid::HybridKernels,
    layer::LayerKernels,
    nemotron::{BlockScaledExperts, NemotronKernels},
    q2::{BlockScaledKernels, BlockScaledMatrix},
    QuantKernels,
};
use quintrit_format::{
    decode_ptq1_0_packed, decode_q2_0_packed, decode_tq1_0_packed, decode_tq2_0_packed, GgufFile,
    GgufTensorInfo, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_PTQ1_0, GGML_TYPE_Q2_0, GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Copy)]
enum KQuantKind {
    Q2K,
    Q3K,
    Q4K,
    Q6K,
}

impl KQuantKind {
    fn from_ggml(ty: u32) -> Option<Self> {
        match ty {
            GGML_TYPE_Q2_K => Some(Self::Q2K),
            GGML_TYPE_Q3_K => Some(Self::Q3K),
            GGML_TYPE_Q4_K => Some(Self::Q4K),
            GGML_TYPE_Q6_K => Some(Self::Q6K),
            _ => None,
        }
    }

    fn block_bytes(self) -> usize {
        match self {
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }
}

enum Matrix {
    Q2(BlockScaledMatrix),
    KQuant(KQuantKind, DeviceBuffer<u8>),
    F16(DeviceBuffer<u16>),
    F32(DeviceBuffer<f32>),
}

enum Experts {
    Q2(BlockScaledExperts<6>),
    KQuant(KQuantKind, DeviceBuffer<u8>, usize, usize), // (kind, raw, rows, cols)
}

struct Projection {
    matrix: Matrix,
    cols: usize,
    rows: usize,
}

struct DeviceWeights {
    projections: HashMap<String, Projection>,
    experts: HashMap<String, Experts>,
    in_width: usize,
    out_width: usize,
}

pub(crate) struct Model {
    hybrid: HybridModel,
    output_norm: Vec<f32>,
    output_head_name: String,
    device_weights: Arc<DeviceWeights>,
    attn_layers: usize,
    n_kv: usize,
    head_dim: usize,
    recurrent_lens: Vec<(usize, usize)>,
}

pub(crate) struct Session {
    cache: KVCache,
    work: Work,
}

pub(super) struct Work {
    weights: Arc<DeviceWeights>,
    stream: Stream,
    block_scaled: BlockScaledKernels,
    quant: QuantKernels,
    moe: NemotronKernels,
    dense: HybridKernels,
    layer: LayerKernels,
    x: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    input: PinnedBuffer<f32>,
    output: PinnedBuffer<f32>,
    qs: DeviceBuffer<i8>,
    bsums: DeviceBuffer<i16>,
    scales: DeviceBuffer<f32>,
    chosen: DeviceBuffer<i32>,
}

fn err(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn device_weight_bytes(tensor: &GgufTensorInfo) -> usize {
    if tensor.shape.len() < 2 {
        return 0;
    }
    match tensor.tensor_type {
        GGML_TYPE_Q2_0 | GGML_TYPE_PTQ1_0 | GGML_TYPE_TQ1_0 | GGML_TYPE_TQ2_0 => {
            let cols = tensor.shape[0];
            if !cols.is_multiple_of(64) {
                return 0;
            }
            let rows = tensor.num_elements() / cols;
            rows * (quintrit_cuda::pack::row_bytes(cols) + (cols / 64) * 2)
        }
        GGML_TYPE_Q2_K | GGML_TYPE_Q3_K | GGML_TYPE_Q4_K | GGML_TYPE_Q6_K => {
            let cols = tensor.shape[0];
            if !cols.is_multiple_of(256) {
                return 0;
            }
            let kind = KQuantKind::from_ggml(tensor.tensor_type).unwrap();
            (tensor.num_elements() / 256) * kind.block_bytes()
        }
        GGML_TYPE_F16 => tensor.num_elements() * 2,
        GGML_TYPE_F32 => tensor.num_elements() * 4,
        _ => 0,
    }
}

fn decode_block_scaled(
    name: &str,
    ty: u32,
    block_size: Option<usize>,
    data: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u16>), String> {
    let (packed, scales) = match ty {
        GGML_TYPE_Q2_0 => decode_q2_0_packed(data, rows, cols, block_size.unwrap_or(64)),
        GGML_TYPE_PTQ1_0 => decode_ptq1_0_packed(data, rows, cols),
        GGML_TYPE_TQ1_0 => decode_tq1_0_packed(data, rows, cols),
        GGML_TYPE_TQ2_0 => decode_tq2_0_packed(data, rows, cols),
        _ => return Err(format!("unsupported block-scaled type {ty} for '{name}'")),
    }
    .map_err(|e| format!("{name}: {e}"))?;
    let f16: Vec<u16> = scales.into_iter().map(f32_to_f16).collect();
    Ok((packed, f16))
}

impl Model {
    pub(crate) fn load(g: &GgufFile, cfg: &ModelConfig, device: &Device) -> Result<Self, String> {
        let resident: usize = g.tensors.values().map(device_weight_bytes).sum();
        let (free, _) = device.memory_info().map_err(err)?;
        if (resident as u64) >= free {
            return Err(format!(
                "Qwen3-Next/Qwen3.5-MoE needs {resident} device bytes for weights plus buffers, but only {free} bytes are free"
            ));
        }

        let hp = read_hparams(g, cfg)?;
        let (hybrid, cache_template) = load(g, cfg, 1)?;
        let output_norm = g
            .get_tensor_f32_cast("output_norm.weight")
            .ok_or("missing output_norm.weight")?;
        let output_head_name = if g.tensors.contains_key("output.weight") {
            "output.weight".to_string()
        } else {
            "token_embd.weight".to_string()
        };

        let mut projections = HashMap::new();
        let mut experts = HashMap::new();
        let mut in_width = cfg.hidden_size;
        let mut out_width = cfg.vocab_size.max(cfg.hidden_size);

        for (name, tensor) in &g.tensors {
            if tensor.shape.len() < 2 {
                continue;
            }
            let (cols, rows) = (tensor.shape[0], tensor.shape[1]);
            let ty = tensor.tensor_type;
            let is_bs = matches!(
                ty,
                GGML_TYPE_Q2_0 | GGML_TYPE_PTQ1_0 | GGML_TYPE_TQ1_0 | GGML_TYPE_TQ2_0
            ) && cols.is_multiple_of(64);
            let is_kq = KQuantKind::from_ggml(ty).filter(|_| cols.is_multiple_of(256));
            if is_bs && tensor.shape.len() == 3 {
                let count = tensor.shape[2];
                let data = g
                    .get_tensor_data(name)
                    .ok_or_else(|| format!("missing '{name}' data"))?;
                let (packed, scales) =
                    decode_block_scaled(name, ty, tensor.block_size, data, rows * count, cols)?;
                let matrix = BlockScaledExperts::new(device, &packed, &scales, count, rows, cols)
                    .map_err(|e| format!("uploading '{name}': {e}"))?;
                experts.insert(name.clone(), Experts::Q2(matrix));
                in_width = in_width.max(cols);
                out_width = out_width.max(rows);
            } else if let Some(kind) = is_kq
                && tensor.shape.len() == 3
            {
                let data = g
                    .get_tensor_data(name)
                    .ok_or_else(|| format!("missing '{name}' data"))?;
                let raw = device
                    .upload(data)
                    .map_err(|e| format!("uploading '{name}': {e}"))?;
                experts.insert(name.clone(), Experts::KQuant(kind, raw, rows, cols));
                in_width = in_width.max(cols);
                out_width = out_width.max(rows);
            } else if tensor.shape.len() == 2
                && (is_bs || is_kq.is_some() || matches!(ty, GGML_TYPE_F16 | GGML_TYPE_F32))
            {
                let data = g
                    .get_tensor_data(name)
                    .ok_or_else(|| format!("missing '{name}' data"))?;
                let matrix = match ty {
                    GGML_TYPE_Q2_0 | GGML_TYPE_PTQ1_0 | GGML_TYPE_TQ1_0 | GGML_TYPE_TQ2_0 => {
                        let (packed, scales) =
                            decode_block_scaled(name, ty, tensor.block_size, data, rows, cols)?;
                        Matrix::Q2(
                            BlockScaledMatrix::new(device, &packed, &scales, rows, cols)
                                .map_err(|e| format!("uploading '{name}': {e}"))?,
                        )
                    }
                    GGML_TYPE_Q2_K | GGML_TYPE_Q3_K | GGML_TYPE_Q4_K | GGML_TYPE_Q6_K => {
                        let kind = is_kq.unwrap();
                        Matrix::KQuant(
                            kind,
                            device
                                .upload(data)
                                .map_err(|e| format!("uploading '{name}': {e}"))?,
                        )
                    }
                    GGML_TYPE_F16 => {
                        let words: Vec<u16> = data
                            .chunks_exact(2)
                            .map(|w| u16::from_le_bytes([w[0], w[1]]))
                            .collect();
                        Matrix::F16(
                            device
                                .upload(&words)
                                .map_err(|e| format!("uploading '{name}': {e}"))?,
                        )
                    }
                    GGML_TYPE_F32 => {
                        let weights: Vec<f32> = data
                            .chunks_exact(4)
                            .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
                            .collect();
                        Matrix::F32(
                            device
                                .upload(&weights)
                                .map_err(|e| format!("uploading '{name}': {e}"))?,
                        )
                    }
                    _ => unreachable!(),
                };
                projections.insert(name.clone(), Projection { matrix, cols, rows });
                in_width = in_width.max(cols);
                out_width = out_width.max(rows);
            }
        }

        let _ = cache_template;
        let recurrent_lens = hybrid.recurrent_lens.clone();
        Ok(Self {
            hybrid,
            output_norm,
            output_head_name,
            device_weights: Arc::new(DeviceWeights {
                projections,
                experts,
                in_width,
                out_width,
            }),
            attn_layers: hp.is_recr.iter().filter(|&&r| !r).count(),
            n_kv: hp.n_kv,
            head_dim: hp.head_dim,
            recurrent_lens,
        })
    }

    pub(crate) fn embedding(&self) -> HostEmbedding {
        HostEmbedding {
            table: self.hybrid.embedding.clone(),
            inverse: self.hybrid.embedding_inverse.clone(),
        }
    }

    pub(crate) fn new_session(
        &self,
        device: &Device,
        context: usize,
    ) -> Result<Session, String> {
        let cache = KVCache::try_new_hybrid(
            self.attn_layers,
            context,
            self.n_kv,
            self.head_dim,
            &self.recurrent_lens,
        )?;
        Ok(Session {
            cache,
            work: Work::new(device, Arc::clone(&self.device_weights))?,
        })
    }

    pub(crate) fn forward(
        &self,
        session: &mut Session,
        pos: usize,
        eps: f32,
        embedding: &[f32],
        logits: Option<&mut [f32]>,
        hidden: Option<&mut [f32]>,
    ) -> Result<(), String> {
        if pos == 0 {
            session.cache.reset();
        } else if pos != session.cache.len() {
            return Err(format!(
                "Qwen3-Next requires consecutive positions, got {pos} after {}",
                session.cache.len()
            ));
        }
        let mut activation = embedding.to_vec();
        let mut scratch = ProjScratch::default();
        let mut execution = Execution {
            cpu: &mut scratch,
            cuda: Some(&mut session.work),
        };
        let decoder = self.hybrid.qwen3next.as_ref().unwrap();
        let result = decoder.execute(
            &mut activation,
            pos,
            &mut session.cache,
            eps,
            &mut execution,
            &mut |_, _| {},
        );
        if let Err(e) = result {
            session.cache.reset();
            return Err(e);
        }
        if logits.is_none() && hidden.is_none() {
            return Ok(());
        }
        let mut normalized = vec![0.0; activation.len()];
        rms_norm(&activation, &self.output_norm, eps, &mut normalized);
        if let Some(hidden) = hidden {
            hidden.copy_from_slice(&normalized);
        }
        if let Some(logits) = logits {
            if let Some(result) = session.work.forward(&self.output_head_name, &normalized, logits) {
                result?;
            } else {
                self.hybrid.output.forward(&normalized, logits, &mut scratch);
            }
        }
        Ok(())
    }
}

impl Work {
    fn new(device: &Device, weights: Arc<DeviceWeights>) -> Result<Self, String> {
        let input = weights.in_width.max(256).next_multiple_of(256);
        let output = weights.out_width.max(32);
        let stream = device.create_stream().map_err(err)?;
        let block_scaled = BlockScaledKernels::new(device).map_err(err)?;
        let quant = QuantKernels::new(device).map_err(err)?;
        let moe = NemotronKernels::new(device).map_err(err)?;
        let dense = HybridKernels::new(device).map_err(err)?;
        let layer = LayerKernels::new(device).map_err(err)?;
        Ok(Self {
            weights,
            stream,
            block_scaled,
            quant,
            moe,
            dense,
            layer,
            x: device.alloc_zeroed(input).map_err(err)?,
            y: device.alloc_zeroed(output).map_err(err)?,
            input: device.alloc_pinned(input).map_err(err)?,
            output: device.alloc_pinned(output).map_err(err)?,
            qs: device.alloc_zeroed(input).map_err(err)?,
            bsums: device.alloc_zeroed((input / 256) * 16).map_err(err)?,
            scales: device.alloc_zeroed(input / 32).map_err(err)?,
            chosen: device.alloc_zeroed(1).map_err(err)?,
        })
    }

    pub(super) fn forward(
        &mut self,
        name: &str,
        x: &[f32],
        out: &mut [f32],
    ) -> Option<Result<(), String>> {
        let weights = Arc::clone(&self.weights);
        let p = weights.projections.get(name)?;
        if x.len() != p.cols || out.len() != p.rows {
            return Some(Err(format!(
                "shape mismatch for CUDA projection '{name}': got {} -> {}, expected {} -> {}",
                x.len(),
                out.len(),
                p.cols,
                p.rows
            )));
        }
        Some(self.project(p, x, out).map_err(err))
    }

    fn set_input(&mut self, x: &[f32]) -> quintrit_cuda::Result<()> {
        self.input.as_mut_slice()[..x.len()].copy_from_slice(x);
        self.input
            .copy_to_device_async(&self.x, x.len(), &self.stream)
    }

    fn get_output(&mut self, out: &mut [f32]) -> quintrit_cuda::Result<()> {
        self.output
            .copy_from_device_async(&self.y, out.len(), &self.stream)?;
        self.stream.synchronize()?;
        out.copy_from_slice(&self.output.as_slice()[..out.len()]);
        Ok(())
    }

    fn run_kquant(
        &self,
        kind: KQuantKind,
        raw: &DeviceBuffer<u8>,
        rows: usize,
        cols: usize,
        row_offset: usize,
    ) -> quintrit_cuda::Result<()> {
        self.quant
            .q8_k_quant(&self.stream, &self.x, &self.qs, &self.bsums, &self.scales, cols)?;
        match kind {
            KQuantKind::Q2K => self.quant.gemv_q2_k(
                &self.stream,
                raw,
                rows,
                cols,
                row_offset,
                &self.qs,
                &self.bsums,
                &self.scales,
                &self.y,
            ),
            KQuantKind::Q3K => self.quant.gemv_q3_k(
                &self.stream,
                raw,
                rows,
                cols,
                row_offset,
                &self.qs,
                &self.scales,
                &self.y,
            ),
            KQuantKind::Q4K => self.quant.gemv_q4_k(
                &self.stream,
                raw,
                rows,
                cols,
                row_offset,
                &self.qs,
                &self.bsums,
                &self.scales,
                &self.y,
            ),
            KQuantKind::Q6K => self.quant.gemv_q6_k_raw(
                &self.stream,
                raw,
                rows,
                cols,
                row_offset,
                &self.qs,
                &self.bsums,
                &self.scales,
                &self.y,
            ),
        }
    }

    fn project(&mut self, p: &Projection, x: &[f32], out: &mut [f32]) -> quintrit_cuda::Result<()> {
        self.set_input(x)?;
        let (cols, rows) = (p.cols, p.rows);
        match &p.matrix {
            Matrix::Q2(w) => {
                self.block_scaled
                    .quantize(&self.stream, &self.x, &self.qs, &self.scales, cols)?;
                self.block_scaled
                    .gemv(&self.stream, w, &self.qs, &self.scales, &self.y)?;
            }
            Matrix::KQuant(kind, raw) => {
                self.run_kquant(*kind, raw, rows, cols, 0)?;
            }
            Matrix::F16(w) => {
                self.layer
                    .lm_head(&self.stream, w, &self.x, &self.y, rows, cols)?;
            }
            Matrix::F32(w) => {
                self.dense
                    .gemv_f32(&self.stream, w, &self.x, &self.y, 0, rows, cols)?;
            }
        }
        self.get_output(out)
    }

    pub(super) fn expert(
        &mut self,
        name: &str,
        rows: usize,
        id: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Option<Result<(), String>> {
        let weights = Arc::clone(&self.weights);
        let exp = weights.experts.get(name)?;
        let cols = match exp {
            Experts::Q2(w) => w.cols(),
            Experts::KQuant(_, _, _, c) => *c,
        };
        if x.len() != cols || out.len() != rows {
            return Some(Err(format!(
                "shape mismatch for CUDA expert '{name}': got {} -> {}, expected {} -> {}",
                x.len(),
                out.len(),
                cols,
                rows
            )));
        }
        Some(
            (|| {
                match exp {
                    Experts::Q2(w) => {
                        self.chosen.copy_from_host(&[id as i32]).map_err(err)?;
                        self.set_input(x).map_err(err)?;
                        self.block_scaled
                            .quantize(&self.stream, &self.x, &self.qs, &self.scales, cols)
                            .map_err(err)?;
                        self.moe
                            .expert_gemv(
                                &self.stream,
                                w,
                                &self.chosen,
                                1,
                                &self.qs,
                                cols,
                                &self.scales,
                                cols / 32,
                                &self.y,
                                rows,
                            )
                            .map_err(err)?;
                    }
                    Experts::KQuant(kind, raw, e_rows, e_cols) => {
                        self.set_input(x).map_err(err)?;
                        self.run_kquant(*kind, raw, *e_rows, *e_cols, id * *e_rows)
                            .map_err(err)?;
                    }
                }
                self.get_output(out).map_err(err)
            })(),
        )
    }
}
