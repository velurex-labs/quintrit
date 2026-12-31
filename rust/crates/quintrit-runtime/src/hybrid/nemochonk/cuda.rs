//! Device-resident NemoChonk projections and host-managed decoder state.

use super::{Execution, ExpertTensor, ProjScratch, build};
use crate::config::ModelConfig;
use crate::hybrid::{Hadamard, HostEmbedding, HybridModel};
use crate::kv_cache::KVCache;
use crate::ops::{f32_to_f16, rms_norm};
use quintrit_cuda::{
    device::{Device, DeviceBuffer, PinnedBuffer, Stream},
    hybrid::HybridKernels,
    nemotron::{BlockScaledExperts, NemotronKernels, Q8Matrix},
    q2::BlockScaledKernels,
    quant::{Q6KMatrix, QuantKernels},
};
use quintrit_format::{
    GGML_TYPE_F32, GGML_TYPE_PTQ1_0, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GgufFile,
    GgufTensorInfo, decoders::decode_ptq1_0_packed,
};
use std::collections::HashMap;
use std::sync::Arc;

enum Matrix {
    F32(DeviceBuffer<f32>),
    Q5K(DeviceBuffer<u8>),
    Q6K(Q6KMatrix),
    Q8(Q8Matrix),
}

struct Projection {
    matrix: Matrix,
    cols: usize,
    rows: usize,
}

struct DeviceWeights {
    projections: HashMap<String, Projection>,
    experts: HashMap<String, BlockScaledExperts<7>>,
    in_width: usize,
    out_width: usize,
}

pub(crate) struct Model {
    hybrid: HybridModel,
    output_norm: Vec<f32>,
    device_weights: Arc<DeviceWeights>,
}

pub(crate) struct Session {
    cache: KVCache,
    work: Work,
}

pub(super) struct Work {
    weights: Arc<DeviceWeights>,
    stream: Stream,
    quant: QuantKernels,
    block_scaled: BlockScaledKernels,
    moe: NemotronKernels,
    dense: HybridKernels,
    x: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    input: PinnedBuffer<f32>,
    output: PinnedBuffer<f32>,
    qs: DeviceBuffer<i8>,
    scales: DeviceBuffer<f32>,
    bsums: DeviceBuffer<i16>,
    chosen: DeviceBuffer<i32>,
}

fn err(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn device_projection(name: &str, ty: u32) -> bool {
    name != "token_embd.weight"
        && (matches!(ty, GGML_TYPE_Q5_K | GGML_TYPE_Q6_K | GGML_TYPE_Q8_0)
            || (ty == GGML_TYPE_F32 && name.ends_with(".ffn_gate_inp.weight")))
}

fn device_weight_bytes(name: &str, tensor: &GgufTensorInfo) -> usize {
    if tensor.tensor_type == GGML_TYPE_PTQ1_0 {
        let cols = tensor.shape[0];
        let rows = tensor.num_elements() / cols;
        rows * (quintrit_cuda::pack::row_bytes(cols) + cols / 64)
    } else if device_projection(name, tensor.tensor_type) {
        tensor.byte_len().expect("validated projection")
    } else {
        0
    }
}

impl Model {
    pub(crate) fn load(g: &GgufFile, cfg: &ModelConfig, device: &Device) -> Result<Self, String> {
        let resident: usize = g
            .tensors
            .iter()
            .map(|(name, tensor)| device_weight_bytes(name, tensor))
            .sum();
        let (free, _) = device.memory_info().map_err(err)?;
        if (resident as u64) >= free {
            return Err(format!(
                "NemoChonk needs {resident} device bytes for weights plus buffers, but only {free} bytes are free"
            ));
        }
        let hybrid = build(g, cfg, Some(1))?;
        let output_norm = g
            .get_tensor_f32_cast("output_norm.weight")
            .ok_or("missing output norm")?;
        let mut projections = HashMap::new();
        let mut experts = HashMap::new();
        let mut in_width = cfg.hidden_size;
        let mut out_width = cfg.hidden_size;
        for (name, tensor) in &g.tensors {
            if name == "token_embd.weight" || tensor.shape.len() < 2 {
                continue;
            }
            let (cols, rows) = (tensor.shape[0], tensor.shape[1]);
            let ty = tensor.tensor_type;
            if ty == GGML_TYPE_PTQ1_0 {
                let count = tensor.shape[2];
                let data = g
                    .get_tensor_data(name)
                    .ok_or_else(|| format!("missing '{name}' data"))?;
                let (packed, scales) = decode_ptq1_0_packed(data, rows * count, cols)?;
                let scales: Vec<u16> = scales.into_iter().step_by(2).map(f32_to_f16).collect();
                let matrix =
                    BlockScaledExperts::new_ptq1_0(device, &packed, &scales, count, rows, cols)
                        .map_err(|e| format!("uploading '{name}': {e}"))?;
                experts.insert(name.clone(), matrix);
            } else {
                if !device_projection(name, ty) {
                    continue;
                }
                let data = g
                    .get_tensor_data(name)
                    .ok_or_else(|| format!("missing '{name}' data"))?;
                let matrix = upload(device, data, ty, rows, cols)
                    .map_err(|e| format!("uploading '{name}': {e}"))?;
                projections.insert(name.clone(), Projection { matrix, rows, cols });
            }
            in_width = in_width.max(cols);
            out_width = out_width.max(rows);
        }
        let device_weights = Arc::new(DeviceWeights {
            projections,
            experts,
            in_width,
            out_width,
        });
        Ok(Self {
            hybrid,
            output_norm,
            device_weights,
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
        cfg: &ModelConfig,
        context: usize,
    ) -> Result<Session, String> {
        Ok(Session {
            cache: self.hybrid.new_kv_cache(cfg, context)?,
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
                "NemoChonk requires consecutive positions, got {pos} after {}",
                session.cache.len()
            ));
        }
        let mut activation = embedding.to_vec();
        let mut scratch = ProjScratch::default();
        let mut execution = Execution {
            cpu: &mut scratch,
            cuda: Some(&mut session.work),
        };
        let result = self.hybrid.nemochonk.as_ref().unwrap().execute(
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
            if let Some(result) = session.work.forward(
                "output.weight",
                &normalized,
                logits,
                self.hybrid.output.hadamard.as_ref(),
            ) {
                result?;
            } else {
                self.hybrid
                    .output
                    .forward(&normalized, logits, &mut scratch);
            }
        }
        Ok(())
    }
}

fn upload(
    device: &Device,
    data: &[u8],
    ty: u32,
    rows: usize,
    cols: usize,
) -> quintrit_cuda::Result<Matrix> {
    Ok(match ty {
        GGML_TYPE_F32 => {
            let weights: Vec<f32> = data
                .chunks_exact(4)
                .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            Matrix::F32(device.upload(&weights)?)
        }
        GGML_TYPE_Q5_K => Matrix::Q5K(device.upload(data)?),
        GGML_TYPE_Q6_K => Matrix::Q6K(Q6KMatrix::from_gguf(device, data, rows, cols)?),
        GGML_TYPE_Q8_0 => {
            let mut qs = Vec::with_capacity(rows * cols);
            let mut scales = Vec::with_capacity(rows * cols / 32);
            for b in data.chunks_exact(34) {
                scales.push(u16::from_le_bytes([b[0], b[1]]));
                qs.extend(b[2..].iter().map(|&v| v as i8));
            }
            Matrix::Q8(Q8Matrix::new(device, &qs, &scales, rows, cols)?)
        }
        _ => unreachable!("checked CUDA projection type"),
    })
}

impl Work {
    fn new(device: &Device, weights: Arc<DeviceWeights>) -> Result<Self, String> {
        let input = weights.in_width;
        let output = weights.out_width;
        Ok(Self {
            weights,
            stream: device.create_stream().map_err(err)?,
            quant: QuantKernels::new(device).map_err(err)?,
            block_scaled: BlockScaledKernels::new(device).map_err(err)?,
            moe: NemotronKernels::new(device).map_err(err)?,
            dense: HybridKernels::new(device).map_err(err)?,
            x: device.alloc_zeroed(input).map_err(err)?,
            y: device.alloc_zeroed(output).map_err(err)?,
            input: device.alloc_pinned(input).map_err(err)?,
            output: device.alloc_pinned(output).map_err(err)?,
            qs: device.alloc_zeroed(input).map_err(err)?,
            scales: device.alloc_zeroed(input.div_ceil(32)).map_err(err)?,
            bsums: device.alloc_zeroed(input.div_ceil(256) * 16).map_err(err)?,
            chosen: device.alloc_zeroed(1).map_err(err)?,
        })
    }

    pub(super) fn forward(
        &mut self,
        name: &str,
        x: &[f32],
        out: &mut [f32],
        hadamard: Option<&Hadamard>,
    ) -> Option<Result<(), String>> {
        let weights = Arc::clone(&self.weights);
        let projection = weights.projections.get(name)?;
        Some(self.project(projection, x, out, hadamard).map_err(err))
    }

    fn set_input(&mut self, x: &[f32], hadamard: Option<&Hadamard>) -> quintrit_cuda::Result<()> {
        let input = &mut self.input.as_mut_slice()[..x.len()];
        if let Some(transform) = hadamard {
            transform.apply_input(x, input);
        } else {
            input.copy_from_slice(x);
        }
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

    fn project(
        &mut self,
        p: &Projection,
        x: &[f32],
        out: &mut [f32],
        hadamard: Option<&Hadamard>,
    ) -> quintrit_cuda::Result<()> {
        self.set_input(x, hadamard)?;
        let (cols, rows) = (p.cols, p.rows);
        match &p.matrix {
            Matrix::F32(w) => {
                self.dense
                    .gemv_f32(&self.stream, w, &self.x, &self.y, 0, rows, cols)?
            }
            Matrix::Q5K(w) => {
                self.quant.q8_k_quant(
                    &self.stream,
                    &self.x,
                    &self.qs,
                    &self.bsums,
                    &self.scales,
                    cols,
                )?;
                self.quant.gemv_q5_k(
                    &self.stream,
                    w,
                    rows,
                    cols,
                    &self.qs,
                    &self.bsums,
                    &self.scales,
                    &self.y,
                )?;
            }
            Matrix::Q6K(w) => {
                self.quant.q8_k_quant(
                    &self.stream,
                    &self.x,
                    &self.qs,
                    &self.bsums,
                    &self.scales,
                    cols,
                )?;
                self.quant.gemv_q6_k(
                    &self.stream,
                    w,
                    &self.qs,
                    &self.bsums,
                    &self.scales,
                    &self.y,
                )?;
            }
            Matrix::Q8(w) => {
                self.block_scaled
                    .quantize(&self.stream, &self.x, &self.qs, &self.scales, cols)?;
                self.moe
                    .gemv_q8(&self.stream, w, &self.qs, &self.scales, &self.y)?;
            }
        }
        self.get_output(out)
    }

    pub(super) fn expert(
        &mut self,
        expert: &ExpertTensor,
        id: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let weights = Arc::clone(&self.weights);
        let w = weights
            .experts
            .get(&expert.name)
            .ok_or_else(|| format!("missing CUDA experts '{}'", expert.name))?;
        self.chosen.copy_from_host(&[id as i32]).map_err(err)?;
        self.set_input(x, expert.hadamard.as_ref()).map_err(err)?;
        self.block_scaled
            .quantize(&self.stream, &self.x, &self.qs, &self.scales, w.cols())
            .map_err(err)?;
        self.moe
            .expert_gemv(
                &self.stream,
                w,
                &self.chosen,
                1,
                &self.qs,
                w.cols(),
                &self.scales,
                w.cols() / 32,
                &self.y,
                w.rows(),
            )
            .map_err(err)?;
        self.get_output(out).map_err(err)
    }
}
