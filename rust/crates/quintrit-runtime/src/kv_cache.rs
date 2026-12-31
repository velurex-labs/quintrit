//! Contiguous preallocated Key-Value (KV) cache for autoregressive transformer inference.

/// Allocates `n` zeroed `u16` values, or returns `None` if the size overflows or the allocator fails (instead of the
/// abort that `vec![0; n]` performs on a failed allocation).
fn try_zeroed_u16(n: usize) -> Option<Vec<u16>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<u16>(n).ok()?;
    // SAFETY: the layout has a non-zero size. A non-null pointer from `alloc_zeroed` with the layout of `[u16; n]`
    // points to `n` initialized (zero) values, which is exactly what `Vec::from_raw_parts` with length and capacity `n`
    // requires; the vector frees it with the same global allocator and layout.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout) as *mut u16;
        if ptr.is_null() {
            return None;
        }
        Some(Vec::from_raw_parts(ptr, n, n))
    }
}

/// Multi-layer Key-Value cache storing intermediate attention keys and values.
#[derive(Debug, Clone)]
pub struct KVCache {
    num_layers: usize,
    max_seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    layer_stride: usize,
    token_stride: usize,
    head_stride: usize,
    /// Contiguous buffer for cached Keys in FP16 format: [layers, max_seq_len, num_kv_heads, head_dim]
    k_buf: Vec<u16>,
    /// Contiguous buffer for cached Values in FP16 format: [layers, max_seq_len, num_kv_heads, head_dim]
    v_buf: Vec<u16>,
    /// Current number of stored tokens in the cache.
    current_len: usize,
    /// Number of calls to [`KVCache::reset`], so that a holder of cached positions can tell that someone else has
    /// started a new sequence in the meantime.
    reset_count: u64,
    /// Recurrent state of the linear-attention layers of a hybrid model (convolution and SSM state per layer, F32),
    /// zeroed by [`KVCache::reset`]. Empty for pure transformers.
    recurrent: Vec<f32>,
    /// `(offset, conv length, ssm length)` of every recurrent layer in `recurrent`.
    recurrent_layout: Vec<(usize, usize, usize)>,
}

impl KVCache {
    /// Preallocates contiguous Key and Value memory buffers for all layers.
    ///
    /// Panics if the size overflows or the memory cannot be reserved; use [`KVCache::try_new`] for dimensions that come
    /// from an untrusted source.
    pub fn new(num_layers: usize, max_seq_len: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        Self::try_new(num_layers, max_seq_len, num_kv_heads, head_dim).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Preallocates the cache like [`KVCache::new`], but returns an error instead of panicking or aborting when the
    /// size overflows or the allocator cannot reserve the buffers.
    ///
    /// The buffers are allocated zeroed, so the operating system commits their pages only when they are first written:
    /// a cache for a long context costs memory only for the positions that are used.
    pub fn try_new(num_layers: usize, max_seq_len: usize, num_kv_heads: usize, head_dim: usize) -> Result<Self, String> {
        let head_stride = head_dim;
        let too_large = || {
            format!("a KV cache of {num_layers} layers x {max_seq_len} positions x {num_kv_heads} heads x {head_dim} is too large")
        };
        let token_stride = num_kv_heads.checked_mul(head_stride).ok_or_else(too_large)?;
        let layer_stride = max_seq_len.checked_mul(token_stride).ok_or_else(too_large)?;
        let total_elements = num_layers.checked_mul(layer_stride).ok_or_else(too_large)?;
        let alloc_failed = || format!("{} (could not allocate {} bytes)", too_large(), total_elements.saturating_mul(2 * size_of::<u16>()));
        let k_buf = try_zeroed_u16(total_elements).ok_or_else(alloc_failed)?;
        let v_buf = try_zeroed_u16(total_elements).ok_or_else(alloc_failed)?;

        Ok(Self {
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            layer_stride,
            token_stride,
            head_stride,
            k_buf,
            v_buf,
            current_len: 0,
            reset_count: 0,
            recurrent: Vec::new(),
            recurrent_layout: Vec::new(),
        })
    }

    /// Like [`KVCache::try_new`] for the `num_layers` attention layers of a hybrid model, plus a recurrent state of
    /// `(conv, ssm)` values for every recurrent layer.
    pub fn try_new_hybrid(
        num_layers: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        recurrent: &[(usize, usize)],
    ) -> Result<Self, String> {
        let mut cache = Self::try_new(num_layers.max(1), max_seq_len, num_kv_heads, head_dim)?;
        let mut off = 0usize;
        for &(conv, ssm) in recurrent {
            cache.recurrent_layout.push((off, conv, ssm));
            off = off.checked_add(conv).and_then(|o| o.checked_add(ssm)).ok_or("recurrent state too large")?;
        }
        cache.recurrent = vec![0.0f32; off];
        Ok(cache)
    }

    /// Whether the cache holds a recurrent state: its positions can then only be extended or reset, not truncated.
    #[inline]
    pub fn has_recurrent(&self) -> bool {
        !self.recurrent_layout.is_empty()
    }

    /// Total number of `f32` elements in the recurrent state buffer across all recurrent layers.
    #[inline]
    pub fn recurrent_len(&self) -> usize {
        self.recurrent.len()
    }

    /// `(offset, conv length, ssm length)` of recurrent layer `index` within the flat recurrent buffer.
    #[inline]
    pub fn recurrent_layout_entry(&self, index: usize) -> (usize, usize, usize) {
        self.recurrent_layout[index]
    }

    /// Copies the entire recurrent state into `dst` (resizing `dst` if needed).
    pub fn save_recurrent(&self, dst: &mut Vec<f32>) {
        dst.resize(self.recurrent.len(), 0.0);
        dst.copy_from_slice(&self.recurrent);
    }

    /// Restores the entire recurrent state from `src`.
    pub fn restore_recurrent(&mut self, src: &[f32]) {
        assert_eq!(src.len(), self.recurrent.len());
        self.recurrent.copy_from_slice(src);
    }

    /// Truncates a hybrid cache back to `len` positions while restoring the exact recurrent state captured at `len`.
    pub fn truncate_hybrid(&mut self, len: usize, recurrent_snapshot: &[f32]) {
        self.restore_recurrent(recurrent_snapshot);
        self.current_len = self.current_len.min(len);
    }

    /// `(convolution state, SSM state)` of recurrent layer `index`.
    pub fn recurrent_state_mut(&mut self, index: usize) -> (&mut [f32], &mut [f32]) {
        let (off, conv, ssm) = self.recurrent_layout[index];
        let (a, b) = self.recurrent[off..off + conv + ssm].split_at_mut(conv);
        (a, b)
    }

    /// Stores the key and value vectors for a given layer at generation step `pos`.
    pub fn append(&mut self, layer: usize, pos: usize, k: &[u16], v: &[u16]) {
        assert!(layer < self.num_layers);
        assert!(pos < self.max_seq_len);
        let expected_len = self.num_kv_heads * self.head_dim;
        assert_eq!(k.len(), expected_len);
        assert_eq!(v.len(), expected_len);

        let offset = layer * self.layer_stride + pos * self.token_stride;
        self.k_buf[offset..offset + expected_len].copy_from_slice(k);
        self.v_buf[offset..offset + expected_len].copy_from_slice(v);

        if pos + 1 > self.current_len {
            self.current_len = pos + 1;
        }
    }

    /// Returns a slice to the cached Key vector for `(layer, pos, kv_head)`.
    #[inline]
    pub fn get_key(&self, layer: usize, pos: usize, kv_head: usize) -> &[u16] {
        let offset = layer * self.layer_stride + pos * self.token_stride + kv_head * self.head_stride;
        &self.k_buf[offset..offset + self.head_dim]
    }

    /// Returns a slice to the cached Value vector for `(layer, pos, kv_head)`.
    #[inline]
    pub fn get_val(&self, layer: usize, pos: usize, kv_head: usize) -> &[u16] {
        let offset = layer * self.layer_stride + pos * self.token_stride + kv_head * self.head_stride;
        &self.v_buf[offset..offset + self.head_dim]
    }

    /// Raw mutable base pointers for `(layer, pos=0, kv_head=0)` and token stride in `u16` elements.
    #[inline]
    pub(crate) fn raw_layer_kv_mut(&mut self, layer: usize) -> (*mut u16, *mut u16, usize) {
        let offset = layer * self.layer_stride;
        // SAFETY: `offset` points to the first element of `(layer, 0, 0)` inside `k_buf` and `v_buf`.
        unsafe {
            (self.k_buf.as_mut_ptr().add(offset), self.v_buf.as_mut_ptr().add(offset), self.token_stride)
        }
    }

    /// Raw base pointers for `(layer, pos=0, kv_head)` and token stride in `u16` elements.
    #[inline]
    pub(crate) fn raw_layer_kv_any(&self, layer: usize, kv_head: usize) -> (*const u16, *const u16, usize) {
        let offset = layer * self.layer_stride + kv_head * self.head_stride;
        // SAFETY: `offset` points to the first element of `(layer, 0, kv_head)` inside `k_buf` and `v_buf`.
        unsafe {
            (self.k_buf.as_ptr().add(offset), self.v_buf.as_ptr().add(offset), self.token_stride)
        }
    }

    /// Raw base pointers for `(layer, pos=0, kv_head)` and token stride in `u16` elements.
    #[cfg(all(target_arch = "riscv64", feature = "spacemit-k3"))]
    #[inline]
    pub(crate) fn raw_layer_kv(&self, layer: usize, kv_head: usize) -> (*const u16, *const u16, usize) {
        self.raw_layer_kv_any(layer, kv_head)
    }

    /// Records that position `pos` has been computed, for a runtime whose keys and values live elsewhere (the GPU decoder): the cache then
    /// only keeps the bookkeeping of the sequence length, which the engine uses to reuse the common prefix of two prompts.
    pub fn mark_position(&mut self, pos: usize) {
        assert!(pos < self.max_seq_len);
        if pos + 1 > self.current_len {
            self.current_len = pos + 1;
        }
    }

    /// Resets the active cache length to zero without deallocating backing memory buffers.
    pub fn reset(&mut self) {
        self.current_len = 0;
        self.reset_count = self.reset_count.wrapping_add(1);
        self.recurrent.fill(0.0);
    }

    /// Keeps the first `len` positions and drops the rest, so that the next token can be appended at position `len`.
    ///
    /// Unlike [`KVCache::reset`], this continues the current sequence: positions below `len` stay valid.
    ///
    /// A cache with a recurrent state cannot drop positions (the state summarizes all of them); for it a shorter `len`
    /// resets the cache instead.
    pub fn truncate(&mut self, len: usize) {
        if self.has_recurrent() && len < self.current_len {
            self.reset();
            return;
        }
        self.current_len = self.current_len.min(len);
    }

    /// Number of times [`KVCache::reset`] has been called on this cache.
    #[inline]
    pub fn reset_count(&self) -> u64 {
        self.reset_count
    }

    /// Number of active tokens currently stored in the cache.
    #[inline]
    pub fn len(&self) -> usize {
        self.current_len
    }

    /// Whether the cache is currently empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.current_len == 0
    }

    /// Maximum supported sequence length.
    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Total memory consumption of both Key and Value buffers in bytes.
    pub fn memory_bytes(&self) -> usize {
        (self.k_buf.len() + self.v_buf.len()) * size_of::<u16>() + self.recurrent.len() * size_of::<f32>()
    }
}
