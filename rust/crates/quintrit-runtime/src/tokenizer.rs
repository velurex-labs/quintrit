//! Tokenizer integration supporting HuggingFace BPE and SentencePiece (`llama`) vocabularies from GGUF metadata.

use ahash::AHashMap;
use quintrit_format::{GgufFile, GgufMetadataValue};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::path::Path;
use tokenizers::models::bpe::BPE;
use tokenizers::{AddedToken, Tokenizer};

/// GGUF token type of a normal vocabulary token (`LLAMA_TOKEN_TYPE_NORMAL`).
pub const GGUF_TOKEN_TYPE_NORMAL: i32 = 1;

/// GGUF token type of an unknown token (`LLAMA_TOKEN_TYPE_UNKNOWN`).
pub const GGUF_TOKEN_TYPE_UNKNOWN: i32 = 2;

/// GGUF token type of a control token (`tokenizer.ggml.token_type`, llama.cpp `LLAMA_TOKEN_TYPE_CONTROL`), such as
/// `<|endoftext|>`.
pub const GGUF_TOKEN_TYPE_CONTROL: i32 = 3;

/// GGUF token type of a user-defined token (`LLAMA_TOKEN_TYPE_USER_DEFINED`), such as `<think>` in the Qwen
/// vocabularies or the line feed in Falcon3's.
pub const GGUF_TOKEN_TYPE_USER_DEFINED: i32 = 4;

/// GGUF token type of an unused token slot (`LLAMA_TOKEN_TYPE_UNUSED`).
pub const GGUF_TOKEN_TYPE_UNUSED: i32 = 5;

/// GGUF token type of a byte fallback token (`LLAMA_TOKEN_TYPE_BYTE`), such as `<0x0A>`.
pub const GGUF_TOKEN_TYPE_BYTE: i32 = 6;

enum TokenizerBackend {
    Hf(Tokenizer),
    Spm(SpmTokenizer),
}

/// High-performance tokenizer wrapper providing text encoding and decoding for BPE and SentencePiece models.
pub struct QuintritTokenizer {
    backend: TokenizerBackend,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    add_eos_token: bool,
    clean_spaces: bool,
}

impl QuintritTokenizer {
    /// Loads a tokenizer from a HuggingFace `tokenizer.json` specification file.
    pub fn from_file<P: AsRef<Path>>(
        path: P,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
    ) -> Result<Self, String> {
        let tokenizer = Tokenizer::from_file(path).map_err(|e| e.to_string())?;
        Ok(Self {
            backend: TokenizerBackend::Hf(tokenizer),
            bos_token_id: bos_id,
            eos_token_id: eos_id,
            add_eos_token: false,
            clean_spaces: false,
        })
    }

    /// Constructs a tokenizer directly from GGUF metadata, dispatching on `tokenizer.ggml.model` (`"gpt2"` or `"llama"`).
    pub fn from_gguf(
        gguf: &GgufFile,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
    ) -> Result<Self, String> {
        let tokens = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
            .ok_or_else(|| "GGUF metadata missing tokenizer.ggml.tokens".to_string())?;

        let token_types: Option<Vec<i32>> = match gguf.metadata.get("tokenizer.ggml.token_type") {
            Some(GgufMetadataValue::Array(items)) => items
                .iter()
                .map(|v| match v {
                    GgufMetadataValue::Int32(t) => Some(*t),
                    other => other.as_u64().and_then(|t| i32::try_from(t).ok()),
                })
                .collect(),
            _ => None,
        };

        let model_kind = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2");
        let add_eos_token = gguf
            .metadata
            .get("tokenizer.ggml.add_eos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if gguf
            .metadata
            .get("tokenizer.ggml.add_sep_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return Err("tokenizer.ggml.add_sep_token = true is not supported".to_string());
        }
        let prepend_scheme = gguf
            .metadata
            .get("tokenizer.ggml.metaspace.prepend_scheme")
            .and_then(|v| v.as_str());
        if let Some(scheme) = prepend_scheme
            && !matches!(scheme, "first" | "always" | "never")
        {
            return Err(format!(
                "unsupported tokenizer.ggml.metaspace.prepend_scheme '{scheme}' (expected 'first', 'always', or 'never')"
            ));
        }
        let clean_spaces_override = gguf
            .metadata
            .get("tokenizer.ggml.clean_spaces")
            .and_then(|v| v.as_bool());

        match model_kind {
            "llama" => {
                let scores: Option<Vec<f32>> = match gguf.metadata.get("tokenizer.ggml.scores") {
                    Some(GgufMetadataValue::Array(items)) => items
                        .iter()
                        .map(|v| match v {
                            GgufMetadataValue::Float32(f) => Some(*f),
                            GgufMetadataValue::Float64(f) => Some(*f as f32),
                            _ => None,
                        })
                        .collect(),
                    _ => None,
                };
                // In llama.cpp, SPM defaults add_space_prefix to true and clean_spaces to false unless overridden.
                // `metaspace.prepend_scheme = "never"` disables prepending the metaspace prefix.
                let mut add_space_prefix = gguf
                    .metadata
                    .get("tokenizer.ggml.add_space_prefix")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                if prepend_scheme == Some("never") {
                    add_space_prefix = false;
                }
                let unk_id = gguf
                    .metadata
                    .get("tokenizer.ggml.unknown_token_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u32);
                let spm = SpmTokenizer::from_gguf_metadata(
                    &tokens,
                    scores.as_deref(),
                    token_types.as_deref(),
                    add_space_prefix,
                    bos_id,
                    eos_id,
                    unk_id,
                )?;
                Ok(Self {
                    backend: TokenizerBackend::Spm(spm),
                    bos_token_id: bos_id,
                    eos_token_id: eos_id,
                    add_eos_token,
                    clean_spaces: clean_spaces_override.unwrap_or(false),
                })
            }
            "gpt2" => {
                let merges = gguf
                    .metadata
                    .get("tokenizer.ggml.merges")
                    .and_then(|v| v.as_string_array());
                let pre = gguf
                    .metadata
                    .get("tokenizer.ggml.pre")
                    .and_then(|v| v.as_str());
                let mut tok = Self::build(
                    &tokens,
                    merges.as_deref(),
                    token_types.as_deref(),
                    PreTokenizerKind::from_gguf(pre)?,
                    bos_id,
                    eos_id,
                )?;
                tok.add_eos_token = add_eos_token;
                tok.clean_spaces =
                    clean_spaces_override.unwrap_or_else(|| default_bpe_clean_spaces(pre));
                Ok(tok)
            }
            other => Err(format!(
                "tokenizer model '{other}' is not supported (expected 'gpt2' or 'llama')"
            )),
        }
    }

    /// Constructs a HuggingFace BPE tokenizer directly from GGUF metadata tokens and merges.
    ///
    /// No token is treated as a special token: text such as `<|endoftext|>` is split into ordinary BPE pieces. Use
    /// [`QuintritTokenizer::from_gguf_metadata_with_types`] to give control tokens their own ids.
    pub fn from_gguf_metadata(
        tokens: &[String],
        merges: Option<&[String]>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
    ) -> Result<Self, String> {
        Self::from_gguf_metadata_with_types(tokens, merges, None, bos_id, eos_id)
    }

    /// Like [`QuintritTokenizer::from_gguf_metadata`], but also registers every control token
    /// ([`GGUF_TOKEN_TYPE_CONTROL`] in `token_types`, the `tokenizer.ggml.token_type` array) as a special token.
    ///
    /// The text of a control token is then encoded as its single id, as the reference runtime does when it parses
    /// special tokens (the Falcon3 chat template ends every assistant turn with `<|endoftext|>`, for example), and
    /// decoding skips it.
    pub fn from_gguf_metadata_with_types(
        tokens: &[String],
        merges: Option<&[String]>,
        token_types: Option<&[i32]>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
    ) -> Result<Self, String> {
        Self::build(tokens, merges, token_types, PreTokenizerKind::Gpt2, bos_id, eos_id)
    }

    /// Like [`QuintritTokenizer::from_gguf_metadata_with_types`], with the pre-tokenizer selected by
    /// `tokenizer.ggml.pre` (`pre`), as llama.cpp selects it: the text is split by the regular expressions of that type
    /// before byte-level BPE, and for the types that llama.cpp marks `ignore_merges` (the LLaMA 3 and Tekken families)
    /// a piece that is a vocabulary entry as a whole is taken as one token. `None` keeps the GPT-2 split.
    pub fn from_gguf_metadata_with_pre(
        tokens: &[String],
        merges: Option<&[String]>,
        token_types: Option<&[i32]>,
        pre: Option<&str>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
    ) -> Result<Self, String> {
        let mut tok = Self::build(tokens, merges, token_types, PreTokenizerKind::from_gguf(pre)?, bos_id, eos_id)?;
        tok.clean_spaces = default_bpe_clean_spaces(pre);
        Ok(tok)
    }

    /// Constructs a SentencePiece (`"llama"`) tokenizer directly from GGUF token, score and type arrays.
    pub fn from_spm_metadata(
        tokens: &[String],
        scores: Option<&[f32]>,
        token_types: Option<&[i32]>,
        add_space_prefix: bool,
        add_eos_token: bool,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
        unk_id: Option<u32>,
    ) -> Result<Self, String> {
        let spm = SpmTokenizer::from_gguf_metadata(
            tokens,
            scores,
            token_types,
            add_space_prefix,
            bos_id,
            eos_id,
            unk_id,
        )?;
        Ok(Self {
            backend: TokenizerBackend::Spm(spm),
            bos_token_id: bos_id,
            eos_token_id: eos_id,
            add_eos_token,
            clean_spaces: false,
        })
    }

    fn build(
        tokens: &[String],
        merges: Option<&[String]>,
        token_types: Option<&[i32]>,
        pre_kind: PreTokenizerKind,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
    ) -> Result<Self, String> {
        let mut vocab: AHashMap<String, u32> = AHashMap::with_capacity(tokens.len());
        for (i, token) in tokens.iter().enumerate() {
            let key = token.replace('\n', "Ċ").replace('\r', "č").replace('\t', "ċ");
            if key != *token {
                // A token stored with raw control characters (Falcon3's user-defined "\n") also keeps its raw text,
                // so that registering it as an added token below finds this id instead of creating a new one.
                vocab.entry(token.clone()).or_insert(i as u32);
            }
            vocab.insert(key, i as u32);
        }

        let mut parsed_merges: Vec<(String, String)> = Vec::new();
        if let Some(merges_list) = merges {
            parsed_merges.reserve(merges_list.len());
            for m in merges_list {
                let parts: Vec<&str> = m.split_whitespace().collect();
                if parts.len() == 2 {
                    parsed_merges.push((parts[0].to_string(), parts[1].to_string()));
                }
            }
        }

        let bpe_builder = BPE::builder()
            .vocab_and_merges(vocab, parsed_merges)
            .ignore_merges(pre_kind.ignore_merges());
        let bpe_model = bpe_builder.build().map_err(|e| e.to_string())?;
        let mut tokenizer = Tokenizer::new(bpe_model);

        // Configure pre-tokenizer and decoder for GPT-2/Falcon/LLaMA/Gemma BPE compatibility
        tokenizer.with_pre_tokenizer(Some(pre_kind.build()?));
        if pre_kind.uses_metaspace() {
            tokenizer.with_decoder(Some(tokenizers::decoders::metaspace::Metaspace::default()));
        } else {
            tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        }

        if let Some(types) = token_types {
            let specials: Vec<AddedToken> = tokens
                .iter()
                .zip(types)
                .filter(|(text, ty)| **ty == GGUF_TOKEN_TYPE_CONTROL && !text.is_empty())
                .map(|(text, _)| AddedToken::from(text.clone(), true))
                .collect();
            // An added token whose text is already in the vocabulary keeps that id.
            tokenizer.add_special_tokens(&specials);
            // User-defined tokens are matched as a whole as well (llama.cpp splits the text at them whether or not it
            // parses special tokens), but they decode to their text.
            let user: Vec<AddedToken> = tokens
                .iter()
                .zip(types)
                .filter(|(text, ty)| **ty == GGUF_TOKEN_TYPE_USER_DEFINED && !text.is_empty())
                .map(|(text, _)| AddedToken::from(text.clone(), false))
                .collect();
            tokenizer.add_tokens(&user);
        }

        Ok(Self {
            backend: TokenizerBackend::Hf(tokenizer),
            bos_token_id: bos_id,
            eos_token_id: eos_id,
            add_eos_token: false,
            clean_spaces: false,
        })
    }

    /// Encodes text into a vector of token IDs.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match &self.backend {
            TokenizerBackend::Hf(inner) => match inner.encode(text, false) {
                Ok(encoding) => encoding.get_ids().to_vec(),
                Err(_) => Vec::new(),
            },
            TokenizerBackend::Spm(spm) => spm.encode(text),
        }
    }

    /// Decodes a sequence of token IDs back into human-readable text.
    pub fn decode(&self, token_ids: &[u32]) -> String {
        let mut s = match &self.backend {
            TokenizerBackend::Hf(inner) => {
                let s = inner.decode(token_ids, true).unwrap_or_default();
                s.replace('Ġ', " ").replace('Ċ', "\n")
            }
            TokenizerBackend::Spm(spm) => spm.decode(token_ids),
        };
        if self.clean_spaces {
            s = clean_spaces_str(s);
        }
        s
    }

    /// Decodes a single token ID into a string fragment.
    ///
    /// A byte-level or `<0xXX>` token can hold only part of a multi-byte UTF-8 character, which comes back as U+FFFD.
    /// Use [`StreamDecoder`] to decode generated tokens one at a time.
    pub fn decode_token(&self, token_id: u32) -> String {
        let mut s = match &self.backend {
            TokenizerBackend::Hf(inner) => {
                let s = inner
                    .decode(&[token_id], true)
                    .unwrap_or_else(|_| inner.id_to_token(token_id).unwrap_or_default());
                s.replace('Ġ', " ").replace('Ċ', "\n")
            }
            TokenizerBackend::Spm(spm) => spm.decode_token(token_id),
        };
        if self.clean_spaces {
            s = clean_spaces_str(s);
        }
        s
    }

    /// Returns the raw vocabulary string for `id`, if present.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        match &self.backend {
            TokenizerBackend::Hf(inner) => inner.id_to_token(id),
            TokenizerBackend::Spm(spm) => spm.tokens.get(id as usize).cloned(),
        }
    }

    /// Returns the Beginning-of-Sequence (BOS) token ID.
    #[inline]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// Returns the End-of-Sequence (EOS) token ID.
    #[inline]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    /// Whether prompts encoded with this tokenizer should append `eos_token_id` (`tokenizer.ggml.add_eos_token`).
    #[inline]
    pub fn add_eos_token(&self) -> bool {
        self.add_eos_token
    }

    /// Whether decoding applies llama.cpp's whitespace cleanup (`tokenizer.ggml.clean_spaces`).
    #[inline]
    pub fn clean_spaces(&self) -> bool {
        self.clean_spaces
    }

    /// Total vocabulary size.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        match &self.backend {
            TokenizerBackend::Hf(inner) => inner.get_vocab_size(true),
            TokenizerBackend::Spm(spm) => spm.tokens.len(),
        }
    }

    /// Access the underlying HuggingFace tokenizer when the backend is BPE (`None` for SentencePiece).
    pub fn inner(&self) -> Option<&Tokenizer> {
        match &self.backend {
            TokenizerBackend::Hf(inner) => Some(inner),
            TokenizerBackend::Spm(_) => None,
        }
    }
}

/// SentencePiece (`tokenizer.ggml.model = "llama"`) encoder/decoder matching llama.cpp's `llm_tokenizer_spm_session`.
struct SpmTokenizer {
    tokens: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    token_to_id: AHashMap<String, u32>,
    /// `(text, id)` pairs of control and user-defined tokens scanned in order to partition raw text before BPE.
    special_tokens: Vec<(String, u32)>,
    byte_tokens: [Option<u32>; 256],
    unk_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    add_space_prefix: bool,
}

#[derive(Clone, Copy)]
struct SpmSymbol {
    prev: isize,
    next: isize,
    start: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct SpmBigram {
    left: usize,
    right: usize,
    score: f32,
    size: usize,
}

impl PartialEq for SpmBigram {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.left == other.left
    }
}

impl Eq for SpmBigram {}

impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: higher score wins; equal score breaks ties by smaller left byte/symbol index.
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl SpmTokenizer {
    fn from_gguf_metadata(
        tokens: &[String],
        scores: Option<&[f32]>,
        token_types: Option<&[i32]>,
        add_space_prefix: bool,
        bos_id: Option<u32>,
        _eos_id: Option<u32>,
        unk_id: Option<u32>,
    ) -> Result<Self, String> {
        let n = tokens.len();
        let mut token_to_id = AHashMap::with_capacity(n);
        let mut scores_vec = Vec::with_capacity(n);
        let mut types_vec = Vec::with_capacity(n);
        let mut byte_tokens = [None; 256];
        let mut special_tokens = Vec::new();
        let mut resolved_unk = unk_id;

        for (i, text) in tokens.iter().enumerate() {
            let id = i as u32;
            let score = scores.and_then(|s| s.get(i).copied()).unwrap_or(0.0);
            let ty = token_types
                .and_then(|t| t.get(i).copied())
                .unwrap_or(GGUF_TOKEN_TYPE_NORMAL);
            scores_vec.push(score);
            types_vec.push(ty);

            if ty == GGUF_TOKEN_TYPE_UNKNOWN && resolved_unk.is_none() {
                resolved_unk = Some(id);
            }
            if ty == GGUF_TOKEN_TYPE_BYTE {
                if let Some(b) = parse_spm_byte_token(text) {
                    byte_tokens[b as usize] = Some(id);
                }
            } else if (ty == GGUF_TOKEN_TYPE_CONTROL || ty == GGUF_TOKEN_TYPE_USER_DEFINED)
                && !text.is_empty()
            {
                special_tokens.push((text.clone(), id));
            }
            token_to_id.entry(text.clone()).or_insert(id);
        }

        // Fill any byte slots whose token_type array was omitted or typed as normal.
        for (i, text) in tokens.iter().enumerate() {
            if let Some(b) = parse_spm_byte_token(text) {
                byte_tokens[b as usize].get_or_insert(i as u32);
            }
        }

        // Longest special token first so longer delimiters such as `<|im_start|>` win over shorter prefixes.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Self {
            tokens: tokens.to_vec(),
            scores: scores_vec,
            token_types: types_vec,
            token_to_id,
            special_tokens,
            byte_tokens,
            unk_token_id: resolved_unk,
            bos_token_id: bos_id,
            add_space_prefix,
        })
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        enum Fragment<'a> {
            Raw(&'a str),
            Token(u32),
        }

        let mut fragments = vec![Fragment::Raw(text)];
        for (pat, id) in &self.special_tokens {
            let mut next_fragments = Vec::with_capacity(fragments.len());
            for frag in fragments {
                match frag {
                    Fragment::Token(t) => next_fragments.push(Fragment::Token(t)),
                    Fragment::Raw(mut s) => {
                        while let Some(pos) = s.find(pat.as_str()) {
                            if pos > 0 {
                                next_fragments.push(Fragment::Raw(&s[..pos]));
                            }
                            next_fragments.push(Fragment::Token(*id));
                            s = &s[pos + pat.len()..];
                        }
                        if !s.is_empty() {
                            next_fragments.push(Fragment::Raw(s));
                        }
                    }
                }
            }
            fragments = next_fragments;
        }

        let mut output = Vec::new();
        let mut is_prev_special = true;
        for frag in fragments {
            match frag {
                Fragment::Token(id) => {
                    output.push(id);
                    is_prev_special = true;
                }
                Fragment::Raw(raw) => {
                    let mut escaped = String::with_capacity(raw.len() + 4);
                    if self.add_space_prefix && is_prev_special {
                        escaped.push('\u{2581}');
                    }
                    for ch in raw.chars() {
                        if ch == ' ' {
                            escaped.push('\u{2581}');
                        } else {
                            escaped.push(ch);
                        }
                    }
                    self.tokenize_fragment(&escaped, &mut output);
                    is_prev_special = false;
                }
            }
        }
        output
    }

    fn tokenize_fragment(&self, text: &str, output: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let mut symbols: Vec<SpmSymbol> = Vec::new();
        for (idx, ch) in text.char_indices() {
            let len = ch.len_utf8();
            symbols.push(SpmSymbol {
                prev: symbols.len() as isize - 1,
                next: -1,
                start: idx,
                len,
            });
        }
        for i in 0..symbols.len().saturating_sub(1) {
            symbols[i].next = (i + 1) as isize;
        }

        let mut rev_merge: AHashMap<String, (usize, usize)> = AHashMap::new();
        let mut heap = BinaryHeap::new();

        let try_add = |left: isize,
                       right: isize,
                       symbols: &[SpmSymbol],
                       heap: &mut BinaryHeap<SpmBigram>,
                       rev_merge: &mut AHashMap<String, (usize, usize)>| {
            if left < 0 || right < 0 {
                return;
            }
            let l = left as usize;
            let r = right as usize;
            let merged_len = symbols[l].len + symbols[r].len;
            let slice = &text[symbols[l].start..symbols[l].start + merged_len];
            if let Some(&id) = self.token_to_id.get(slice) {
                heap.push(SpmBigram {
                    left: l,
                    right: r,
                    score: self.scores[id as usize],
                    size: merged_len,
                });
                rev_merge.insert(slice.to_string(), (l, r));
            }
        };

        for i in 1..symbols.len() {
            try_add((i - 1) as isize, i as isize, &symbols, &mut heap, &mut rev_merge);
        }

        while let Some(bigram) = heap.pop() {
            let l = bigram.left;
            let r = bigram.right;
            if symbols[l].len == 0 || symbols[r].len == 0 || symbols[l].len + symbols[r].len != bigram.size {
                continue;
            }
            symbols[l].len += symbols[r].len;
            symbols[r].len = 0;
            let next = symbols[r].next;
            symbols[l].next = next;
            if next >= 0 {
                symbols[next as usize].prev = l as isize;
            }
            try_add(symbols[l].prev, l as isize, &symbols, &mut heap, &mut rev_merge);
            try_add(l as isize, symbols[l].next, &symbols, &mut heap, &mut rev_merge);
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let mut stack = vec![cur as usize];
            while let Some(sym_idx) = stack.pop() {
                let sym = symbols[sym_idx];
                let slice = &text[sym.start..sym.start + sym.len];
                if let Some(&id) = self.token_to_id.get(slice) {
                    output.push(id);
                } else if let Some(&(l, r)) = rev_merge.get(slice) {
                    stack.push(r);
                    stack.push(l);
                } else {
                    for &b in slice.as_bytes() {
                        if let Some(bid) = self.byte_tokens[b as usize].or(self.unk_token_id) {
                            output.push(bid);
                        }
                    }
                }
            }
            cur = symbols[cur as usize].next;
        }
    }

    fn decode_bytes(&self, token_ids: &[u32], skip_special: bool) -> (Vec<u8>, bool) {
        let mut out = Vec::new();
        let mut saw_bos = false;
        for (idx, &id) in token_ids.iter().enumerate() {
            let Some(text) = self.tokens.get(id as usize) else {
                continue;
            };
            let ty = self.token_types.get(id as usize).copied().unwrap_or(GGUF_TOKEN_TYPE_NORMAL);
            if idx == 0 && self.bos_token_id == Some(id) {
                saw_bos = true;
            }
            if skip_special && matches!(ty, GGUF_TOKEN_TYPE_CONTROL | GGUF_TOKEN_TYPE_UNKNOWN | GGUF_TOKEN_TYPE_UNUSED) {
                continue;
            }
            if ty == GGUF_TOKEN_TYPE_BYTE {
                if let Some(b) = parse_spm_byte_token(text) {
                    out.push(b);
                    continue;
                }
            } else if ty == GGUF_TOKEN_TYPE_USER_DEFINED || ty == GGUF_TOKEN_TYPE_CONTROL {
                out.extend_from_slice(text.as_bytes());
                continue;
            } else if let Some(b) = parse_spm_byte_token(text) {
                out.push(b);
                continue;
            }
            for ch in text.chars() {
                if ch == '\u{2581}' {
                    out.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        (out, saw_bos)
    }

    fn decode(&self, token_ids: &[u32]) -> String {
        let (bytes, saw_bos) = self.decode_bytes(token_ids, true);
        let mut s = String::from_utf8_lossy(&bytes).into_owned();
        if self.add_space_prefix && !saw_bos && s.starts_with(' ') {
            s.remove(0);
        }
        s
    }

    fn decode_token(&self, token_id: u32) -> String {
        let (bytes, _) = self.decode_bytes(&[token_id], true);
        if bytes.is_empty()
            && self
                .tokens
                .get(token_id as usize)
                .is_none()
        {
            return String::new();
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn parse_spm_byte_token(text: &str) -> Option<u8> {
    let bytes = text.as_bytes();
    if bytes.len() == 6 && bytes.starts_with(b"<0x") && bytes[5] == b'>' {
        u8::from_str_radix(&text[3..5], 16).ok()
    } else {
        None
    }
}

/// Pre-tokenizer families, keyed by the GGUF metadata `tokenizer.ggml.pre` like llama.cpp's `llama_vocab::load`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerKind {
    /// GPT-2 byte-level split (also used when the key is absent and the caller does not ask for llama.cpp's default).
    Gpt2,
    /// llama.cpp's `default` type (the key is `default` or absent): four regular expressions applied in sequence.
    Default,
    /// LLaMA 3 split (`llama3`, `llama-bpe`, `falcon3`, ...), with `ignore_merges`.
    Llama3,
    /// Qwen2 split (`qwen2`): like LLaMA 3, but digits one by one.
    Qwen2,
    /// Qwen3.5 split (`qwen35`): like Qwen2, letters include combining marks.
    Qwen35,
    /// Tekken split (`tekken`, `pixtral`), with `ignore_merges`.
    Tekken,
    /// Tekken with right-aligned groups of up to three numeric characters.
    TekkenNum3,
    /// GPT-4o (`gpt-4o`) split.
    Gpt4o,
    /// SmolLM / StarCoder / Command-R / EXAONE split (`smollm`, `starcoder`, `refact`, `command-r`, ...).
    SmolLm,
    /// DeepSeek LLM split (`deepseek-llm`).
    DeepSeekLlm,
    /// DeepSeek Coder split (`deepseek-coder`).
    DeepSeekCoder,
    /// DeepSeek v3 split (`deepseek-v3`, `hunyuan-dense`, `joyai-llm`).
    DeepSeek3,
    /// Original Falcon (`falcon`) split.
    Falcon,
    /// Falcon-E (`falcon_e`, not known to llama.cpp): the Hugging Face tokenizer of the model, a contiguous
    /// punctuation split, the Tekken expression and a split of every digit.
    FalconE,
    /// Gemma / Gemma 4 SPM-style BPE split (`gemma`, `gemma4`, `granite-embed-multi-311m`).
    Gemma4,
}

const GPT2_REGEX: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const LLAMA3_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
macro_rules! tekken_regex {
    ($numbers:literal) => {
        concat!(r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*", "|", $numbers, "|", r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    };
}
const TEKKEN_REGEX: &str = tekken_regex!(r"\p{N}");
const TEKKEN_NUM3_REGEX: &str = tekken_regex!(r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}");
const GPT4O_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// llama.cpp's `default` type: these expressions split the text one after the other.
const DEFAULT_REGEXES: [&str; 4] = [
    r"[\p{P}\$\+<=>\^~\|]+",
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
    r"\p{N}+",
    r"[0-9][0-9][0-9]",
];
const SMOLLM_REGEXES: [&str; 2] = [
    r"\p{N}",
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
];
const DEEPSEEK_LLM_REGEXES: [&str; 6] = [
    "[\r\n]",
    r"\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
    r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
    r"\s+$",
    "[一-龥ࠀ-一가-퟿]+",
    r"\p{N}+",
];
const DEEPSEEK_CODER_REGEXES: [&str; 5] = [
    "[\r\n]",
    r"\s?\p{L}+",
    r"\s?\p{P}+",
    "[一-龥ࠀ-一가-퟿]+",
    r"\p{N}",
];
const DEEPSEEK3_REGEXES: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];
const FALCON_REGEXES: [&str; 3] = [
    r"[\p{P}\$\+<=>\^~\|`]+",
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
    r"[0-9][0-9][0-9]",
];

impl PreTokenizerKind {
    /// Maps `tokenizer.ggml.pre` to a kind. `None` (key absent) is llama.cpp's `default`; an unknown name is an error,
    /// as in llama.cpp.
    pub fn from_gguf(pre: Option<&str>) -> Result<Self, String> {
        Ok(match pre {
            None | Some("default") => Self::Default,
            Some("llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0" | "jina-v5-nano" | "lfm2") => {
                Self::Llama3
            }
            Some("qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "stablelm2" | "hunyuan" | "solar-open") => {
                Self::Qwen2
            }
            Some("qwen35") => Self::Qwen35,
            Some("tekken" | "pixtral") => Self::Tekken,
            Some("tekken-num3") => Self::TekkenNum3,
            Some("gpt-4o" | "gpt4o") => Self::Gpt4o,
            Some(
                "smollm"
                | "starcoder"
                | "refact"
                | "command-r"
                | "codeshell"
                | "exaone"
                | "minerva-7b"
                | "mellum2",
            ) => Self::SmolLm,
            Some("deepseek-llm") => Self::DeepSeekLlm,
            Some("deepseek-coder") => Self::DeepSeekCoder,
            Some("deepseek-v3" | "hunyuan-dense" | "joyai-llm") => Self::DeepSeek3,
            Some("falcon") => Self::Falcon,
            Some("falcon_e") => Self::FalconE,
            Some("gemma" | "gemma4" | "granite-embed-multi-311m") => Self::Gemma4,
            Some(
                "gpt-2"
                | "phi-2"
                | "gpt2"
                | "mpt"
                | "olmo"
                | "jais"
                | "trillion"
                | "granite-docling"
                | "jina-es"
                | "jina-de"
                | "gigachat"
                | "jina-v2-es"
                | "jina-v2-de"
                | "a.x-4.0"
                | "mellum"
                | "exaone4"
                | "modern-bert"
                | "jina-v1-en"
                | "jina-v2-code"
                | "roberta-bpe",
            ) => Self::Gpt2,
            Some(other) => return Err(format!("unknown pre-tokenizer type '{other}' (tokenizer.ggml.pre)")),
        })
    }

    /// Whether a piece that is in the vocabulary as a whole skips the merges (llama.cpp `ignore_merges`).
    pub fn ignore_merges(self) -> bool {
        matches!(self, Self::Llama3 | Self::Tekken | Self::TekkenNum3)
    }

    fn uses_metaspace(self) -> bool {
        matches!(self, Self::Gemma4)
    }

    fn build(self) -> Result<tokenizers::PreTokenizerWrapper, String> {
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::pre_tokenizers::metaspace::Metaspace;
        use tokenizers::pre_tokenizers::punctuation::Punctuation;
        use tokenizers::pre_tokenizers::sequence::Sequence;
        use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
        use tokenizers::{PreTokenizerWrapper, SplitDelimiterBehavior};
        let split = |re: &str| -> Result<PreTokenizerWrapper, String> {
            Ok(Split::new(SplitPattern::Regex(re.to_string()), SplitDelimiterBehavior::Isolated, false)
                .map_err(|e| e.to_string())?
                .into())
        };
        let bytes: PreTokenizerWrapper = ByteLevel::default().add_prefix_space(false).use_regex(false).into();
        let seq = |mut parts: Vec<PreTokenizerWrapper>| -> PreTokenizerWrapper {
            parts.push(ByteLevel::default().add_prefix_space(false).use_regex(false).into());
            Sequence::new(parts).into()
        };
        Ok(match self {
            Self::Gpt2 => seq(vec![split(GPT2_REGEX)?]),
            Self::Default => seq(DEFAULT_REGEXES.iter().map(|re| split(re)).collect::<Result<_, _>>()?),
            Self::Llama3 => seq(vec![split(LLAMA3_REGEX)?]),
            Self::Qwen2 => seq(vec![split(QWEN2_REGEX)?]),
            Self::Qwen35 => seq(vec![split(QWEN35_REGEX)?]),
            Self::Tekken => seq(vec![split(TEKKEN_REGEX)?]),
            Self::TekkenNum3 => seq(vec![split(TEKKEN_NUM3_REGEX)?]),
            Self::Gpt4o => seq(vec![split(GPT4O_REGEX)?]),
            Self::SmolLm => seq(SMOLLM_REGEXES.iter().map(|re| split(re)).collect::<Result<_, _>>()?),
            Self::DeepSeekLlm => seq(DEEPSEEK_LLM_REGEXES.iter().map(|re| split(re)).collect::<Result<_, _>>()?),
            Self::DeepSeekCoder => seq(DEEPSEEK_CODER_REGEXES.iter().map(|re| split(re)).collect::<Result<_, _>>()?),
            Self::DeepSeek3 => seq(DEEPSEEK3_REGEXES.iter().map(|re| split(re)).collect::<Result<_, _>>()?),
            Self::Falcon => seq(FALCON_REGEXES.iter().map(|re| split(re)).collect::<Result<_, _>>()?),
            Self::FalconE => Sequence::new(vec![
                Punctuation::new(SplitDelimiterBehavior::Contiguous).into(),
                split(TEKKEN_REGEX)?,
                bytes,
                split("[0-9]")?,
            ])
            .into(),
            Self::Gemma4 => Sequence::new(vec![
                split(r"[^\n]+|[\n]+")?,
                Metaspace::default().into(),
            ])
            .into(),
        })
    }
}

/// Default value of `clean_spaces` for BPE (`"gpt2"`) vocabularies, matching `llama_vocab::impl::load` in llama.cpp.
fn default_bpe_clean_spaces(pre: Option<&str>) -> bool {
    !matches!(
        pre,
        Some(
            "flint"
                | "minicpm5"
                | "lfm2"
                | "deepseek-llm"
                | "deepseek-coder"
                | "deepseek-v3"
                | "spark2_5"
                | "youtu"
                | "gemma4"
                | "granite-embed-multi-311m"
                | "sarvam-moe"
                | "command-r"
                | "qwen2"
                | "deepseek-r1-qwen"
                | "kormo"
                | "f2llmv2"
                | "qwen35"
                | "dbrx"
                | "poro-chat"
                | "chatglm-bpe"
                | "glm4"
                | "glm5"
                | "viking"
                | "tekken"
                | "pixtral"
                | "tekken-num3"
                | "smollm"
                | "exaone4"
                | "chameleon"
                | "gpt-4o"
                | "llama4"
                | "kanana2"
                | "talkie"
                | "inkling2"
                | "granite-embed-multi-97m"
                | "tiny_aya"
                | "cohere2moe"
                | "superbpe"
                | "trillion"
                | "granite-docling"
                | "bailingmoe"
                | "bailingmoe2"
                | "llada-moe"
                | "seed-coder"
                | "hunyuan"
                | "hunyuan-dense"
                | "hy_v4"
                | "joyai-llm"
                | "kimi-k2"
                | "ufakzeka"
                | "grok-2"
                | "afmoe"
                | "laguna"
                | "minimax-m2"
                | "solar-open"
                | "mellum2"
                | "k2-horizon"
                | "zonos3"
        )
    )
}

/// Applies the three `clean_spaces` passes of llama.cpp's `llama_vocab::impl::detokenize` byte-for-byte.
fn clean_spaces_bytes(text: &mut Vec<u8>) {
    // First pass: remove space before `?`, `!`, `.`, `,`.
    let total1 = text.len();
    let mut total = usize::from(total1 != 0);
    for i in 1..total1 {
        let x = text[i];
        if text[i - 1] == b' ' && matches!(x, b'?' | b'!' | b'.' | b',') {
            total -= 1;
        }
        text[total] = x;
        total += 1;
    }

    // Second pass: strip spaces around a single apostrophe (`" ' "`).
    // Writing `\0` at `text[i + 1]` matches llama.cpp so chained `" ' ' "` only strips the first pair.
    let total2 = total;
    total = usize::from(total2 != 0);
    let mut i = 1;
    while i < total2 {
        let x = text[i];
        if x == b'\'' && i + 1 < total2 && text[i - 1] == b' ' && text[i + 1] == b' ' {
            total -= 1;
            i += 1;
            text[i] = 0;
        }
        text[total] = x;
        total += 1;
        i += 1;
    }

    // Third pass: strip space before selected apostrophe contractions (`" 's"`, `" 'm"`, `" 're"`, `" 've"`).
    // `'t`, `'d` and `'ll` are intentionally commented out in llama.cpp.
    let total3 = total;
    total = usize::from(total3 != 0);
    for i in 1..total3 {
        let x = text[i];
        if text[i - 1] == b' ' && x == b'\'' && i + 1 < total3 {
            let x1 = text[i + 1];
            if matches!(x1, b's' | b'm') {
                total -= 1;
            } else if i + 2 < total3 {
                let x2 = text[i + 2];
                if (x1 == b'r' && x2 == b'e') || (x1 == b'v' && x2 == b'e') {
                    total -= 1;
                }
            }
        }
        text[total] = x;
        total += 1;
    }

    text.truncate(total);
}

fn clean_spaces_str(s: String) -> String {
    let mut bytes = s.into_bytes();
    clean_spaces_bytes(&mut bytes);
    // Only ASCII bytes are removed or replaced; valid UTF-8 stays valid UTF-8.
    String::from_utf8(bytes).expect("clean_spaces preserves UTF-8")
}

/// Number of trailing ASCII bytes in `s` that subsequent text could still alter under `clean_spaces`.
fn clean_spaces_holdback(s: &str) -> usize {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len >= 3 && bytes[len - 3] == b' ' && bytes[len - 2] == b'\'' && matches!(bytes[len - 1], b'r' | b'v') {
        3
    } else if len >= 2 && bytes[len - 2] == b' ' && bytes[len - 1] == b'\'' {
        2
    } else if len >= 1 && bytes[len - 1] == b' ' {
        1
    } else {
        0
    }
}

/// Turns a stream of token ids into text without breaking multi-byte UTF-8 characters.
///
/// A byte-level BPE token can end in the middle of a character (`ü` is the two tokens `0xC3` and `0xBC` in the Falcon3
/// vocabulary); decoding such a token alone gives a replacement character. This follows the usual streaming scheme (as
/// in Hugging Face `TextStreamer`): the pending tokens are decoded together with a few already emitted ones, and text
/// that ends in an incomplete character is held back until a later token completes it.
#[derive(Debug, Clone, Default)]
pub struct StreamDecoder {
    ids: Vec<u32>,
    /// Start of the window that is re-decoded for context.
    prefix: usize,
    /// End of the already emitted part of the window.
    read: usize,
    /// Byte offset already emitted when `clean_spaces` is enabled.
    clean_emitted: usize,
}

impl StreamDecoder {
    /// Creates an empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a token and returns the newly completed text (empty while a character is still incomplete).
    pub fn push(&mut self, tokenizer: &QuintritTokenizer, id: u32) -> String {
        self.ids.push(id);
        if tokenizer.clean_spaces() {
            let full = tokenizer.decode(&self.ids);
            if full.ends_with('\u{FFFD}') {
                return String::new();
            }
            let safe_len = full.len().saturating_sub(clean_spaces_holdback(&full));
            if safe_len > self.clean_emitted {
                if let Some(piece) = full.get(self.clean_emitted..safe_len) {
                    self.clean_emitted = safe_len;
                    return piece.to_string();
                }
            }
            return String::new();
        }
        let prefix_text = tokenizer.decode(&self.ids[self.prefix..self.read]);
        let new_text = tokenizer.decode(&self.ids[self.prefix..]);
        if new_text.len() > prefix_text.len() && !new_text.ends_with('\u{FFFD}') {
            let piece = new_text.get(prefix_text.len()..).unwrap_or("").to_string();
            self.prefix = self.read;
            self.read = self.ids.len();
            piece
        } else {
            String::new()
        }
    }

    /// Returns the text held back at the end of the sequence (an incomplete character is decoded lossily).
    pub fn finish(&mut self, tokenizer: &QuintritTokenizer) -> String {
        if tokenizer.clean_spaces() {
            let full = tokenizer.decode(&self.ids);
            let piece = full.get(self.clean_emitted..).unwrap_or("").to_string();
            self.clean_emitted = full.len();
            return piece;
        }
        let prefix_text = tokenizer.decode(&self.ids[self.prefix..self.read]);
        let new_text = tokenizer.decode(&self.ids[self.prefix..]);
        self.prefix = self.ids.len();
        self.read = self.ids.len();
        new_text.get(prefix_text.len()..).unwrap_or("").to_string()
    }

    /// All token ids pushed so far.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tekken_num3_aligns_numeric_groups_from_the_right() {
        use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

        let kind = PreTokenizerKind::from_gguf(Some("tekken-num3")).unwrap();
        let mut input = PreTokenizedString::from("1234567");
        kind.build().unwrap().pre_tokenize(&mut input).unwrap();
        let pieces: Vec<_> = input.get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter().map(|(piece, _, _)| piece).collect();
        assert_eq!(pieces, ["1", "234", "567"]);
        assert!(kind.ignore_merges());
    }

    #[test]
    fn clean_spaces_matches_llama_cpp() {
        let cases = [
            ("", ""),
            ("a", "a"),
            ("hello , world ! how ? ok .", "hello, world! how? ok."),
            ("don ' t", "don't"),
            ("a ' ' b", "a'' b"),
            ("it 's fine , I 'm you 're we 've", "it's fine, I'm you're we've"),
            ("don 't I 'd we 'll", "don 't I 'd we 'll"),
            ("český , svět !", "český, svět!"),
        ];
        for (input, expected) in cases {
            assert_eq!(clean_spaces_str(input.to_string()), expected, "input={input:?}");
        }
    }

    #[test]
    fn default_bpe_clean_spaces_matches_llama_cpp() {
        assert!(default_bpe_clean_spaces(None));
        assert!(default_bpe_clean_spaces(Some("default")));
        assert!(default_bpe_clean_spaces(Some("llama3")));
        assert!(default_bpe_clean_spaces(Some("falcon3")));
        assert!(default_bpe_clean_spaces(Some("gpt-2")));
        assert!(default_bpe_clean_spaces(Some("starcoder")));
        assert!(default_bpe_clean_spaces(Some("stablelm2")));

        assert!(!default_bpe_clean_spaces(Some("lfm2")));
        assert!(!default_bpe_clean_spaces(Some("qwen2")));
        assert!(!default_bpe_clean_spaces(Some("qwen35")));
        assert!(!default_bpe_clean_spaces(Some("tekken")));
        assert!(!default_bpe_clean_spaces(Some("gemma4")));
        assert!(!default_bpe_clean_spaces(Some("smollm")));
        assert!(!default_bpe_clean_spaces(Some("command-r")));
        assert!(!default_bpe_clean_spaces(Some("deepseek-v3")));
        assert!(!default_bpe_clean_spaces(Some("trillion")));
        assert!(!default_bpe_clean_spaces(Some("exaone4")));
    }

    #[test]
    fn stream_decoder_with_clean_spaces() {
        let tokens = [
            "hello".to_string(),
            "Ġ".to_string(),
            ",".to_string(),
            "Ġworld".to_string(),
            "Ġ'".to_string(),
            "s".to_string(),
            "Ġ'".to_string(),
            "re".to_string(),
            "Ġ!".to_string(),
        ];
        let mut tok = QuintritTokenizer::from_gguf_metadata_with_pre(
            &tokens,
            None,
            None,
            Some("falcon3"),
            None,
            None,
        )
        .unwrap();
        tok.clean_spaces = true;
        let ids: Vec<u32> = (0..tokens.len() as u32).collect();
        let expected = tok.decode(&ids);
        let mut dec = StreamDecoder::new();
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&dec.push(&tok, id));
        }
        streamed.push_str(&dec.finish(&tok));
        assert_eq!(streamed, expected);
    }
}
