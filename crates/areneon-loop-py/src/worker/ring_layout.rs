//! The byte layout of the `ring/1` and `ring/2` shared-memory objects (ADR-034 section 2; `docs/architecture/native-inference-ring.md`).
//!
//! The worker never trusts the object's header: it builds the whole static region (header and section table) from
//! its own parameters and requires the object's first `static_end` bytes to be equal to it, byte for byte. Equal bytes
//! mean equal encoder format and digest, strides, buckets, rows, offsets and size, and the layout hash is checked with
//! them. The golden image `fixtures/native-loop/ring-v1-tiny.hex` pins this builder to the Python twin
//! (`ring_layout.py`), `ring-v2-tiny.hex` the one with a feature set.
//!
//! `ring/2` is `ring/1` with one more tensor at the end, the numbers of the candidate slots (`cand_num`), for an encoder with a
//! feature set. An encoder without one has a `ring/1`, byte for byte as before; the number of strides says which.

use sha2::{Digest, Sha256};

/// The format of a ring with the eight tensors every encoder has.
pub const RING_FORMAT: u32 = 1;
/// The format of a ring that also holds `cand_num`.
pub const RING_FORMAT_FEATURES: u32 = 2;
pub const MAGIC: [u8; 8] = *b"ARNRING\0";
pub const ALIGN: u64 = 64;
pub const HEADER_SIZE: u64 = 256;
pub const SECTION_ENTRY_SIZE: u64 = 64;
pub const CONTROL_SIZE: u64 = 64;
pub const ROW_META_SIZE: u64 = 16;
pub const ROLES: u32 = 2;
pub const MAX_BUCKETS: usize = 64;
pub const MAX_HALVES: u32 = 64;
pub const N_TENSORS: usize = 8;
/// The tensors of a `ring/2`.
pub const MAX_TENSORS: usize = N_TENSORS + 1;
/// The arena's buffers in order (`RowArena::tensors`): names, whether indexed per row or per candidate, and whether the
/// buffer is `int64` (code 1, 8 bytes) or `float32` (code 2, 4 bytes).
pub const TENSOR_NAMES: [&str; MAX_TENSORS] = [
    "mon_cat",
    "mon_num",
    "field_cat",
    "field_num",
    "cand_cat",
    "cand_tok",
    "team_tok",
    "pending",
    "cand_num",
];
pub const TENSOR_PER_CANDIDATE: [bool; MAX_TENSORS] =
    [false, false, false, false, true, true, true, true, true];
pub const TENSOR_DTYPE: [u8; MAX_TENSORS] = [1, 2, 1, 2, 1, 1, 1, 2, 2];

/// The `mon_*` buffers hold `max_rows` token rows per row; only the written ones are content.
pub const MON_TENSORS: usize = 2;

// header offsets
pub const H_ENCODER_FORMAT: usize = 16;
pub const H_ENCODER_DIGEST: usize = 24;
pub const H_LAYOUT_HASH: usize = 56;
// control words
pub const G_SERVICE_STATE: u64 = 0;
pub const G_WORKER_STATE: u64 = 4;
pub const C_REQ_SEQ: u64 = 0;
pub const C_DONE_SEQ: u64 = 8;
pub const C_LIVE_ROWS: u64 = 16;
pub const C_STATUS: u64 = 20;
pub const SERVICE_READY: u32 = 1;
pub const SERVICE_STOPPED: u32 = 2;
pub const STATUS_OK: u32 = 0;

/// The ring's parameters: everything the worker knows for itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingParams {
    pub encoder_format: u32,
    pub encoder_digest: [u8; 32],
    pub halves: u32,
    /// `(max_candidates, rows)` ascending, 1 to [`MAX_BUCKETS`].
    pub buckets: Vec<(u32, u32)>,
    pub max_picks: u32,
    pub max_rows: u32,
    pub slots: u32,
    /// Values per block, in tensor order (`RowTensor::stride`): [`N_TENSORS`] or [`MAX_TENSORS`] of them.
    pub strides: Vec<u32>,
}

/// One section: a (half, role, bucket) graph's request and answer area.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub rows: u32,
    pub max_candidates: u32,
    pub control_offset: u64,
    pub meta_offset: u64,
    pub tensor_offsets: Vec<u64>,
    pub probs_offset: u64,
    /// From `meta_offset` to the end of the section, aligned.
    pub size: u64,
}

/// The layout: the offsets every block has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub static_end: u64,
    pub control_offset: u64,
    pub file_size: u64,
    pub sections: Vec<Section>,
}

/// The parameters do not describe a ring this build lays out; the message states the rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutError(pub &'static str);

#[must_use]
pub const fn align(n: u64) -> u64 {
    n.div_ceil(ALIGN) * ALIGN
}

/// Bytes of one value of tensor `t`.
#[must_use]
pub fn dtype_bytes(t: usize) -> u64 {
    match TENSOR_DTYPE.get(t) {
        Some(1) => 8,
        _ => 4,
    }
}

impl RingParams {
    #[must_use]
    pub fn n_sections(&self) -> u64 {
        u64::from(self.halves) * u64::from(ROLES) * self.buckets.len() as u64
    }

    /// The section of (half, role, bucket) in the table.
    #[must_use]
    pub fn section_index(&self, half: usize, role: usize, bucket: usize) -> usize {
        (half * ROLES as usize + role) * self.buckets.len() + bucket
    }

    /// The format of a ring of these parameters.
    #[must_use]
    pub fn format(&self) -> u32 {
        if self.strides.len() > N_TENSORS {
            RING_FORMAT_FEATURES
        } else {
            RING_FORMAT
        }
    }

    /// The offsets of every block.
    ///
    /// # Errors
    /// Parameters outside the format's limits.
    pub fn layout(&self) -> Result<Layout, LayoutError> {
        if self.strides.len() != N_TENSORS && self.strides.len() != MAX_TENSORS {
            return Err(LayoutError("a ring has eight or nine tensors"));
        }
        if self.buckets.is_empty() || self.buckets.len() > MAX_BUCKETS {
            return Err(LayoutError("a ring has 1 to 64 buckets"));
        }
        if self.halves == 0 || self.halves > MAX_HALVES {
            return Err(LayoutError("a ring has 1 to 64 half-waves"));
        }
        if self
            .buckets
            .iter()
            .any(|&(width, rows)| width == 0 || rows == 0)
        {
            return Err(LayoutError("every bucket has candidates and rows"));
        }
        let static_end = HEADER_SIZE + SECTION_ENTRY_SIZE * self.n_sections();
        let control_offset = align(static_end);
        let mut at = control_offset + CONTROL_SIZE * (1 + self.n_sections());
        let mut sections = Vec::new();
        for half in 0..self.halves {
            for role in 0..ROLES {
                for (bucket, &(width, rows)) in self.buckets.iter().enumerate() {
                    let index = (half * ROLES + role) as usize * self.buckets.len() + bucket;
                    let (rows64, width64) = (u64::from(rows), u64::from(width));
                    let meta_offset = at;
                    let mut cursor = meta_offset + align(rows64 * ROW_META_SIZE);
                    let mut tensor_offsets = vec![0; self.strides.len()];
                    for (t, slot) in tensor_offsets.iter_mut().enumerate() {
                        *slot = cursor;
                        let per = if TENSOR_PER_CANDIDATE[t] { width64 } else { 1 };
                        let values = rows64 * per * u64::from(self.strides[t]);
                        cursor += align(values * dtype_bytes(t));
                    }
                    let probs_offset = cursor;
                    let end = probs_offset + align(rows64 * width64 * 4);
                    sections.push(Section {
                        rows,
                        max_candidates: width,
                        control_offset: control_offset + CONTROL_SIZE * (1 + index as u64),
                        meta_offset,
                        tensor_offsets,
                        probs_offset,
                        size: end - meta_offset,
                    });
                    at = end;
                }
            }
        }
        Ok(Layout {
            static_end,
            control_offset,
            file_size: at,
            sections,
        })
    }

    /// The static region (header and section table) of a ring of these parameters, hash included.
    ///
    /// # Errors
    /// Parameters outside the format's limits.
    ///
    /// # Panics
    /// A header field lies outside the image: the layout and the writer disagree (a bug, not an input).
    pub fn static_image(&self) -> Result<Vec<u8>, LayoutError> {
        let layout = self.layout()?;
        let mut out =
            vec![0_u8; usize::try_from(layout.static_end).map_err(|_| LayoutError("too large"))?];
        let mut put = |at: usize, bytes: &[u8]| {
            let end = at + bytes.len();
            assert!(
                end <= out.len(),
                "a static image field lies inside the image"
            );
            out[at..end].copy_from_slice(bytes);
        };
        let word = |n: u32| n.to_le_bytes();
        put(0, &MAGIC);
        put(8, &word(self.format()));
        put(12, &word(u32::try_from(layout.static_end).unwrap_or(0)));
        put(H_ENCODER_FORMAT, &word(self.encoder_format));
        put(H_ENCODER_DIGEST, &self.encoder_digest);
        put(88, &word(self.halves));
        put(92, &word(ROLES));
        put(96, &word(u32::try_from(self.buckets.len()).unwrap_or(0)));
        put(100, &word(u32::try_from(self.n_sections()).unwrap_or(0)));
        put(104, &word(self.max_picks));
        put(108, &word(self.max_rows));
        put(112, &word(self.slots));
        put(120, &layout.file_size.to_le_bytes());
        put(128, &layout.control_offset.to_le_bytes());
        put(136, &HEADER_SIZE.to_le_bytes());
        for (t, stride) in self.strides.iter().enumerate() {
            put(144 + 4 * t, &word(*stride));
        }
        // the codes follow the strides, on the next multiple of eight
        let codes = (144 + 4 * self.strides.len()).next_multiple_of(8);
        put(codes, &TENSOR_DTYPE[..self.strides.len()]);
        for (i, s) in layout.sections.iter().enumerate() {
            let base = usize::try_from(HEADER_SIZE).unwrap_or(0) + 64 * i;
            put(base, &word(s.rows));
            put(base + 4, &word(s.max_candidates));
            put(base + 8, &s.meta_offset.to_le_bytes());
            put(base + 16, &s.tensor_offsets[0].to_le_bytes());
            put(base + 24, &s.probs_offset.to_le_bytes());
            put(base + 32, &s.size.to_le_bytes());
        }
        let hash = Sha256::digest(&out);
        if let Some(dst) = out.get_mut(H_LAYOUT_HASH..H_LAYOUT_HASH + 32) {
            dst.copy_from_slice(&hash);
        }
        Ok(out)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The golden image of `fixtures/native-loop/ring-v1-tiny.hex` (lowercase hex, 64 bytes per line).
    ///
    /// # Panics
    ///
    /// When the fixture is missing or is not valid hex.
    #[must_use]
    pub fn golden() -> Vec<u8> {
        image_of("ring-v1-tiny")
    }

    fn image_of(name: &str) -> Vec<u8> {
        let path = format!(
            "{}/../../fixtures/native-loop/{name}.hex",
            env!("CARGO_MANIFEST_DIR")
        );
        let text = std::fs::read_to_string(path).unwrap();
        let hex: String = text.split_whitespace().collect();
        (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    #[must_use]
    pub fn golden_params() -> RingParams {
        let image = golden();
        let mut digest = [0_u8; 32];
        digest.copy_from_slice(&image[H_ENCODER_DIGEST..H_ENCODER_DIGEST + 32]);
        RingParams {
            encoder_format: 1,
            encoder_digest: digest,
            halves: 2,
            buckets: vec![(2, 3), (4, 2)],
            max_picks: 2,
            max_rows: 3,
            slots: 2,
            strides: vec![6, 3, 2, 1, 2, 4, 2, 1],
        }
    }

    #[test]
    fn the_static_region_is_the_golden_images() {
        let params = golden_params();
        let image = golden();
        let layout = params.layout().unwrap();
        assert_eq!(usize::try_from(layout.file_size).unwrap(), image.len());
        assert_eq!(layout.control_offset, 768);
        assert_eq!(
            params.static_image().unwrap(),
            image[..usize::try_from(layout.static_end).unwrap()]
        );
        // spot checks against `ring-v1-tiny.json`
        let s = &layout.sections[0];
        assert_eq!(
            (s.control_offset, s.meta_offset, s.probs_offset, s.size),
            (832, 1344, 2304, 1024)
        );
        assert_eq!(
            s.tensor_offsets,
            [1408, 1600, 1664, 1728, 1792, 1920, 2112, 2240]
        );
        assert_eq!(layout.sections.len(), 8);
        assert_eq!(params.section_index(1, 1, 1), 7);
    }

    #[test]
    fn parameters_outside_the_format_are_refused() {
        let mut p = golden_params();
        p.buckets.clear();
        assert!(p.layout().is_err());
        let mut p = golden_params();
        p.buckets = vec![(1, 1); 65];
        assert!(p.static_image().is_err());
        let mut p = golden_params();
        p.halves = 0;
        assert!(p.layout().is_err());
        p.halves = 65;
        assert!(p.layout().is_err());
        let mut p = golden_params();
        p.buckets = vec![(2, 0)];
        assert!(p.layout().is_err());
    }

    #[test]
    fn a_ninth_tensor_is_a_ring_of_the_second_format_and_changes_no_earlier_block() {
        let one = golden_params();
        let mut two = golden_params();
        two.strides.push(10);
        assert_eq!((one.format(), two.format()), (1, 2));
        let (before, after) = (
            one.layout().unwrap().sections[0].clone(),
            two.layout().unwrap().sections[0].clone(),
        );
        assert_eq!(before.tensor_offsets[..], after.tensor_offsets[..8]);
        // three rows of two candidates, ten numbers each
        assert_eq!(after.tensor_offsets[8], before.probs_offset);
        assert_eq!(
            after.probs_offset,
            before.probs_offset + align(3 * 2 * 10 * 4)
        );
        let image = two.static_image().unwrap();
        assert_eq!(image[8], 2);
        assert_eq!(image[176..180], 10_u32.to_le_bytes());
        assert_eq!(image[184..193], TENSOR_DTYPE);
        let mut short = golden_params();
        short.strides.pop();
        assert!(short.layout().is_err());
    }

    /// `ring-v2-tiny` is the golden ring with ten numbers per candidate: the image the Python twin writes and reads.
    #[test]
    fn a_ring_with_the_candidates_numbers_is_the_golden_image_of_its_format() {
        let mut params = golden_params();
        params.strides.push(10);
        let image = image_of("ring-v2-tiny");
        let layout = params.layout().unwrap();
        assert_eq!(usize::try_from(layout.file_size).unwrap(), image.len());
        assert_eq!(
            params.static_image().unwrap(),
            image[..usize::try_from(layout.static_end).unwrap()]
        );
        // the numbers of the one row in it: two candidates of ten, 900 upwards
        let at = usize::try_from(layout.sections[0].tensor_offsets[8]).unwrap();
        let number =
            |i: usize| f32::from_le_bytes(image[at + 4 * i..at + 4 * i + 4].try_into().unwrap());
        let read: Vec<f32> = (0..21).map(number).collect();
        let mut want: Vec<f32> = (900_u16..920).map(f32::from).collect();
        want.push(0.0);
        assert_eq!(read, want);
    }

    #[test]
    fn a_different_parameter_changes_the_static_region() {
        let base = golden_params().static_image().unwrap();
        let mut p = golden_params();
        p.strides[3] = 2;
        assert_ne!(p.static_image().unwrap(), base);
        let mut p = golden_params();
        p.encoder_format = 2;
        assert_ne!(p.static_image().unwrap(), base);
    }
}
