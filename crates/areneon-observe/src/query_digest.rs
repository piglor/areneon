//! The whole-query digest of an unpadded `EncodedQuery` (ADR-033 section 5.4, ADR-032 section 5.4 item 4); the twin of
//! `ml/areneon_ml/model/query_digest.py`, held equal by `fixtures/native-observation/encoder-view/digest-vectors.json`.
//!
//! SHA-256 over the tensors in name order. Each contributes, every integer little endian: the length (`u32`) and bytes
//! of its name, the length and bytes of its dtype name (`int64` or `float32`), the number of dimensions (`u32`) and each
//! dimension (`u64`), the byte count (`u64`) and the raw little-endian bytes. A `float32` is its exact bit pattern
//! (`-0.0` differs from `0.0`). A NaN is a typed refusal: the encoder gives none.
//!
//! This digest sits beside the per-tensor SHA-256 of the encoder gate (`encoder_driver`), which it does not replace.

use std::fmt;

use sha2::{Digest, Sha256};

use crate::corpus::hex;

/// The values of one tensor, row major.
#[derive(Clone, Copy, Debug)]
pub enum Data<'a> {
    I64(&'a [i64]),
    F32(&'a [f32]),
}

/// One tensor of a query: its name, shape and values.
#[derive(Clone, Copy, Debug)]
pub struct Tensor<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
    pub data: Data<'a>,
}

/// Why a query has no digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DigestError {
    /// A `float32` value is a NaN.
    NotANumber(String),
    /// The values do not fill the shape, or a size does not fit its field.
    Shape(String),
}

impl fmt::Display for DigestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DigestError::NotANumber(name) => write!(f, "tensor '{name}' holds a NaN"),
            DigestError::Shape(name) => write!(f, "tensor '{name}' does not fill its shape"),
        }
    }
}

impl std::error::Error for DigestError {}

fn put_text(hash: &mut Sha256, name: &str, text: &str) -> Result<(), DigestError> {
    let len = u32::try_from(text.len()).map_err(|_| DigestError::Shape(name.to_owned()))?;
    hash.update(len.to_le_bytes());
    hash.update(text.as_bytes());
    Ok(())
}

/// The digest (lowercase hex) of `tensors` in name order.
///
/// # Errors
/// [`DigestError::NotANumber`] for a NaN in a `float32` tensor; [`DigestError::Shape`] when the values do not fill the
/// shape.
pub fn query_digest(tensors: &[Tensor<'_>]) -> Result<String, DigestError> {
    let mut order: Vec<&Tensor<'_>> = tensors.iter().collect();
    order.sort_by_key(|tensor| tensor.name);
    let mut hash = Sha256::new();
    for tensor in order {
        let name = tensor.name;
        let bad = || DigestError::Shape(name.to_owned());
        let (dtype, count, width) = match tensor.data {
            Data::I64(values) => ("int64", values.len(), 8_usize),
            Data::F32(values) => ("float32", values.len(), 4_usize),
        };
        let cells = tensor
            .shape
            .iter()
            .try_fold(1_usize, |all, dim| all.checked_mul(*dim));
        if cells != Some(count) {
            return Err(bad());
        }
        if let Data::F32(values) = tensor.data
            && values.iter().any(|v| v.is_nan())
        {
            return Err(DigestError::NotANumber(name.to_owned()));
        }
        put_text(&mut hash, name, name)?;
        put_text(&mut hash, name, dtype)?;
        let dims = u32::try_from(tensor.shape.len()).map_err(|_| bad())?;
        hash.update(dims.to_le_bytes());
        for dim in tensor.shape {
            hash.update(u64::try_from(*dim).map_err(|_| bad())?.to_le_bytes());
        }
        let bytes = count.checked_mul(width).ok_or_else(bad)?;
        hash.update(u64::try_from(bytes).map_err(|_| bad())?.to_le_bytes());
        match tensor.data {
            Data::I64(values) => {
                for value in values {
                    hash.update(value.to_le_bytes());
                }
            }
            Data::F32(values) => {
                for value in values {
                    hash.update(value.to_le_bytes());
                }
            }
        }
    }
    Ok(hex(&hash.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floats(name: &str, values: &[f32]) -> String {
        let shape = [values.len()];
        query_digest(&[Tensor {
            name,
            shape: &shape,
            data: Data::F32(values),
        }])
        .unwrap()
    }

    #[test]
    fn the_name_order_is_the_digest_order() {
        let a = [1_i64, 2, 3];
        let b = [1.5_f32, -2.0];
        let (sa, sb) = ([3_usize], [2_usize]);
        let ta = Tensor {
            name: "a",
            shape: &sa,
            data: Data::I64(&a),
        };
        let tb = Tensor {
            name: "b",
            shape: &sb,
            data: Data::F32(&b),
        };
        assert_eq!(
            query_digest(&[tb, ta]).unwrap(),
            query_digest(&[ta, tb]).unwrap()
        );
    }

    #[test]
    fn a_planted_nan_is_a_typed_refusal() {
        for pattern in [0x7FC0_0000_u32, 0xFFC0_0000, 0x7FC0_0001, 0x7F80_0001] {
            let nan = f32::from_bits(pattern);
            let shape = [2_usize];
            let values = [1.0, nan];
            let found = query_digest(&[Tensor {
                name: "x",
                shape: &shape,
                data: Data::F32(&values),
            }]);
            let error = found.unwrap_err();
            assert_eq!(error, DigestError::NotANumber("x".to_owned()));
            assert_eq!(error.to_string(), "tensor 'x' holds a NaN");
        }
    }

    #[test]
    fn a_signed_zero_and_one_ulp_change_the_digest() {
        assert_ne!(floats("x", &[0.0]), floats("x", &[-0.0]));
        let one = f32::from_bits(0x3F80_0000);
        let next = f32::from_bits(0x3F80_0001);
        assert_ne!(floats("x", &[one, 2.0]), floats("x", &[next, 2.0]));
        assert_eq!(floats("x", &[one, 2.0]), floats("x", &[one, 2.0]));
    }

    #[test]
    fn an_infinity_is_a_value_and_a_nan_is_not() {
        assert_eq!(floats("x", &[f32::INFINITY]).len(), 64);
    }

    #[test]
    fn shape_dtype_and_name_boundaries_are_part_of_the_digest() {
        let ints = [0_i64; 6];
        let flat = [6_usize];
        let matrix = [2_usize, 3];
        let one = |shape: &[usize]| {
            query_digest(&[Tensor {
                name: "x",
                shape,
                data: Data::I64(&ints),
            }])
            .unwrap()
        };
        assert_ne!(one(&flat), one(&matrix));
        assert_ne!(one(&matrix), one(&[3, 2]));
        let zero = [0_i64];
        let shape = [1_usize];
        let named = |first: &'static str, second: &'static str| {
            query_digest(&[
                Tensor {
                    name: first,
                    shape: &shape,
                    data: Data::I64(&zero),
                },
                Tensor {
                    name: second,
                    shape: &shape,
                    data: Data::I64(&zero),
                },
            ])
            .unwrap()
        };
        assert_ne!(named("a", "bb"), named("aa", "b"));
    }

    #[test]
    fn values_that_do_not_fill_the_shape_are_refused() {
        let values = [1_i64, 2, 3];
        for shape in [&[2_usize][..], &[4][..], &[usize::MAX, 2][..]] {
            let found = query_digest(&[Tensor {
                name: "m",
                shape,
                data: Data::I64(&values),
            }]);
            let error = found.unwrap_err();
            assert_eq!(error, DigestError::Shape("m".to_owned()));
            assert_eq!(error.to_string(), "tensor 'm' does not fill its shape");
        }
        assert_eq!(query_digest(&[]).unwrap().len(), 64);
    }
}
