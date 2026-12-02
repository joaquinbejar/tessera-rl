// SPDX-License-Identifier: MIT OR Apache-2.0

//! The format and length decision of `capi::memoryview_int32` (#822): which
//! buffer exports hold int32 values, and how many, decided on the export's
//! own fields as plain values, away from the FFI calls, so it is unit-tested.

use pyo3::ffi::Py_ssize_t;

/// The struct-module formats of a 4-byte signed integer that the step path
/// accepts: native (`i`, `l` with a 4-byte `long`), native size with
/// standard alignment (`=`) and little-endian (`<`). Big-endian (`>`, `!`)
/// is refused.
const FORMATS: [&[u8]; 6] = [b"i", b"=i", b"<i", b"l", b"=l", b"<l"];

/// How an accepted export is read: `words` int32 values, stored
/// little-endian when `little` (a `<` format), native order otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Int32Layout {
    /// The number of int32 values.
    pub(crate) words: usize,
    /// Whether the bytes are little-endian (a `<` format).
    pub(crate) little: bool,
}

/// The layout of a C-contiguous export with struct format `format` (`None`
/// for a null format pointer, which means unsigned bytes `B`), item size
/// `itemsize` and byte length `len`; `None` when it does not hold int32
/// values: another format or item size, or a negative length or one that
/// is not a multiple of 4. A conforming exporter has `len ==
/// product(shape) * itemsize`, but `memoryview` copies `len` from the
/// exporter unchecked (#814 second reader), so it is checked here.
#[must_use]
pub(crate) fn int32_layout(
    format: Option<&[u8]>,
    itemsize: Py_ssize_t,
    len: Py_ssize_t,
) -> Option<Int32Layout> {
    let format = format.unwrap_or(b"B");
    if itemsize != 4 || !FORMATS.contains(&format) {
        return None;
    }
    let total = usize::try_from(len).ok()?;
    if total % 4 != 0 {
        return None;
    }
    Some(Int32Layout {
        words: total / 4,
        little: format.first() == Some(&b'<'),
    })
}

#[cfg(test)]
mod tests {
    use super::{Int32Layout, int32_layout};

    fn layout(words: usize, little: bool) -> Int32Layout {
        Int32Layout { words, little }
    }

    #[test]
    fn test_int32_layout_native_and_equals_formats_are_native_order() {
        for f in [b"i".as_slice(), b"=i", b"l", b"=l"] {
            assert_eq!(int32_layout(Some(f), 4, 8), Some(layout(2, false)), "{f:?}");
        }
    }

    #[test]
    fn test_int32_layout_little_endian_formats_are_little() {
        for f in [b"<i".as_slice(), b"<l"] {
            assert_eq!(int32_layout(Some(f), 4, 8), Some(layout(2, true)), "{f:?}");
        }
    }

    #[test]
    fn test_int32_layout_big_endian_and_other_formats_are_refused() {
        for f in [
            b"!i".as_slice(),
            b">i",
            b"!l",
            b">l",
            b"I",
            b"q",
            b"f",
            b"B",
            b"b",
            b"",
            b"ii",
            b"@i",
        ] {
            assert_eq!(int32_layout(Some(f), 4, 8), None, "{f:?}");
        }
    }

    #[test]
    fn test_int32_layout_null_format_is_bytes_refused() {
        assert_eq!(int32_layout(None, 4, 8), None);
        assert_eq!(int32_layout(None, 1, 8), None);
    }

    #[test]
    fn test_int32_layout_itemsize_other_than_four_is_refused() {
        for itemsize in [-4, 0, 1, 2, 8] {
            assert_eq!(int32_layout(Some(b"l"), itemsize, 8), None, "{itemsize}");
            assert_eq!(int32_layout(Some(b"i"), itemsize, 8), None, "{itemsize}");
        }
    }

    #[test]
    fn test_int32_layout_lengths_negative_or_ragged_are_refused() {
        for len in [-4, -1, 1, 6, 7] {
            assert_eq!(int32_layout(Some(b"i"), 4, len), None, "{len}");
        }
    }

    #[test]
    fn test_int32_layout_lengths_zero_and_multiples_of_four_count_words() {
        assert_eq!(int32_layout(Some(b"i"), 4, 0), Some(layout(0, false)));
        assert_eq!(int32_layout(Some(b"i"), 4, 8), Some(layout(2, false)));
        assert_eq!(int32_layout(Some(b"<i"), 4, 4096), Some(layout(1024, true)));
    }
}
