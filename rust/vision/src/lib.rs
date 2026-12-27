//! The slow steps of the live vision loop, called from Python.
//!
//! Each one gives exactly what the Python it stands for gives
//! (`tests/test_rust_vision.py`); without this module Python does the work.

pub mod plates;
pub mod resize;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Threads a step is shared between: more gained nothing, and the emulator needs the rest.
const THREADS: usize = 4;

/// Run `work(offset, band)` on `data` cut into a few bands of whole rows, side by side.
fn in_bands(data: &mut [u8], row: usize, work: impl Fn(usize, &mut [u8]) + Sync) {
    let size = (data.len() / row).div_ceil(THREADS).max(1) * row;
    std::thread::scope(|scope| {
        for (i, band) in data.chunks_mut(size).enumerate() {
            let work = &work;
            scope.spawn(move || work(i * size, band));
        }
    });
}

/// The bytes and row width of a (height, width, 3) uint8 array laid out in one piece.
///
/// `_py`: the GIL is held as long as the bytes are read, so no Python writes to them.
fn rgb<'a>(_py: Python<'a>, frame: &'a PyBuffer<u8>) -> PyResult<(&'a [u8], usize)> {
    match frame.shape() {
        [height, width, 3] if *width > 0 && *height > 0 && frame.is_c_contiguous() => {
            // SAFETY: a contiguous buffer of bytes, alive and unwritten for 'a (GIL held).
            let bytes = unsafe { std::slice::from_raw_parts(frame.buf_ptr() as *const u8, frame.len_bytes()) };
            Ok((bytes, *width))
        }
        shape => Err(PyValueError::new_err(format!("a contiguous (height, width, 3) uint8 array, not {shape:?}"))),
    }
}

/// (x, y, width, height) of the enemy level plates, then of ours.
#[pyfunction]
fn find_plates(py: Python<'_>, frame: PyBuffer<u8>, ours: bool) -> PyResult<Vec<plates::Plate>> {
    let (pixels, width) = rgb(py, &frame)?;
    Ok(plates::find(pixels, width, ours))
}

/// The frame at (width, height), as Pillow's BILINEAR resize gives it.
#[pyfunction]
fn resize_bilinear<'py>(py: Python<'py>, frame: PyBuffer<u8>, size: (usize, usize)) -> PyResult<Bound<'py, PyBytes>> {
    let (pixels, width) = rgb(py, &frame)?;
    if size.0 == 0 || size.1 == 0 {
        return Err(PyValueError::new_err("an empty size"));
    }
    Ok(PyBytes::new_bound(py, &resize::bilinear(pixels, width, size.0, size.1)))
}

#[pymodule]
fn clash_vision(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(find_plates, m)?)?;
    m.add_function(wrap_pyfunction!(resize_bilinear, m)?)?;
    Ok(())
}
