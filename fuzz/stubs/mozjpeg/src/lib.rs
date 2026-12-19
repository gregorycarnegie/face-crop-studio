//! The part of mozjpeg's API the linear-DNG decoder calls, refusing every JPEG, so the fuzz
//! crate builds without libjpeg-turbo. Decoding lossy tiles is that C library's business.

use std::io::{Error, Result};

pub struct Decompress;

pub struct DecompressStarted;

impl Decompress {
    pub fn new_mem(_data: &[u8]) -> Result<Self> {
        Err(Error::other("no JPEG decoder in the fuzz build"))
    }

    pub fn width(&self) -> usize {
        0
    }

    pub fn height(&self) -> usize {
        0
    }

    pub fn rgb(self) -> Result<DecompressStarted> {
        Err(Error::other("no JPEG decoder in the fuzz build"))
    }
}

impl DecompressStarted {
    pub fn width(&self) -> usize {
        0
    }

    pub fn read_scanlines<T>(&mut self) -> Result<Vec<T>> {
        Ok(Vec::new())
    }

    pub fn finish(self) -> Result<()> {
        Ok(())
    }
}
