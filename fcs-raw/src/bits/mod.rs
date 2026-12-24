//! Reading bits: the readers, Huffman tables, packed samples, and the speculative chains that
//! let a stream without restart points decode on every core.

pub(crate) mod chain_runs;
pub(crate) mod chains;
pub(crate) mod cursor;
pub(crate) mod huffman;
pub(crate) mod msb;
pub(crate) mod packed;
pub(crate) mod rows;
pub(crate) mod words;
