//! TIFF, EXIF and DNG tag numbers and values that more than one reader needs.

pub(crate) const IMAGE_WIDTH: u16 = 256;
pub(crate) const IMAGE_LENGTH: u16 = 257;
pub(crate) const BITS_PER_SAMPLE: u16 = 258;
pub(crate) const COMPRESSION: u16 = 259;
pub(crate) const PHOTOMETRIC: u16 = 262;
pub(crate) const STRIP_OFFSETS: u16 = 273;
pub(crate) const ORIENTATION: u16 = 274;
pub(crate) const SAMPLES_PER_PIXEL: u16 = 277;
pub(crate) const STRIP_BYTE_COUNTS: u16 = 279;
pub(crate) const TILE_WIDTH: u16 = 322;
pub(crate) const TILE_OFFSETS: u16 = 324;
pub(crate) const TILE_BYTE_COUNTS: u16 = 325;
pub(crate) const SUB_IFDS: u16 = 330;
pub(crate) const CFA_REPEAT_PATTERN_DIM: u16 = 33421;
pub(crate) const CFA_PATTERN: u16 = 33422;
pub(crate) const BLACK_LEVEL: u16 = 50714;
pub(crate) const WHITE_LEVEL: u16 = 50717;
pub(crate) const DEFAULT_CROP_ORIGIN: u16 = 50719;
pub(crate) const DEFAULT_CROP_SIZE: u16 = 50720;
pub(crate) const CFA: u32 = 32803;
pub(crate) const LINEAR_RAW: u32 = 34892;
pub(crate) const UNCOMPRESSED: u32 = 1;
pub(crate) const LOSSLESS_JPEG: u32 = 7;
/// Floating-point byte-plane differencing (TIFF Technote 3), of neighbouring pixels or,
/// in DNG 1.4, of every second or fourth.
pub(crate) const FLOAT_PREDICTORS: [u32; 3] = [3, 34894, 34895];
pub(crate) const EXIF_IFD: u16 = 34665;
pub(crate) const MAKER_NOTE: u16 = 37500;
/// Pentax's Huffman-coded samples, and the maker-note tag holding the code.
pub(crate) const PENTAX: u32 = 65535;
/// TIFF's table of the level each 8-bit sample stands for.
pub(crate) const GRAY_RESPONSE_CURVE: u16 = 0x123;
/// Kodak's KDC directory and in it the sensor's width, height and filter as letters.
pub(crate) const KDC_IFD: u16 = 0xfe00;
pub(crate) const OLD_JPEG: u32 = 6;
pub(crate) const SONY: u32 = 32767;
