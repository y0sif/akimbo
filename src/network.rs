use crate::util::boxed_and_zeroed;

// Feature transformer: 768 -> HIDDEN with CReLU
const HIDDEN: usize = 128;
const SCALE: i32 = 400;
const QA: i32 = 255;

// KAN layer constants
const KAN1_IN: usize = 2 * HIDDEN;  // 256 (dual perspective concat)
const KAN1_OUT: usize = 128;
const KAN2_IN: usize = KAN1_OUT;     // 128
const NUM_LUT_SAMPLES: usize = 256;
const Q_KAN: i32 = 127;

/// KAN-NNUE network with LUT-based activation layers.
///
/// Architecture: 768 -> affine(128) -> CReLU -> KAN(256->128) -> clip -> KAN(128->1)
///
/// Binary layout matches Bullet's SavedFormat output (little-endian, column-major weights):
/// - feature_weights: 768 columns of 128 i16s (column-major)
/// - feature_bias: 128 i16s
/// - kan1_lut: [128][256][256] i16s (row-major)
/// - kan2_lut: [128][256] i16s (out_features=1, flattened)
#[repr(C)]
pub struct Network {
    feature_weights: [Accumulator; 768],
    feature_bias: Accumulator,
    kan1_lut: [[[i16; NUM_LUT_SAMPLES]; KAN1_IN]; KAN1_OUT],
    kan2_lut: [[i16; NUM_LUT_SAMPLES]; KAN2_IN],
}

static NNUE: Network =
    unsafe { std::mem::transmute(*include_bytes!(concat!("../resources/net.bin"))) };


impl Network {
    /// Evaluate the KAN-NNUE network from accumulated hidden layer.
    ///
    /// boys = STM accumulator, opps = NTM accumulator (both i16[HIDDEN] with QA quantization)
    pub fn out(boys: &Accumulator, opps: &Accumulator) -> i32 {
        // CReLU: clamp accumulator values to [0, QA] → use as LUT index directly
        // This works because QA=255 gives exactly 256 possible indices (0..=255)

        // KAN Layer 1: 256 inputs (128 STM + 128 NTM) → 128 outputs
        let mut kan1_out = [0i32; KAN1_OUT];

        for j in 0..KAN1_OUT {
            let mut sum = 0i32;

            // STM accumulator (first 128 inputs of KAN1)
            for i in 0..HIDDEN {
                let idx = boys.vals[i].clamp(0, QA as i16) as usize;
                sum += i32::from(NNUE.kan1_lut[j][i][idx]);
            }

            // NTM accumulator (next 128 inputs of KAN1)
            for i in 0..HIDDEN {
                let idx = opps.vals[i].clamp(0, QA as i16) as usize;
                sum += i32::from(NNUE.kan1_lut[j][HIDDEN + i][idx]);
            }

            kan1_out[j] = sum;
        }

        // KAN Layer 2: 128 inputs → 1 output
        // Map KAN1 output to LUT index: dequantize, clip to [-1, 1], map to [0, 255]
        let mut output = 0i32;
        for i in 0..KAN2_IN {
            let float_val = kan1_out[i] as f32 / Q_KAN as f32;
            let clamped = float_val.clamp(-1.0, 1.0);
            let idx = ((clamped + 1.0) * (NUM_LUT_SAMPLES - 1) as f32 * 0.5) as usize;
            let idx = idx.min(NUM_LUT_SAMPLES - 1);
            output += i32::from(NNUE.kan2_lut[i][idx]);
        }

        // Dequantize: output has Q_KAN quantization, convert to centipawns
        output * SCALE / Q_KAN
    }

    /// Feature base index for Chess768 encoding (no bucketing, no horizontal mirroring).
    ///
    /// STM: [0, 384][piece_color] + 64 * piece_type + square
    /// NTM: [384, 0][piece_color] + 64 * piece_type + (square ^ 56)
    pub fn get_base_index<const SIDE: usize>(side: usize, pc: usize) -> usize {
        if SIDE == 0 {
            [0, 384][side] + 64 * pc
        } else {
            [384, 0][side] + 64 * pc
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    pub vals: [i16; HIDDEN],
}

impl Accumulator {
    pub fn update_multi(&mut self, adds: &[u16], subs: &[u16]) {
        const REGS: usize = 8;
        const PER: usize = REGS * 16;

        let mut regs = [0i16; PER];

        for i in 0..HIDDEN / PER {
            let offset = PER * i;

            for (j, reg) in regs.iter_mut().enumerate() {
                *reg = self.vals[offset + j];
            }

            for &add in adds {
                let weights = &NNUE.feature_weights[usize::from(add)];

                for (j, reg) in regs.iter_mut().enumerate() {
                    *reg += weights.vals[offset + j];
                }
            }

            for &sub in subs {
                let weights = &NNUE.feature_weights[usize::from(sub)];

                for (j, reg) in regs.iter_mut().enumerate() {
                    *reg -= weights.vals[offset + j];
                }
            }

            for (j, reg) in regs.iter().enumerate() {
                self.vals[offset + j] = *reg;
            }
        }
    }
}

impl Default for Accumulator {
    fn default() -> Self {
        NNUE.feature_bias
    }
}

pub struct EvalEntry {
    pub bbs: [u64; 8],
    pub white: Accumulator,
    pub black: Accumulator,
}

pub struct EvalTable {
    pub table: Box<[[EvalEntry; 1]; 1]>,
}

impl Default for EvalTable {
    fn default() -> Self {
        let mut table: Box<[[EvalEntry; 1]; 1]> = unsafe { boxed_and_zeroed() };

        for row in table.iter_mut() {
            for entry in row.iter_mut() {
                entry.white = Accumulator::default();
                entry.black = Accumulator::default();
            }
        }

        Self { table }
    }
}
