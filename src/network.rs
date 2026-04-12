use crate::util::boxed_and_zeroed;

/// Baseline NNUE: 768 -> ft(128) CReLU -> L1(256->128) CReLU -> L2(128->1)
///
/// Matches kan-baseline Bullet export format:
/// - l0w: i16 QA=255, column-major (128, 768) → 768 columns of 128 i16s
/// - l0b: i16 QA=255, (128,)
/// - l1w: i8 QB=64, column-major (128, 256) → 256 columns of 128 i8s
/// - l1b: f32, (128,)
/// - l2w: i8 QB=64, column-major (1, 128) → 128 i8 values
/// - l2b: f32, (1,)
/// - 60 bytes padding to 64-byte boundary

const FT_SIZE: usize = 128;
const L1_SIZE: usize = 128;
const SCALE: i32 = 400;
const QA: i32 = 255;
const QB: i32 = 64;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    pub vals: [i16; FT_SIZE],
}

/// Binary layout matching Bullet's quantised.bin output.
/// Total: 196608 + 256 + 32768 + 512 + 128 + 4 + 60 = 230336 bytes
#[repr(C)]
pub struct Network {
    feature_weights: [Accumulator; 768],              // 768 columns, each 128 i16s
    feature_bias: Accumulator,                         // 128 i16s
    // Column-major (128 outputs, 256 inputs): stored as 256 columns of 128 i8s
    // l1w[input_i][output_j] = weight w[j, i]
    l1_weights: [[i8; L1_SIZE]; 2 * FT_SIZE],         // [256][128] = 32768 bytes
    l1_bias: [f32; L1_SIZE],                           // 128 f32s = 512 bytes
    // Column-major (1 output, 128 inputs): just 128 i8 values
    l2_weights: [i8; L1_SIZE],                         // 128 bytes
    l2_bias: f32,                                      // 4 bytes
    _padding: [u8; 60],                                // pad to 64-byte boundary
}

static NNUE: Network =
    unsafe { std::mem::transmute(*include_bytes!(concat!("../resources/net.bin"))) };

impl Network {
    /// Evaluate the network from accumulated hidden layer.
    pub fn out(boys: &Accumulator, opps: &Accumulator) -> i32 {
        // L1: CReLU(accumulator) → matmul → CReLU
        // Input: concat(crelu(boys), crelu(opps)) = 256 values in [0, QA]
        let mut l1_out = [0i32; L1_SIZE];

        for j in 0..L1_SIZE {
            let mut sum = 0i32;

            // STM half
            for i in 0..FT_SIZE {
                let x = i32::from(boys.vals[i]).clamp(0, QA);
                // Column-major: l1_weights[i][j] = w[j, i]
                let w = i32::from(NNUE.l1_weights[i][j]);
                sum += x * w;
            }

            // NTM half
            for i in 0..FT_SIZE {
                let x = i32::from(opps.vals[i]).clamp(0, QA);
                let w = i32::from(NNUE.l1_weights[FT_SIZE + i][j]);
                sum += x * w;
            }

            // sum has quantization QA * QB
            // Dequantize, add bias, CReLU (clamp to [0, 1])
            let val = sum as f32 / (QA * QB) as f32 + NNUE.l1_bias[j];
            // Re-quantize for L2: store as QA * QB scaled int
            l1_out[j] = (val.clamp(0.0, 1.0) * (QA * QB) as f32) as i32;
        }

        // L2: matmul → scalar output
        let mut output = 0i32;
        for i in 0..L1_SIZE {
            output += l1_out[i] * i32::from(NNUE.l2_weights[i]);
        }

        // Dequantize: output has QA * QB * QB quantization
        let val = output as f32 / (QA * QB * QB) as f32 + NNUE.l2_bias;
        (val * SCALE as f32) as i32
    }

    /// Feature base index for Chess768 encoding (no bucketing, no horizontal mirroring).
    pub fn get_base_index<const SIDE: usize>(side: usize, pc: usize) -> usize {
        if SIDE == 0 {
            [0, 384][side] + 64 * pc
        } else {
            [384, 0][side] + 64 * pc
        }
    }
}

impl Accumulator {
    pub fn update_multi(&mut self, adds: &[u16], subs: &[u16]) {
        const REGS: usize = 8;
        const PER: usize = REGS * 16;

        let mut regs = [0i16; PER];

        for i in 0..FT_SIZE / PER {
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
