use crate::util::boxed_and_zeroed;

// Feature transformer: 768 -> HIDDEN with CReLU
const HIDDEN: usize = 128;
const SCALE: i32 = 400;
const QA: i32 = 255;

// KAN layer constants
const KAN1_IN: usize = 2 * HIDDEN;  // 256 (dual perspective concat)
const KAN1_OUT: usize = 128;
const KAN2_IN: usize = KAN1_OUT;     // 128
const NUM_LUT_SAMPLES: usize = 64;
const Q_KAN: i32 = 64;

/// KAN-NNUE network with LUT-based activation layers.
///
/// Architecture: 768 -> affine(128) -> CReLU -> KAN(256->128) -> clip -> KAN(128->1)
///
/// LUT origin: ReLU-KAN variant (arXiv 2406.02075), exported by Bullet's
/// `kan_variant_e.rs`. Pure-basis: each LUT entry is the *complete* per-edge
/// activation, with no separate base path / residual matmul applied here.
/// The inference math below is identical to the B-spline KAN variant: same
/// `[in][sample][out]` i8 layout, NUM_LUT_SAMPLES=64, Q_KAN=64.
///
/// Binary layout (cache-friendly, little-endian):
/// - feature_weights: 768 columns of 128 i16s (column-major)
/// - feature_bias: 128 i16s
/// - kan1_lut: [256][64][128] i8s — layout [input][sample][output]
/// - kan2_lut: [128][64] i8s — layout [input][sample] (out_features=1)
#[repr(C)]
pub struct Network {
    feature_weights: [Accumulator; 768],
    feature_bias: Accumulator,
    kan1_lut: [[[i8; KAN1_OUT]; NUM_LUT_SAMPLES]; KAN1_IN],
    kan2_lut: [[i8; NUM_LUT_SAMPLES]; KAN2_IN],
}

static NNUE: Network =
    unsafe { std::mem::transmute(*include_bytes!(concat!("../resources/net.bin"))) };

impl Network {
    /// Evaluate the KAN-NNUE network with linear interpolation.
    pub fn out(boys: &Accumulator, opps: &Accumulator) -> i32 {
        // KAN Layer 1: 256 inputs → 128 outputs
        // Input-major loop with linear interpolation for cache-friendly access.
        // Each inner iteration reads a contiguous 128-byte block from the LUT.
        //
        // Accumulator uses fixed-point with 8 extra fractional bits from lerp.
        let mut kan1_out = [0i32; KAN1_OUT];

        // Process STM accumulator (inputs 0..128)
        for i in 0..HIDDEN {
            let x = i32::from(boys.vals[i]).clamp(0, QA) as u32;
            Self::kan1_accumulate(i, x, &mut kan1_out);
        }

        // Process NTM accumulator (inputs 128..256)
        for i in 0..HIDDEN {
            let x = i32::from(opps.vals[i]).clamp(0, QA) as u32;
            Self::kan1_accumulate(HIDDEN + i, x, &mut kan1_out);
        }

        // KAN Layer 2: 128 inputs → 1 output
        // Dequantize KAN1 output (remove lerp scale factor of 256), clip to [-1, 1],
        // then interpolate into KAN2 LUT.
        let mut output = 0i32;
        for i in 0..KAN2_IN {
            let float_val = kan1_out[i] as f32 / (Q_KAN * 256) as f32;
            let clamped = float_val.clamp(-1.0, 1.0);
            let scaled = (clamped + 1.0) * (NUM_LUT_SAMPLES - 1) as f32 * 0.5;
            let idx0 = (scaled as usize).min(NUM_LUT_SAMPLES - 2);
            let frac = scaled - idx0 as f32;
            let v0 = i32::from(NNUE.kan2_lut[i][idx0]);
            let v1 = i32::from(NNUE.kan2_lut[i][idx0 + 1]);
            output += v0 + ((v1 - v0) as f32 * frac) as i32;
        }

        // Dequantize: output has Q_KAN quantization, convert to centipawns
        output * SCALE / Q_KAN
    }

    /// Accumulate one input's contribution to all KAN1 outputs using linear interpolation.
    ///
    /// Maps CReLU input x (in [0, QA=255]) to a fractional LUT index in [0, 63],
    /// then lerps between adjacent rows. Each row `lut[i][k]` is a contiguous
    /// 128-byte block — optimal for cache and future SIMD.
    #[inline(always)]
    fn kan1_accumulate(input_idx: usize, x: u32, out: &mut [i32; KAN1_OUT]) {
        // Map x from [0, 255] to fixed-point index in [0, 63] with 8 fractional bits.
        // idx_fp = x * 63 * 256 / 255
        let idx_fp = x * (NUM_LUT_SAMPLES as u32 - 1) * 256 / QA as u32;
        let idx0 = ((idx_fp >> 8) as usize).min(NUM_LUT_SAMPLES - 2);
        let frac = (idx_fp & 0xFF) as i32;        // 0..255
        let inv_frac = 256 - frac;

        let row0 = &NNUE.kan1_lut[input_idx][idx0];
        let row1 = &NNUE.kan1_lut[input_idx][idx0 + 1];

        for j in 0..KAN1_OUT {
            // Fixed-point lerp: result has extra factor of 256
            out[j] += i32::from(row0[j]) * inv_frac + i32::from(row1[j]) * frac;
        }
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
