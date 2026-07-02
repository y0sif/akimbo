## Reproducing the paper's SPRTs

This branch is the ReLU-KAN int8 lookup-table evaluation engine from the paper *Trainable Activation Functions for Real-Time Chess Engine Evaluation* (paper commit `9dee989`; +169–226 Elo vs the [`baseline`](https://github.com/y0sif/akimbo/tree/baseline) branch).

Build with cargo — the network/LUT binary is embedded at compile time:

```
cargo build --release
```

Build the `baseline` branch the same way. In the paper's matches both engines run single-threaded with `Hash=16`. Matches are run with [fastchess](https://github.com/Disservin/fastchess) (built at commit `6e113ae`), using SPRT bounds [0, 10] and alpha = beta = 0.05, e.g.:

```
fastchess -engine cmd=./akimbo-relu name=kan-relu-lut -engine cmd=./akimbo-baseline name=baseline \
    -openings file=chess.epd format=epd order=random -each tc=10+0.1 option.Hash=16 option.Threads=1 \
    -rounds 500 -games 2 -repeat -sprt elo0=0 elo1=10 alpha=0.05 beta=0.05 -concurrency 4
```

---

<div align="center">

# akimbo

![License](https://img.shields.io/github/license/jw1912/akimbo?style=for-the-badge)
[![GitHub release (latest by date)](https://img.shields.io/github/v/release/jw1912/akimbo?style=for-the-badge)](https://github.com/jw1912/akimbo/releases/latest)
[![Commits](https://img.shields.io/github/commits-since/jw1912/akimbo/latest?style=for-the-badge)](https://github.com/jw1912/akimbo/commits/main)

</div>

A UCI Chess and Chess960 engine written in Rust.

Huge thanks to all of the members of [this OpenBench Instance](https://chess.swehosting.se/users/) who have provided support and guidance in the development
of akimbo, as well as facilitating far faster testing than on my own (as well as [OpenBench](https://github.com/AndyGrant/OpenBench) itself).

## Evaluation
Up to and including version 1.0.0, all data used was self-generated, starting from material values when akimbo still had an HCE and iteratively generating data and tuning to
produce higher quality datasets. The final HCE dataset was then used to train akimbo's first network and further data was then generated.

This involved hundreds of hours of compute, and got incredibly tedious, so akimbo now uses data produced by Leela Chess Zero, however *no official release* will be made with this.

Additionally, akimbo uses its own trainer written in Rust and CUDA, [bullet](https://github.com/jw1912/bullet), which also used by a number of other engines.

## Stats
<div align="center">

|                           Version                                |     Release Date     | [CCRL 40/15](https://www.computerchess.org.uk/ccrl/4040/) | [CCRL Blitz](http://ccrl.chessdom.com/ccrl/404/cgi/compare_engines.cgi?class=Single-CPU+engines&only_best_in_class=on&num_best_in_class=1&print=Rating+list&profile_step=50&profile_numbers=1&print=Results+table&print=LOS+table&table_size=100&ct_from_elo=0&ct_to_elo=10000&match_length=30&cross_tables_for_best_versions_only=1&sort_tables=by+rating&diag=0&reference_list=None&recalibrate=no) | Notes |
| :------------------------------------------------------------:|:-------------------:|:----:|:----:|:---------------------------:|
| [0.1.1](https://github.com/jw1912/akimbo/releases/tag/v0.1.1) |  8th   January 2023 | 2442 |  -   |       First Release         |
| [0.2.0](https://github.com/jw1912/akimbo/releases/tag/v0.2.0) | 10th     April 2023 | 2504 |  -   |             -               |
| [0.3.0](https://github.com/jw1912/akimbo/releases/tag/v0.3.0) | 16th       May 2023 | 2570 |  -   |             -               |
| [0.4.0](https://github.com/jw1912/akimbo/releases/tag/v0.4.0) |  4th      July 2023 | 2729 | 2723 |             -               |
| [0.4.1](https://github.com/jw1912/akimbo/releases/tag/v0.4.1) |  4th    August 2023 |  -   | 2841 |   Final PST-only Release    |
| [0.5.0](https://github.com/jw1912/akimbo/releases/tag/v0.5.0) | 13th    August 2023 | 3026 | 3062 |         Better HCE          |
| [0.6.0](https://github.com/jw1912/akimbo/releases/tag/v0.6.0) | 24th September 2023 | 3335 |  -   |           NNUE              |
| [0.7.0](https://github.com/jw1912/akimbo/releases/tag/v0.7.0) | 30th   October 2023 | 3389 | 3485 |     DFRC + SMP Support      |
| [0.8.0](https://github.com/jw1912/akimbo/releases/tag/v0.8.0) |  2nd   January 2024 | 3438 | 3548 |             -               |
| [1.0.0](https://github.com/jw1912/akimbo/releases/tag/v1.0.0) |  26th    March 2024 | 2474 | 3583 | Final Original Data Release |

</div>

## Compiling
Run the following command
```
make EVALFILE=resources/net.bin
```
and the executable will be located in `target/release`.

## ReLU-KAN binary swap procedure (`kan-relu-lut` branch)

This branch uses the same inference math as `kan-lut`; only the embedded LUT blob differs. The trainer (Bullet's `kan_variant_e.rs`) produces a complete-edge LUT in the same `[in][sample][out]` i8 layout (NUM_LUT_SAMPLES=64, Q_KAN=64), so swapping the binary is sufficient.

1. Copy the trainer output from Google Drive:
   - Source: `MyDrive/kanue/variant_e_export/kan-variant-e/40/quantised.bin`
   - Destination: `resources/net.bin` (overwrite)
2. Verify the file size is ~2.3 MB (the existing `kan-lut` binary is 2,302,208 bytes). If the size differs significantly, the trainer-side LUT layout has drifted -- investigate before committing.
3. Rebuild and sanity-check:
   ```
   cargo build --release
   ./target/release/akimbo bench
   ```
4. Commit the swapped binary as a follow-up to the scaffolding commit on this branch.

Until the swap, the build still embeds the B-spline binary inherited from `kan-lut` and will produce B-spline outputs.
