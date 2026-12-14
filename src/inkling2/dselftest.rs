//! Standalone gate for the DFlash 2 draft kernels:
//!
//! ```sh
//! llama-sinks --ink2-dflash2-selftest TARGET.gguf DFLASH2.gguf
//! ```
//!
//! Loads the target for its Metal context and the published DFlash 2 sidecar,
//! then checks feature injection, convolution, RoPE, attention, SwiGLU, the
//! eight-row shared LM head, top-k, and the selector against real weights.

use super::{dflash2::Draft2, Inkling2GpuModel};

pub fn run(model: &str, draft: &str) {
    let ctx = 256;
    let m = Inkling2GpuModel::load(model, ctx).expect("load Inkling target");
    let g = crate::gguf::Gguf::open(draft);
    println!("  metadata entries: {}", g.metadata.len());
    for k in g.metadata.keys().filter(|k| k.contains("dflash")).take(8) {
        println!("  key {k}");
    }
    for key in [
        "dflash.block_count",
        "dflash.block_size",
        "dflash.selector_rank",
        "dflash.selector_top_k",
        "dflash.conv_kernel_size",
        "dflash.conv_group_size",
    ] {
        println!("  {key} = {:?}", g.get(key));
    }
    println!("DFlash 2 self-test: {draft}");
    let d = Draft2::load(&m, &g, ctx);
    d.selftest_inject(&g, &m);
    d.selftest(&g, &m);
}
