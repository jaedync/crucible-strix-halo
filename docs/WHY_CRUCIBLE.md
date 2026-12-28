# Why Crucible

Crucible is a dedicated C++20 and HIP inference engine for AMD Strix Halo (`gfx1151`).
It makes five deliberate design choices to fit this hardware, protect output quality, and simplify Linux setup.

## 1. EXL3 vs GGUF on Strix Halo

Strix Halo pairs a Radeon 8060S GPU with 64, 96 or 128 GB of unified LPDDR5X-8000 memory.
The memory bus has a 256 GB/s theoretical ceiling.
Real per-matrix decode streams run near a 212 GB/s unified memory ceiling.
Measured streams reach 209 to 213 GB/s at 16 MiB matrices and 245.5 GB/s on 2 GiB cold streams.

Token generation is memory-bandwidth bound.
Every generated token reads the active quantized weights from unified DRAM.
Smaller active weight payloads therefore raise the decode speed ceiling directly.

GGUF is a widely used general format that relies on blockwise quantization scales.
EXL3 instead applies a 128-element Hadamard transform and encodes weights with a 16-bit trellis codebook decoded inside each GEMV and GEMM kernel.
At 3.05 to 4.05 bits per weight, EXL3 produces lower KL divergence from the BF16 reference per stored bit than blockwise formats.

Lower KL per bit has two practical results on Strix Halo:

- The 3.05 bpw pack holds its weights in about 84.45 GB and reads 4.615 GB of logical weights per token.
- The 4.05 bpw pack measures 0.0206 to 0.0241 KL from BF16.
  On a 128 GB machine, it leaves room for 262,144-token sessions and conversation caches.

## 2. KL Quality Discipline

Fast kernels have little value if numerical errors silently degrade answers.
Crucible enforces three shared verification gates on every Flash-Next engine change (see [ARCHITECTURE.md](ARCHITECTURE.md#gates)). For Qwen4 batch and speculation limits, see [QWEN4.md](QWEN4.md#batch-exactness):

1. **Gate 1 (Reference and BF16 KL accuracy):** Compares all 49 layer residual dumps byte-for-byte against a named baseline binary.
   When a change alters arithmetic on purpose, Gate 1 checks every layer against an fp64 oracle and bounds KL divergence against the BF16 reference.
2. **Gate 2 (Chunk invariance):** Verifies that one-row (`--chunk 1`) and eight-row (`--chunk 8`) execution produce identical bytes across all 49 residual dumps.
   Each output element keeps one contraction order regardless of batch row count.
3. **Gate 3 (Speculative invariance):** Verifies that serial decode (`--spec 0`) and depth-two speculative decoding (`--spec 2`) produce the exact same token ID sequence.
   Target verification, never a draft proposal, commits tokens.
   Keyed sampling derives each draw from the seed, token position, and token ID, so seeded outputs stay identical across speculation depth and batching.

These three gates catch quantization bugs, batch-shape drift, and speculative verification errors before release.

## 3. Pinned Private ROCm Runtime Isolation

Linux distributions ship very different ROCm stacks.
LTS distributions often package older ROCm 6.x libraries that lack full `gfx1151` support.
Rolling distributions move ROCm userspace packages ahead of tested kernels and compilers without warning.

Crucible avoids breaking system packages or chasing moving distribution libraries by shipping a pinned manifest (`tools/crucible_cli/runtime-pin.json`).
The manifest records exact upstream AMD wheel URLs, byte ranges, file sizes, and SHA-256 digests for the tested ROCm userspace libraries.

When `./crucible setup --private-runtime yes` runs:

- Setup downloads only the pinned library files into `.crucible/rocm-runtime` inside the install folder.
- Every file is verified against its pinned SHA-256 digest before use.
- The launcher sets `LD_LIBRARY_PATH` only for the Crucible server process.
- Setup requires no root privileges and touches no system packages.
- `./crucible uninstall` removes the private runtime folder cleanly.

Supported system ROCm installations (`10.2+`) work directly without the private download. Systems on older ROCm (such as `7.x`) can run `./crucible setup --private-runtime yes` without replacing system packages.

## 4. Unified Memory, GTT, and CMA Layout

Discrete GPUs have fixed VRAM.
Strix Halo instead allocates GPU buffers from unified system RAM through the Graphics Translation Table (GTT).
Linux defaults are tuned for ordinary desktop GPUs, so three host limits matter for large Mixture-of-Experts models and conversation caches:

- **GTT and TTM sizing (`amdgpu.gttsize`, `ttm.pages_limit` / `amdttm.pages_limit`):** By default, Linux caps GTT memory at roughly half of RAM.
  An 85 GB to 107 GB checkpoint plus KV caches exceeds that cap.
  Raising `amdgpu.gttsize` and `ttm.pages_limit` (or `amdttm.pages_limit` on AMD DKMS kernels) lets the GPU allocate up to 124 GiB on a 128 GB machine.
  Keep the BIOS UMA frame buffer at its minimum (512 MB) so memory remains shared dynamically through GTT.
- **Virtual memory maps (`vm.max_map_count`):** Sharded safetensors files and per-expert GPU allocations create hundreds of thousands of virtual memory maps (`mmap`).
  Distributions that default to `65530` exhaust map slots during load.
  Setting `vm.max_map_count=1048576` in `/etc/sysctl.d/99-crucible.conf` prevents load failures (the engine requires at least `524288`).
- **CMA reservation (`kho=off`):** Newer kernels (such as Ubuntu 26.04 with Linux 7.0) enable Kexec HandOver (KHO) by default.
  KHO reserves 7 to 13 GiB as Contiguous Memory Allocator (CMA) pages (`CmaFree` in `/proc/meminfo`).
  Only movable pages can use CMA; GPU GTT buffers and pinned conversation caches cannot.
  Adding `kho=off` to the kernel command line returns those pages to normal GPU and cache allocations.

`./crucible doctor` checks all three limits up front and prints copy-pasteable commands for Arch, Ubuntu, Debian, Fedora, and immutable Bazzite/OSTree systems.

## 5. First-Class Runtime Addons

Running modified model behaviors often forces operators to convert separate checkpoints or start multiple engine processes.
A 128 GB unified memory machine fits only one full model instance at a time.

Crucible instead runs optional addons inside one shared engine instance with zero cost when disabled (`engine/runtime/addon_pipeline.h`):

- **Per-request abliteration:** Applies a SHA-256 verified sidecar across 36 sublayers at the hyper-connection write-back (`y' = y - b * dot(y, a)`).
  The EXL3 base weights and draft head stay unchanged (see [ABLITERATED.md](ABLITERATED.md)).
  Stock behavior stays the default unless a request opts in.
- **Looped recurrent-depth adapters (`T=2..8`):** Re-runs the core transformer layers for `T` passes (`2` through `8`) through typed layer-schedule and LoRA delta hooks.
  Each loop pass uses a disjoint logical KV and GDN state layer ID so pass states never overwrite base layers.
  Mixed batches separate stock (`T=1`) steps from looped (`T=2..8`) steps cleanly.
- **Isolated prefix-cache tenants:** Every request builds a canonical `AddonSet`.
  Stock requests keep their base `StateTenant` unchanged (32 zero bytes for the local tenant).
  Requests with active addons derive a deterministic 32-byte SHA-256 `StateTenant` (`engine/runtime/addon_pipeline.cc`).
  Stock, abliterated, and looped `T=2..8` requests each occupy an isolated prefix-cache tenant, so cached states never mix across modes.
