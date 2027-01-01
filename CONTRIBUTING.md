# Contributing

Crucible is a native C++/HIP and Rust inference engine for AMD Strix Halo (`gfx1151`).
It ships eight bundled families: DeepSeek V4.1, Flash Next, GLM 5.3, Hy4.1-flash, Inkling 2, Muse-Glimmer, NemoChonk, and Qwen 4.
See [Qwen4 batch exactness](docs/QWEN4.md#batch-exactness) for Qwen 4 batch rules.
Start with [README.md](README.md), [the documentation index](docs/README.md), [the architecture](docs/ARCHITECTURE.md), and [the build guide](docs/BUILD.md).

## License, attribution, and clean-room rules

The engine uses the Apache-2.0 license (see `LICENSE` and `NOTICE`).
A contribution enters under the same license.
Do not copy third-party code without its license and its required notices.
Do not copy code, coined design names, design documents, or parameter sets from copyleft (`AGPL`, `GPL`) or proprietary repositories into Crucible.
When a change uses an algorithm, kernel technique, or compatibility rule informed by a permissive open-source project (`MIT`, `Apache-2.0`, `BSD`, `HPND`, `CC0-1.0`), verify its SPDX license and credit the upstream repository, license, and PR or document URL in the pull request description and [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) (plus `NOTICE` when required).
Credit an idea that you learned from any other public source, such as a chat post or a project with another license, in the same two places: link the person's public GitHub profile or project, name the community (for example, the Discord server) and link the message or page.
When a rival benchmark requires a local patch to an external binary, check upstream open pull requests first, publish the exact diff under `tools/rival/patches/`, and credit the upstream author and pull request.
Do not put internal tracker IDs in public code comments.
Do not include model weights, personal prompts, credentials or private machine details.

## Before a change

- Open an issue before a large design change.
- Write the expected result and the execution path that the change affects.
- For a performance change, write the hardware ceiling that applies and the measured percentage of it.
- Look for an existing implementation or measurement before you add a new path.

## Build and test

Use C++20 and the existing HIP style.
Write comments that explain the numerical order and the safety assumptions.

Write a failing test before a bug fix or a new feature.
Then write the smallest change that makes the test pass.
Run the CPU suite:

```sh
make -j2 test-cpu
```

Use the sanitizers for a change to state, ownership or a parser:

```sh
make -B -j2 test-cpu SANITIZERS='-fsanitize=address,undefined -fno-omit-frame-pointer'
```

A skipped test is not a pass. Do not report it as a pass.

## The exactness rule

A change must not change the output of a request, unless the change is a declared numerics change.

- Speculation, batches, and the load of other sessions must not change the token IDs. Session replay with a conversation cache is the declared exception ([SESSION_REPLAY.md](docs/SESSION_REPLAY.md)).
- Run the gates of `tools/gates.py` for an engine change, against a named baseline binary
  that is not the candidate.
- Run the relevant checkpoint packs and qualification checks for every affected model family when numerical behavior changes (see [QUALIFICATION.md](docs/QUALIFICATION.md)).
- A lossy numerics change must be behind a `kNumerics` switch. `CRUCIBLE_EXACT=1` must turn it off.
  It needs the approval of a maintainer.

Keep the complete gate report and its artifacts.

## Measurements

Give each before and after value with the prompt, the context, the generation policy and the number of runs.
Give the hardware ceiling and the percentage.
Keep throughput, time to first token, load time and network latency apart.
Do not compare different prompts or acceptance policies as one speedup.

## Pull requests

Include these items:

- The problem and the intended behavior.
- The changed execution paths and the numerical assumptions.
- The test commands, the results, the skips and the known risks.
- The gate results for an engine change.
- The before and after measurements for a performance change.
- The third-party sources, verified licenses, and `docs/THIRD_PARTY.md` / `NOTICE` updates for any externally informed technique.

Use commit subjects such as `fix: validate context bounds` or `perf: share expert weight reads`.

## Report a bug

Open an issue with these items:

- The commit of Crucible and the checkpoint pack.
- The GPU, the kernel and the ROCm version.
- The command or the HTTP request, and the server log lines around the error.
- The expected result and the actual result.

Remove personal paths, host names, prompts and tokens from the attachments.
Do not put a security problem in a public issue.
Use the private vulnerability reporting of the repository.

## Documentation

Write short, direct sentences. Use ASD-STE100 Simplified Technical English where you can.
Do not use em dashes.
Keep measured results, model estimates and untested expectations apart.
