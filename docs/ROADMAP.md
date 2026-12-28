# Roadmap

In priority order. Each item moves only when a measured row in [RESULTS.md](RESULTS.md) moves.

1. More accepted tokens per weight pass: improve draft heads for prose and chat, and keep verify passes close to a serial step.
2. Single-session decode: read fewer bytes per token and cut gaps between kernels. Serial decode uses 70% to 77% of the measured memory bandwidth (Oct 22 audit).
3. Cold prefill: speed up MoE matrix products and launch cold prompts in pairs. Cold prefill runs at 53% to 56% of the estimated WMMA ceiling (Oct 22 audit).
4. Quality per bit: add packs, extend mixed precision, and evaluate the 16-bit n-gram table ([NGRAM16.md](NGRAM16.md)) as a default where it pays.
5. Serving: optimize cache memory, the disk tier, and shared prompt starts across sessions ([CONVERSATION_CACHE.md](CONVERSATION_CACHE.md), [ARCHITECTURE.md](ARCHITECTURE.md)).
