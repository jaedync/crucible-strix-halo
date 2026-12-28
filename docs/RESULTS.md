# Results

Measured speed of Crucible on one AMD Strix Halo machine. This page holds the archived multi-family and per-release
sweeps and the Flash-Next release ladder behind [Results history](HISTORY.md). It also holds the run methods, hardware
limits, and dated history of earlier tables.
The historical Flash-Next tables use [results.tsv](results.tsv). The current five-family `v0.58.2` sweep charts use
[results.json](results.json).
See [Benchmarks](BENCHMARKS.md) for the current five-family `v0.58.2` tables, benchmark method, ceiling models, and
freshness policy.
The comparison with other engines is in [Rivals](RIVALS.md). Quality is in [Quality](QUALITY.md).
The ideas behind the numbers are in [How it got fast](how-it-got-fast.md).

Contents: [release ladder](#release-ladder) · [prefill by context length](#prefill-by-context-length) ·
[decode by context length](#decode-by-context-length) · [hardware ceilings](#hardware-ceilings) ·
[one new prompt in 4 sessions](#one-new-prompt-in-4-sessions) · [earlier releases](#earlier-releases) ·
[measurement details](#measurement-details) · [history of earlier tables](#history-of-earlier-tables) ·
[archived release sweeps](#archived-release-sweeps)

## Release ladder

One harness measured 11 builds, from Oct 8 to Oct 26, 2026, in a run series of Oct 27 to 28, 2026, the build of v0.30.0 (Oct 30) on Oct 31, 2026, the build of v0.31.0 (Oct 31) on Nov 1 to 2, 2026, and the builds of v0.32.0 (Oct 31) and v0.33.0 (Nov 2) on Nov 3, 2026, with the same harness. Each build ran with the
server settings of its own time. The harness, the prompts and the rows are the same for all builds. Each value is the median
of 2 runs. The GPU clock is the median of the runs (balanced power profile). Most builds are internal builds without a
public release. A build without a Crucible release number is listed by its commit date.

**4.05 bpw pack**

| Build date | Public release | Cold 32K first token (s) | Cold 32K prefill (tok/s) | Cold 130K first token (s) | Cold 130K prefill (tok/s) | Re-send 32K first token (s) | Decode 32K code (tok/s) | Decode 32K prose (tok/s) | Decode 4 sessions (tok/s) | Serial decode (tok/s) | GPU clock (MHz) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oct 8 | none | 21.4 | 1,458 | 91.3 | 1,412 | 2.025 | 64.2 | 50.7 | 101.0 | 31.0 | 2,347 |
| Oct 9 | none | 21.6 | 1,449 | 93.0 | 1,388 | 2.026 | 64.3 | 51.8 | 111.0 | 30.9 | 2,353 |
| Oct 11 | none | 20.8 | 1,500 | 89.0 | 1,449 | 1.975 | 60.8 | 50.2 | 110.2 | 30.9 | 2,325 |
| Oct 13 | none | 19.9 | 1,571 | 84.7 | 1,523 | 1.885 | 60.6 | 47.2 | 111.0 | 30.8 | 2,330 |
| Oct 14 | none | 19.8 | 1,580 | 84.3 | 1,530 | 1.887 | 66.9 | 49.3 | 110.3 | 30.9 | 2,333 |
| Oct 17 | v0.22.0 to v0.22.4 | 19.7 | 1,585 | 84.5 | 1,527 | 1.870 | 65.8 | 50.4 | 106.7 | 31.0 | 2,333 |
| Oct 20 | none | 19.6 | 1,590 | 83.7 | 1,542 | 1.865 | 65.1 | 50.4 | 111.3 | 30.9 | 2,329 |
| Oct 22 | none | 18.9 | 1,648 | 81.7 | 1,580 | 1.792 | 62.1 | 49.1 | 113.1 | 31.1 | 2,324 |
| Oct 23 | none | 19.1 | 1,639 | 82.3 | 1,568 | 0.014 | 64.6 | 50.9 | 112.5 | 31.2 | 2,328 |
| Oct 23 | v0.26.0, v0.26.1 | 19.4 | 1,613 | 82.0 | 1,574 | 0.014 | 65.8 | 50.5 | 106.9 | 32.1 | 2,326 |
| Oct 26 | none (after v0.26.1) | 18.0 | 1,737 | 77.4 | 1,667 | 0.017 | 60.5 | 53.8 | 112.1 | 34.1 | 2,339 |
| Oct 30 | v0.30.0 | 17.9 | 1,741 | 77.3 | 1,669 | 0.023 | 64.5 | 53.3 | 102.4 | 34.3 | 2,326 |
| Oct 31 | v0.31.0 | 17.7 | 1,763 | 75.6 | 1,707 | 0.021 | 67.1 | 55.2 | 117.6 | 34.1 | 2,318 |
| Oct 31 | v0.32.0 | 17.0 | 1,841 | 74.3 | 1,736 | 0.021 | 66.0 | 57.6 | n/a | 34.2 | 2,300 |
| Nov 2 | v0.33.0 | 16.9 | 1,851 | 72.1 | 1,789 | 0.020 | 71.2 | 56.3 | 113.8 | 34.1 | 2,295 |

**3.05 bpw pack**

| Build date | Public release | Cold 32K first token (s) | Cold 32K prefill (tok/s) | Cold 130K first token (s) | Cold 130K prefill (tok/s) | Re-send 32K first token (s) | Decode 32K code (tok/s) | Decode 32K prose (tok/s) | Decode 4 sessions (tok/s) | Serial decode (tok/s) | GPU clock (MHz) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oct 8 | none | 20.7 | 1,512 | 88.3 | 1,461 | 1.934 | 70.2 | 58.6 | 122.3 | 35.4 | 2,332 |
| Oct 9 | none | 20.5 | 1,523 | 87.6 | 1,472 | 1.921 | 73.3 | 58.0 | 132.0 | 35.4 | 2,326 |
| Oct 11 | none | 20.1 | 1,555 | 85.9 | 1,502 | 1.884 | 70.5 | 58.4 | 129.6 | 35.3 | 2,313 |
| Oct 13 | none | 19.3 | 1,615 | 82.6 | 1,561 | 1.808 | 76.8 | 59.4 | 127.1 | 35.1 | 2,320 |
| Oct 14 | none | 18.7 | 1,666 | 80.7 | 1,600 | 1.735 | 73.2 | 59.0 | 132.4 | 35.3 | 2,313 |
| Oct 17 | v0.22.0 to v0.22.4 | 18.9 | 1,652 | 81.0 | 1,593 | 1.736 | 70.6 | 58.3 | 131.1 | 35.4 | 2,323 |
| Oct 20 | none | 18.8 | 1,666 | 80.2 | 1,609 | 1.727 | 74.0 | 58.4 | 132.4 | 35.5 | 2,315 |
| Oct 22 | none | 19.0 | 1,643 | 81.3 | 1,586 | 1.729 | 72.7 | 58.1 | 130.7 | 35.4 | 2,325 |
| Oct 23 | none | 19.0 | 1,644 | 81.7 | 1,579 | 0.021 | 74.5 | 57.3 | 128.1 | 35.4 | 2,321 |
| Oct 23 | v0.26.0, v0.26.1 | 18.9 | 1,652 | 81.3 | 1,587 | 0.021 | 75.4 | 59.2 | 133.1 | 36.2 | 2,332 |
| Oct 26 | none (after v0.26.1) | 17.4 | 1,793 | 81.7 | 1,579 | 0.014 | 74.8 | 61.0 | 130.8 | 39.1 | 2,316 |
| Oct 30 | v0.30.0 | 16.9 | 1,845 | 74.2 | 1,738 | 0.020 | 70.1 † | 61.5 † | 129.3 † | 39.4 | 2,300 |
| Oct 23 | v0.26.0, v0.26.1 (measured the same night as v0.30.0) † | 18.9 | 1,650 | 81.5 | 1,582 | 0.017 | 74.2 † | 60.7 † | 126.0 † | 36.4 | 2,329 |
| Oct 31 | v0.31.0 | 16.8 | 1,858 | 72.8 | 1,771 | 0.017 | 75.4 | 57.2 | 128.1 | 39.2 | 2,295 |
| Oct 30 | v0.30.0 (measured the same night as v0.31.0) | 16.9 | 1,843 | 74.2 | 1,739 | 0.017 | 76.7 | 59.4 | 127.2 | 39.5 | 2,299 |
| Oct 23 | v0.26.0, v0.26.1 (measured the same night as v0.31.0) | 19.2 | 1,628 | 81.5 | 1,583 | 0.025 | 70.8 | 58.4 | 125.8 | 36.5 | 2,323 |
| Oct 17 | v0.22.0 to v0.22.4 (measured the same night as v0.31.0) | 18.9 | 1,656 | 81.0 | 1,594 | 1.736 | 71.5 | 56.3 | 128.3 | 35.4 | 2,320 |
| Oct 31 | v0.32.0 | 16.7 | 1,867 | 72.4 | 1,783 | 0.023 | 74.0 | 58.9 | 130.2 (1 run) | 39.3 | 2,290 |
| Nov 2 | v0.33.0 | 16.7 | 1,870 | 71.3 | 1,809 | 0.020 | 73.9 | 60.3 | 118.3 | 39.3 | 2,289 |

† In the 3.05 table, the builds from Oct 9 to Oct 26, the row of v0.30.0 and the row of v0.26.0 measured on Oct 31 all ran with a tuned draft head file that is not part of any release. Compare their decode columns with each other only. With the public files, decode values can differ. The rows of Nov 1 to 3 (v0.31.0, v0.32.0, v0.33.0 and the older builds measured on the same nights) ran with the public files only: the tool stops a run if the server log shows a draft head file (`mtp sidecar:`).

The v0.32.0 row (the run of Nov 3) has no 4-session value on the 4.05 pack: one session of each run stopped after 13 tokens. On the 3.05 pack that value is from one run: one session of the second run stopped after 5 tokens.

Notes:

- The ladder rows of v0.32.0 and v0.33.0 ran Nov 3, 2026 on their own builds, with the public files and no tuned draft head file. Both set `CRUCIBLE_DRAFT_HEAD=q2`, `CRUCIBLE_DRAFT_CHAIN=hc8,lead`, `CRUCIBLE_PLE_HOST=1`, `CRUCIBLE_COMPACT_STATE=1` and `CRUCIBLE_PF_LAUNCH_ROWS=16384+128`; the v0.33.0 rows also set `CRUCIBLE_PLE_FETCH=1`. The rows above them did not set the first two words (see the [Changelog](../CHANGELOG.md)).
- The ladder run of Nov 3, 2026 (v0.33.0) gave a valid result for 2 of 2 pack and build pairs (a pair is valid when all of its runs are valid, with no error and no give-up). The GPU clock of the pairs is 2,289 to 2,295 MHz. The v0.32.0 row gave a valid result for 2 of 2 pairs; its GPU clock is 2,290 to 2,300 MHz.
- The 4-session value of v0.32.0 on the 4.05 pack is missing: one session of each run stopped after 13 tokens. On the 3.05 pack one session of the second run stopped after 5 tokens, so the value is from one run. The 4-session value of v0.33.0 is the mean of two runs: 106.3 and 121.4 tok/s on the 4.05 pack, 127.9 and 108.8 tok/s on the 3.05 pack. That row has a wide spread.
- The ladder run of Nov 1 to 2 (v0.31.0) gave a valid result for 5 of 5 pack and build pairs (a pair is valid when all of its runs are valid, with no error and no give-up). The GPU clock of the pairs is 2,295 to 2,323 MHz.
- All 22 pack and build pairs of the run series of Oct 27 to 28 gave a valid result. The harness recorded no error and no give-up.
  The run of Oct 31 gave a valid result for all 3 pack and build pairs (v0.30.0 on both packs, v0.26.0 on the 3.05 pack). Each pair has 2 of 2 valid runs, no error, no give-up, and a GPU clock of 2,300 to 2,333 MHz.
- The v0.26.0 row of Oct 31 (3.05 pack) is the build of the row of Oct 23, measured the same night as v0.30.0 with the same tool and the same draft head file †. Cold 32K prefill is 1,845 tok/s for v0.30.0 against 1,650 tok/s for v0.26.0. Decode at 32K, code, is 70.1 against 74.2 tok/s; a paired run of the same night (see [decode by context length](#decode-by-context-length)) gives 0.98 to 1.01 for v0.30.0 against v0.26.0, so decode on this pack is about equal.
- Decode with 4 sessions on the 4.05 pack is 102.4 tok/s for v0.30.0 against 106.9 tok/s for v0.26.0 (row of Oct 23), 4% lower. The two runs of v0.30.0 gave 98.3 and 106.6 tok/s. We have not found a cause and we do not claim a change.
- The GPU clock is within 1.5% for all builds of a pack (the v0.30.0 row: 2,326 and 2,300 MHz), so the clock does not explain the differences.
- Two runs per value is a small sample. Decode with 1 session changes between runs and between prompts, because the draft head
  predicts some text better than other text. On the 4.05 code row, the 11 builds span 60.5 to 66.9 tok/s. A difference of that
  size is not a result. Cold prefill and the re-send row move less.
- The 3.05 build of Oct 26 uses the server settings of the build of Oct 23, because no 3.05 profile existed for it.
- Cold prefill at 32K on the 4.05 pack went from 1,458 tok/s (Oct 8 build) to 1,737 tok/s (Oct 26 build) and to 1,741 tok/s (v0.30.0). The v0.30.0 run uses prefill launches of 8,192 rows
  (`CRUCIBLE_PF_LAUNCH_ROWS=8192+128`), as the earlier rows do. The default of the v0.30.0 engine is 16,384 rows; see the [Changelog](../CHANGELOG.md).
  The first token of a re-sent 32K prompt went from 1.8 to 2.0 s (builds before Oct 23) to 0.014 to 0.021 s (builds from Oct 23). The conversation
  cache of those builds restores a prompt that it holds in full.
- The build of Oct 26 reads lower than the build of Oct 23 on the 4.05 code decode row at 32K (60.5 against 65.8 tok/s). The paired run of Oct 29
  answers it: the build of Oct 26 decodes 65.3 tok/s at 32K (4 samples), v0.26.0 58.4 and v0.22.0 64.6. The reply text and the tokens per verify pass are equal, and two low samples of v0.26.0 explain its median. The ladder row is a single run of a different prompt. See [decode by context length](#decode-by-context-length).

## Prefill by context length

Cold prompts of 32K to 250K tokens, one request at a time, through the server in the daily layout (4 sessions of 262,144
tokens, image input on). Each point is the median of 4 runs (v0.22.0 and v0.26.0, measured Oct 28 to 29, 2026) or of 2 runs (v0.30.0, measured Oct 31, 2026, v0.31.0, measured Nov 1 to 2, 2026, and v0.32.0 and v0.33.0, measured Nov 3, 2026). Every run has its own first line, so no cache has seen the prompt.
Lines: v0.22.0 purple, v0.26.0 teal, v0.30.0 orange, v0.31.0 yellow, v0.32.0 blue, v0.33.0 green. On the 3.05 pack the lines of v0.26.0 and v0.30.0 are from Nov 1 to 2 (v0.30.0 on Nov 1), the line of v0.31.0 is from the repeat of the morning of Nov 2 (see the notes under [Decode by context length](#decode-by-context-length)), the lines of v0.32.0 and v0.33.0 are from Nov 3, and the line of v0.22.0 is from Oct 28 to 29 (prefill does not use the draft head file). The v0.32.0 and v0.33.0 lines set `CRUCIBLE_DRAFT_HEAD=q2`, `CRUCIBLE_DRAFT_CHAIN=hc8,lead` and `CRUCIBLE_PF_LAUNCH_ROWS=16384+128`; the v0.33.0 lines also set `CRUCIBLE_PLE_FETCH=1`; the other lines did not set the first two, and the 4.05 lines of the other builds used 8,192 launch rows.

**4.05 bpw pack**

```mermaid
%%{init: {"theme": "base", "themeVariables": {"xyChart": {"backgroundColor": "#0b0f14", "titleColor": "#e6edf3", "xAxisLabelColor": "#c9d1d9", "yAxisLabelColor": "#c9d1d9", "xAxisTitleColor": "#c9d1d9", "yAxisTitleColor": "#c9d1d9", "xAxisLineColor": "#3b4552", "yAxisLineColor": "#3b4552", "xAxisTickColor": "#3b4552", "yAxisTickColor": "#3b4552", "plotColorPalette": "#6f42c1, #1abc9c, #f78166, #ffe083, #58a6ff, #3fb950"}}}}%%
xychart-beta
    title "Prefill (tokens/s)"
    x-axis ["32k", "64k", "128k", "192k", "250k"]
    y-axis "tokens/s" 1300 --> 1900
    line [1578, 1564, 1526, 1490, 1416]
    line [1626, 1604, 1567, 1526, 1448]
    line [1700, 1701, 1664, 1624, 1536]
    line [1749, 1754, 1723, 1683, 1576]
    line [1808, 1801, 1760, 1723, 1592]
    line [1830, 1814, 1752, 1692, 1622]
```

**3.05 bpw pack**

```mermaid
%%{init: {"theme": "base", "themeVariables": {"xyChart": {"backgroundColor": "#0b0f14", "titleColor": "#e6edf3", "xAxisLabelColor": "#c9d1d9", "yAxisLabelColor": "#c9d1d9", "xAxisTitleColor": "#c9d1d9", "yAxisTitleColor": "#c9d1d9", "xAxisLineColor": "#3b4552", "yAxisLineColor": "#3b4552", "xAxisTickColor": "#3b4552", "yAxisTickColor": "#3b4552", "plotColorPalette": "#6f42c1, #1abc9c, #f78166, #ffe083, #58a6ff, #3fb950"}}}}%%
xychart-beta
    title "Prefill (tokens/s)"
    x-axis ["32k", "64k", "128k", "192k", "250k"]
    y-axis "tokens/s" 1300 --> 2000
    line [1661, 1640, 1607, 1580, 1494]
    line [1598, 1601, 1567, 1530, 1448]
    line [1799, 1767, 1722, 1677, 1589]
    line [1846, 1824, 1795, 1755, 1644]
    line [1828, 1802, 1761, 1731, 1620]
    line [1855, 1840, 1807, 1767, 1648]
```

| Pack | Build | 32k | 64k | 128k | 192k | 250k |
|---|---|---:|---:|---:|---:|---:|
| 4.05 | v0.22.0 | 1,578 | 1,564 | 1,526 | 1,490 | 1,416 |
| 4.05 | v0.26.0 | 1,626 | 1,604 | 1,567 | 1,526 | 1,448 |
| 4.05 | v0.30.0 | 1,700 | 1,701 | 1,664 | 1,624 | 1,536 |
| 4.05 | v0.31.0 | 1,749 | 1,754 | 1,723 | 1,683 | 1,576 |
| 4.05 | v0.32.0 | 1,808 | 1,801 | 1,760 | 1,723 | 1,592 |
| 4.05 | v0.33.0 | 1,830 | 1,814 | 1,752 | 1,692 | 1,622 |
| 3.05 | v0.22.0 | 1,661 | 1,640 | 1,607 | 1,580 | 1,494 |
| 3.05 | v0.26.0 | 1,598 | 1,601 | 1,567 | 1,530 | 1,448 |
| 3.05 | v0.30.0 | 1,799 | 1,767 | 1,722 | 1,677 | 1,589 |
| 3.05 | v0.31.0 | 1,846 | 1,824 | 1,795 | 1,755 | 1,644 |
| 3.05 | v0.32.0 | 1,828 | 1,802 | 1,761 | 1,731 | 1,620 |
| 3.05 | v0.33.0 | 1,855 | 1,840 | 1,807 | 1,767 | 1,648 |

Prefill falls 9% to 12% from 32K to 250K on v0.22.0, v0.26.0 and v0.30.0, and 10% on the 4.05 pack and 11% on the 3.05 pack for v0.31.0, 12% on the 4.05 pack and 11% on the 3.05 pack for v0.32.0, and 11% on both packs for v0.33.0. The 4 runs of one point of v0.22.0 and v0.26.0 differ by 2% or less on the 4.05 pack; the 2 runs of v0.30.0 differ by 2.2% or less (4.05 at 32K: 1,681 and 1,718).
On the 3.05 pack they differ by 5% or less, except one low run (1,379 tok/s, v0.26.0 at 64K). The median ignores it.

The ranges against v0.32.0 in the README up to v0.37.0 ([earlier releases](#earlier-releases)) use these values of v0.32.0 (32K to 250K; both packs measured Nov 3, 2026): prefill on the 4.05 pack 1,808, 1,801, 1,760, 1,723, 1,592 tok/s, on the 3.05 pack 1,828, 1,802, 1,761, 1,731, 1,620 tok/s.

## Decode by context length

One request at a time, through the server in the daily layout (4 sessions of 262,144 tokens, image input on, speculative decoding on,
balanced power profile). Each unit is one context of 32K to 250K tokens in one run: a cold prompt (content 1), then a new question on the same context
(content 2; the cache holds the context). Every build got the same prompts and the same questions (the first line holds the run and the
depth, never the build). One sample is one reply of 512 tokens; decode tok/s = (completion tokens - 1) / (last chunk time - first chunk time).
2 runs per build and depth. v0.22.0 and v0.26.0 were measured Oct 29, 2026 (4.05 from 17:04, 3.05 until 22:52); v0.30.0 was measured Oct 31, 2026; v0.31.0 was measured Nov 1, 2026 on the 4.05 pack and on the morning of Nov 2 on the 3.05 pack (a repeat, see the notes below); the 3.05 lines of v0.26.0 and v0.30.0 were measured Nov 1 to 2 (v0.30.0 on Nov 1; public files, no tuned draft head file); v0.32.0 and v0.33.0 were measured Nov 3, 2026 on both packs (public files, no tuned draft head file; the options `CRUCIBLE_DRAFT_HEAD=q2` and `CRUCIBLE_DRAFT_CHAIN=hc8,lead` and 16,384 launch rows set; v0.33.0 also set `CRUCIBLE_PLE_FETCH=1`).
Lines: v0.22.0 purple, v0.26.0 teal, v0.30.0 orange, v0.31.0 yellow, v0.32.0 blue, v0.33.0 green.

For v0.22.0 and v0.26.0 (run of Oct 29), a third question in each unit gave a 10-token reply, so it is invalid and gave no decode number. Every point of these two builds has at most 4 samples
(2 runs x 2 questions). Replies that ended early (341 or 485 tokens on the 4.05 pack, 10 tokens twice on the 3.05 pack) and requests without a clock sample
(13 of 30 second questions on the 3.05 pack, at 32K, 64K and some at 192K) are dropped, so those points have fewer samples.
For v0.30.0 (run of Oct 31), the third question gave a valid reply in all units, so a point has at most 6 samples (2 runs x 3 questions). A short reply (10 tokens) was dropped:
2 of 30 requests on the 4.05 pack and 6 of 30 on the 3.05 pack. The runs of v0.31.0 and the v0.30.0 run of Nov 1 dropped the same number of requests (2 of 30 on the 4.05 pack, 6 of 30 on the 3.05 pack). The v0.32.0 and v0.33.0 runs dropped the same number of requests by the same rule (2 of 30 on the 4.05 pack, 6 of 30 on the 3.05 pack, all short replies); the n of each point says how many samples remain. No request lacked a clock sample. The ratios below use only the questions that both builds answered.

**4.05 bpw pack**

```mermaid
%%{init: {"theme": "base", "themeVariables": {"xyChart": {"backgroundColor": "#0b0f14", "titleColor": "#e6edf3", "xAxisLabelColor": "#c9d1d9", "yAxisLabelColor": "#c9d1d9", "xAxisTitleColor": "#c9d1d9", "yAxisTitleColor": "#c9d1d9", "xAxisLineColor": "#3b4552", "yAxisLineColor": "#3b4552", "xAxisTickColor": "#3b4552", "yAxisTickColor": "#3b4552", "plotColorPalette": "#6f42c1, #1abc9c, #f78166, #ffe083, #58a6ff, #3fb950"}}}}%%
xychart-beta
    title "Decode (tokens/s)"
    x-axis ["32k", "64k", "128k", "192k", "250k"]
    y-axis "tokens/s" 50 --> 80
    line [64.6, 56.1, 57.3, 54.0, 58.1]
    line [58.4, 55.4, 53.8, 53.9, 57.9]
    line [68.4, 66.1, 63.3, 61.9, 61.2]
    line [69.0, 66.6, 63.9, 62.9, 61.9]
    line [71.8, 68.6, 66.8, 64.7, 64.3]
    line [71.7, 68.8, 66.9, 64.7, 62.2]
```

**3.05 bpw pack** (public files, no tuned draft head file; there is no v0.22.0 line, because its 3.05 run of Oct 29 used the tuned file)

```mermaid
%%{init: {"theme": "base", "themeVariables": {"xyChart": {"backgroundColor": "#0b0f14", "titleColor": "#e6edf3", "xAxisLabelColor": "#c9d1d9", "yAxisLabelColor": "#c9d1d9", "xAxisTitleColor": "#c9d1d9", "yAxisTitleColor": "#c9d1d9", "xAxisLineColor": "#3b4552", "yAxisLineColor": "#3b4552", "xAxisTickColor": "#3b4552", "yAxisTickColor": "#3b4552", "plotColorPalette": "#1abc9c, #f78166, #ffe083, #58a6ff, #3fb950"}}}}%%
xychart-beta
    title "Decode (tokens/s)"
    x-axis ["32k", "64k", "128k", "192k", "250k"]
    y-axis "tokens/s" 60 --> 80
    line [73.2, 70.3, 71.0, 67.4, 66.4]
    line [74.0, 71.2, 71.0, 68.8, 66.5]
    line [73.8, 71.0, 70.9, 68.8, 66.7]
    line [75.7, 72.5, 71.8, 69.6, 67.3]
    line [77.0, 74.0, 73.9, 71.2, 69.1]
```

Median decode tok/s (n = samples in the median):

| Pack | Build | 32k | 64k | 128k | 192k | 250k |
|---|---|---:|---:|---:|---:|---:|
| 4.05 | v0.22.0 | 64.6 (n=4) | 56.1 (n=3) | 57.3 (n=4) | 54.0 (n=3) | 58.1 (n=4) |
| 4.05 | v0.26.0 | 58.4 (n=4) | 55.4 (n=3) | 53.8 (n=4) | 53.9 (n=3) | 57.9 (n=4) |
| 4.05 | v0.30.0 | 68.4 (n=6) | 66.1 (n=5) | 63.3 (n=6) | 61.9 (n=5) | 61.2 (n=6) |
| 4.05 | v0.31.0 | 69.0 (n=6) | 66.6 (n=5) | 63.9 (n=6) | 62.9 (n=5) | 61.9 (n=6) |
| 4.05 | v0.32.0 | 71.8 (n=6) | 68.6 (n=5) | 66.8 (n=6) | 64.7 (n=5) | 64.3 (n=6) |
| 4.05 | v0.33.0 | 71.7 (n=6) | 68.8 (n=5) | 66.9 (n=6) | 64.7 (n=5) | 62.2 (n=6) |
| 3.05 | v0.26.0 | 73.2 (n=4) | 70.3 (n=4) | 71.0 (n=6) | 67.4 (n=5) | 66.4 (n=5) |
| 3.05 | v0.30.0 | 74.0 (n=4) | 71.2 (n=4) | 71.0 (n=6) | 68.8 (n=5) | 66.5 (n=5) |
| 3.05 | v0.31.0 | 73.8 (n=4) | 71.0 (n=4) | 70.9 (n=6) | 68.8 (n=5) | 66.7 (n=5) |
| 3.05 | v0.32.0 | 75.7 (n=4) | 72.5 (n=4) | 71.8 (n=6) | 69.6 (n=5) | 67.3 (n=5) |
| 3.05 | v0.33.0 | 77.0 (n=4) | 74.0 (n=4) | 73.9 (n=6) | 71.2 (n=5) | 69.1 (n=5) |

The decode ranges against v0.32.0 in the README up to v0.37.0 ([earlier releases](#earlier-releases)) use these values of v0.32.0 (32K to 250K; same runs as above): decode on the 4.05 pack 71.8, 68.6, 66.8, 64.7, 64.3 tok/s, on the 3.05 pack 75.7, 72.5, 71.8, 69.6, 67.3 tok/s.

The 3.05 lines were measured on Nov 1 to 3 (v0.32.0 and v0.33.0: Nov 3) with the public files only. The tool stops a run if the server log shows a draft head file (`mtp sidecar:`). The 3.05 decode lines of the earlier releases (Oct 29 and Oct 31) used a tuned draft head file that is not part of any release, so they are not in this table and do not compare with it. The older 3.05 rows of the [release ladder](#release-ladder) marked † are the same.

- Clock: the decode clock median is 2,765 to 2,884 MHz (4.05) and 2,762 to 2,808 MHz (3.05); every valid request ran with the balanced profile and above 2,200 MHz.
- The 3.05 line of v0.31.0 is a repeat. The first run of that unit (Nov 1) stopped when a drive temperature guard fired, and its second run, after the restart, read 14% to 18% lower than v0.30.0 with a lower GPU power draw. We treated that as a measurement fault, kept its files, and ran the whole unit again on Nov 2 with the same tool, prompts and build. The repeat has two runs that agree: against v0.30.0 of Nov 1, run 1 gives -0.5% to +0.4% and run 2 gives -0.3% to +0.2%. The line in the chart and the table is the repeat.
- Same text (run of Oct 29): in all paired requests the reply sha256 was equal across builds, and the tokens per verify pass ratio to v0.26.0 was 1.000 at every depth.
  The decode ratio is therefore a speed ratio. Median ratio v0.30.0 / v0.26.0 on the 4.05 pack (32K to 250K): 1.196, 1.068, 1.075, 1.061, 1.062. For v0.30.0 (run of Oct 31) the same holds in all 18 paired requests on the 4.05 pack (against v0.26.0 of Oct 29); the ratios use the questions that both builds answered. Each paired request had the same prompt token count in both builds. The 3.05 ratios of the runs of Oct 29 and Oct 31 are not repeated here, because those runs used the tuned draft head file †.
  v0.22.0 / v0.26.0 on the 4.05 pack: 1.122, 1.005, 1.012, 1.005, 1.005.
- v0.26.0 on the 4.05 pack read low in run 1 at 32K (cold 47.2 and second question 51.6 tok/s; v0.22.0 and the build of Oct 26 62.9 to 64.7), and on the cold prompt at 64K (55.4; the others 63.4 and 64.0) and 128K (52.9; the others 60.2 and 60.3). Run 2 read 65.2 and 67.1 at 32K. The 1.133 ratio at 32K comes from run 1. From run 2 alone the ratio is 1.01.
  The cause is not found. The medians above include these samples.
- Decode falls with context: about 65 tok/s at 32K to 58 tok/s at 250K on 4.05 (v0.22.0 and v0.26.0; v0.30.0: 68 to 61 tok/s). The values of the 3.05 pack are in the table above. The draft head accepts more tokens on some contexts than on others
  (tokens per verify pass 2.5 to 3.5 on 4.05), so the curve is not smooth.

## One new prompt in 4 sessions

v0.38.1 sets `CRUCIBLE_EXACT_RESUME=1` and `CRUCIBLE_TWIN=1` in the release settings. When several sessions send the
same new prompt, one session prefills it and the others copy its state. Each session gets the tokens of the prompt alone.

| New prompt | Without the two settings | With the two settings |
|---|---:|---:|
| 32,768 tokens | 79.48 s | 17.39 s |
| 100,000 tokens | 228.85 s | 54.92 s |

Each value is the time to the first token of the last of 4 sessions that send the prompt at the same time, the mean of
4 runs. Method: Nov 19, 2026, the v0.38.0 engine, the 4.05 pack, balanced power profile (GPU clock 2,305 to 2,327 MHz),
4 pairs in the order AB, BA, BA, AB. In both arms the 4 sessions gave the tokens of a control run of the prompt alone.
The v0.38.1 engine did not run this test.

## Power profile

The machine has a balanced and a performance power profile. Cold prefill at 32K, Oct 26, 2026 (2 rounds, median; Halogen 0.18.14, Gufo 0.22.0; newer versions of both exist and were not measured):

| Engine | Balanced (tok/s) | Performance (tok/s) |
|---|---:|---:|
| Halogen 0.18.14 | 1,938 | 2,121 |
| Gufo 0.22.0 | 1,693 | 1,843 |
| Crucible | 1,614 | 1,870 |

Caution (Nov 14, 2026): the Gufo 0.22.0 binary was our own build, and a large part of its GPU code was compiled without
compiler optimization. Its values can be lower than those of a build with the flags of the Gufo authors. See [Rivals](RIVALS.md).

The balanced Crucible value is from the run of Oct 23 to 24. The performance Crucible value is from a later build of Oct 25.
The gain of Crucible is therefore not only the profile. Halogen and Gufo ran the same binaries in both profiles:
their gain is about 9%. All values in the README tables use the balanced profile unless the row says otherwise.

## Hardware ceilings

The test system has a Ryzen AI Max+ 395, Radeon 8060S (gfx1151), 128 GB shared LPDDR5X-8000.
Its measured ceilings are **245.5 GB/s cold reads** and **48.2 TFLOPS f16 WMMA**.
See [chip calibration](CALIBRATION.md).

These rows are engine benchmarks measured on 2026-10-03 and 2026-10-04. They are not measured again for v0.26.0. They compare the engine with the hardware.
**Serial decode** makes one token for each forward pass, without speculative decoding. Daily use has
speculative decoding on: see [What it is like to use](#what-it-is-like-to-use).

| Workload | Measured rate | Hardware ceiling | Percent of ceiling | Runs | Date |
|---|---:|---:|---:|---:|---|
| Serial decode, 3.05 bpw | 38.79 tok/s | 53.19 tok/s | 72.9% | 2 | 2026-10-04 |
| Serial decode, 4.05 bpw | 33.71 tok/s | 45.84 tok/s | 73.5% | 2 | 2026-10-04 |
| MTP, two drafts, 3.05 bpw | 68.02 tok/s | acceptance-dependent | n/a | 1 | 2026-10-03 |
| 4,096-token prefill, 3.05 bpw | 1,566.2 tok/s | 2,310 tok/s | 67.8% | 2 | 2026-10-04 |
| 16,384-token prefill, 3.05 bpw | 1,526.9 tok/s | 2,310 tok/s | 66.1% | 2 | 2026-10-04 |
| 4,096-token prefill, 4.05 bpw | 1,511.3 tok/s | 2,289 tok/s | 66.0% | 2 | 2026-10-04 |
| 16,384-token prefill, 4.05 bpw | 1,493.1 tok/s | 2,289 tok/s | 65.2% | 2 | 2026-10-04 |
| Eight streams in total, 3.05 bpw | 104.24 tok/s | no single ceiling | n/a | 1 | 2026-10-03 |
| Eight streams in total, 4.05 bpw | 90.83 tok/s | no single ceiling | n/a | 1 | 2026-10-03 |

The serial ceiling is the weight-read ceiling: 4.615 GB of logical weight reads for each token at
3.05 bits per weight, and 5.356 GB at 4.05 bits per weight.
The prefill ceiling is an estimate for a 4,096-token prompt with EXL3 trellis decode in the current
data path.
The percentage is a model ratio. It is not a measured GPU utilization.
Prefill timing ends at the first target ID. It excludes model load, tokenization, queue time, and
HTTP transport.

## Earlier releases

The speed section of the README up to v0.37.0 had two tables of the release ladder, one column for each release from
v0.22.0 to v0.34.0. Their values are in [History](HISTORY.md), which is made from [results.tsv](results.tsv). A note marks
each value that does not come from the ladder run. The method and the notes of that section follow, with no change to
their text.

### Method and notes

The tables below show the v0.34.0 release, measured Nov 7, 2026. This is v0.37.0. Its default configuration (4 sessions of 262,144 tokens) has no column of its own in these tables. The long configurations that v0.37.0 adds are in [Long context](LONG_CONTEXT.md). The v0.34.0 column was measured Nov 7, 2026 on a build of v0.34.0 (it differs from the release engine in the version text only), balanced power profile (GPU clock 2,303 MHz on the 4.05 pack and 2,292 MHz on the 3.05 pack), with the public files and the six words listed below. The charts and the by-length text below still show the v0.33.0 release, because no chart run was made for v0.34.0. The tables hold the release ladder of each release, one column each. The 4.05 code value of the v0.34.0 column is the ladder row; the older columns take that row from the decode chart. The v0.33.0 column was measured Nov 3, 2026 on the v0.33.0 build, balanced power profile (GPU clock 2,289 to 2,295 MHz). The v0.32.0 column is the ladder run of Nov 3, 2026 on the v0.32.0 build. The 4-session row of that column has no value on the 4.05 pack: one session of each run stopped early. On the 3.05 pack it is from one of the two runs, for the same reason. The numbers of v0.32.0 in the text and in the charts come from the runs by context length. Those runs were measured Nov 3, 2026. The vision loader fix of v0.32.0 came after these runs; it changes only the vision load path, not prefill or decode.
In the tables, each value is the median of 2 runs (the v0.34.0 column: 2 runs, A and B). The server ran 4 sessions of 262,144 tokens with image input and speculative decoding (MTP)
on, as in daily use, with the public files and no tuned draft head file. The v0.34.0, v0.33.0 and v0.32.0 runs set two options that are unset in the engine itself: `CRUCIBLE_DRAFT_HEAD=q2` and `CRUCIBLE_DRAFT_CHAIN=hc8,lead` (see the [Changelog](../CHANGELOG.md)); the earlier runs did not. They change the drafts only, and the verify pass checks every draft. `./crucible start` and the [Docker](DOCKER.md) run line set these two words. They also set `CRUCIBLE_PLE_HOST=1` and `CRUCIBLE_COMPACT_STATE=1`, which are part of the measured configuration. The v0.34.0 and v0.33.0 runs also set `CRUCIBLE_PLE_FETCH=1`, a host read hint for the PLE table; the v0.32.0 runs did not. `./crucible start` and the Docker run line set all six words of this paragraph, with 4 streams of 262,144 tokens, `--conversation-cache-mib 9700` and `--host-reserve-mib 11264`. If you start the engine or `python -m server` yourself with none of them (no `CRUCIBLE_DRAFT_HEAD` and no `CRUCIBLE_DRAFT_CHAIN`), we expect decode as in v0.31.0; we did not measure that. `python -m server` alone keeps the conversation cache off (`--conversation-cache-mib 0`): every follow-up turn then prefills the whole conversation again, and the server prints a notice at start. The v0.34.0, v0.33.0 and v0.32.0 runs used prefill launches of 16,384 rows (`CRUCIBLE_PF_LAUNCH_ROWS=16384+128`, the default of the engine; the service sets it by name); the earlier columns used the settings of their own time (4.05 pack: 8,192 rows; 3.05 pack: 16,384 rows for v0.31.0 and v0.30.0, 8,192 rows for v0.26.0 and v0.22.0). Every row uses prompts that no
cache has seen, except the re-send row. The v0.32.0, v0.31.0, v0.30.0, v0.26.0 and v0.22.0 columns are earlier releases, measured with the same tool (4.05 pack: v0.32.0 on Nov 3, v0.31.0 on Nov 1, v0.30.0 on Oct 31, 2026, the other two in the run series of Oct 27 to 28, 2026; 3.05 pack: v0.33.0 and v0.32.0 on Nov 3, the others on Nov 1 to 2,
2026, with the public files and no tuned draft head file). What changed since v0.32.0 is in the [Changelog](../CHANGELOG.md).

Two runs per cell is a small sample. Against v0.33.0, the cold prefill rates of the v0.34.0 column are within 1.1% on both packs (the 4.05 pack reads 1.1% lower at 32K, and the two runs of that cell differ by 1.1%), decode with 4 sessions reads 3.9% higher on the 4.05 pack and 9.0% higher on the 3.05 pack, and serial decode is within 0.5%. Decode with 1 session changes between runs and between prompts, because the draft head predicts some text better than other text. In the run series of Oct 27 to 28, 11 builds span 60.5 to 66.9 tok/s on the 4.05 code row, so a difference of that size in the decode rows is not a result. The cold prefill rows and the re-send row move less. The 4.05 code row
comes from the decode chart (v0.22.0 and v0.26.0 Oct 29, v0.30.0 Oct 31, v0.31.0 Nov 1, v0.32.0 and v0.33.0 Nov 3). Against v0.32.0 in the runs by context length (same tool and prompts; v0.32.0 measured Nov 3, v0.33.0 on Nov 3, see
[Results](#decode-by-context-length)), the prefill rate of v0.33.0 changes by -1.8% to +1.9% on the 4.05 pack and by +1.5% to +2.6% on the 3.05 pack, per context length from 32K to 250K (ratio of the medians),
and the decode rate changes by -3.2% to +0.4% on the 4.05 pack and by +1.7% to +2.9% on the 3.05 pack. On the 4.05 pack the change is not the same at each length: prefill reads 1.2% higher at 32K and 1.8% lower at 192K, and decode reads equal at 32K (+0.1%) and 3.2% lower at 250K. The two runs are on the same day but not in one session, so a part of the difference is the clock and the load. We report the ranges and do not claim a gain or a loss on that pack. On the 3.05 pack the gain holds at every length. Decode with 4
sessions on the 4.05 pack reads 117.6 tok/s for v0.31.0 (Nov 1), 102.4 for v0.30.0 (Oct 31; the two runs gave 98.3 and 106.6) and 106.9 for v0.26.0; this row varies between runs, so a difference of one table value is not a result by itself. All 3.05 columns ran with the public files and no tuned draft head file. The v0.32.0 column on the 4.05 pack has no 4-session value: one session of each run stopped after 13 tokens. On the 3.05 pack one session of the second run stopped after 5 tokens, so that value is from one run. All values use the balanced power profile; the performance profile gives
other prefill rates ([Rivals](RIVALS.md#the-power-profile-run-of-oct-26-2026)). More data, the method and the older tables are in [Results](#release-ladder).

**Prefill by context length, 4.05 bpw pack** (tokens per second, median of 4 runs per point for v0.22.0 and v0.26.0, run of Oct 28 to 29;
2 runs per point for v0.30.0, run of Oct 31, for v0.31.0, run of Nov 1, for v0.32.0, run of Nov 3, and for v0.33.0, run of Nov 3, 2026). Lines: v0.22.0 purple, v0.26.0 teal, v0.30.0 orange, v0.31.0 yellow, v0.32.0 blue, v0.33.0 green.

**Decode by context length, 4.05 bpw pack** (tokens per second, median of up to 4 samples for v0.22.0 and v0.26.0, up to 6 for v0.30.0, v0.31.0 and v0.32.0; v0.22.0 and v0.26.0 from the run of
Oct 29, 2026, v0.30.0 from the run of Oct 31, 2026, v0.31.0 from the run of Nov 1, 2026, v0.32.0 and v0.33.0 from the runs of Nov 3, 2026; v0.22.0 purple, v0.26.0 teal, v0.30.0 orange, v0.31.0 yellow, v0.32.0 blue, v0.33.0 green).

All 5 builds got the same prompts. On the same prompts and the same reply text, v0.30.0 decodes 1.06 to 1.08 times as fast as v0.26.0 from 64K to 250K, and 1.07 times at 32K in run 2 (1.20 with run 1, in which v0.26.0 read low). The v0.30.0, v0.31.0 and v0.32.0 lines hold up to 6 samples per point; the other two hold up to 4. The v0.32.0 run set the options named above (draft head, draft chain, launch rows); the others did not. v0.26.0 read low in run 1 at 32K (47.2 and 51.6 tok/s, the others 62.9
to 64.7); the cause is not found. The third question of each unit of the run of Oct 29 was invalid (a 10-token reply, no decode
number). The 3.05 chart and the data are in [Results](#decode-by-context-length).

## Measurement details

- **The release-run tables of v0.22.0** ([history of earlier tables](#history-of-earlier-tables)): the median of 9 runs (3.05, Oct 18 to 19, 2026) and of 5 runs (4.05, Oct 17 to
  19, 2026) with the v0.22.0 build, and the daily server settings (four sessions, image input on).
  First token and prefill are the median of two cold requests in each run. Prefill tok/s is the prompt tokens
  divided by the time to the first token, so it includes the server path. Decode is one session in a
  five-turn agent conversation (code, tool, sampled code, thinking, prose). The code and prose columns are
  the tokens per second of those turns, from the first to the last token. The runs measured cold prefill at
  32K and 130K, and decode at 4K, 32K and 100K.
- **v0.26.0 against v0.22.0:** each run starts its own server with the server code of its own release, with 4 sessions
  of 262,144 tokens, image input on and MTP on (off for the serial row). The conversation cache is 9,700 MiB for the
  4.05 pack and 25,600 MiB for the 3.05 pack. The prompts are one synthetic coding conversation, with CPython library
  files as tool results. Both engines get the same text. Every long prompt has its own first line, so no cache has seen
  it. Serial decode: one code prompt, 257 tokens, the median of 2 runs. Cold prefill at 32K: the median of 5 cold
  prompts. Cold prefill at 130K: one cold prompt. Prefill speed is the prompt tokens divided by the time to the first
  token. Decode at 32K with 1 session: the code turn and the prose turn that follow the cold prompt, as the tokens
  minus 1, divided by the time from the first to the last chunk. Decode with 4 sessions: 4 sessions with different
  prompt starts, one code turn at the same time, in the window in which all 4 decode. Re-send: the same 32K request
  sent again after the cold one, the median of 3. Each pack ran 5 pairs. A pair is one run of each engine, one after
  the other. The pairs run in the order AB, BA, AB, BA, AB. A pair was run again when its GPU clock median was below
  2,200 MHz or its disk wait was high. Each cell is the median of the pairs.
- **Four sessions:** the total rate while all four sessions decode at the same time, and the median rate of each
  session.
- **Follow-up turns:** the runs send a re-send and a 4K extension of each cold prompt. The older values
  are medians of real turns in cached conversations, from the request log of our own server in daily use (2026-10-13 to
  15), by the number of new tokens. The fit of about 0.19 s plus about
  1 ms for each new token is for the engine prefill time of these turns.
- **Real use:** the turn statistics of our own server in daily use for 2026-10-12. They hold numbers only, no text.
- **Prefill in this source:** this source adds a faster MoE kernel pair for the 3.05 bpw pack. In A/B pairs on
  2026-10-14, with the engine profiler on, prefill went from 1,595 tok/s to 1,630 tok/s at
  32K, and from 1,547 tok/s to 1,580 tok/s at 128K. The A/B pairs measure this gain
  alone; the release-run tables of v0.22.0 include it with the other changes.
- **The 3.05 bpw pack** (less memory, fewer weight bytes for each token): the first release-run table of v0.22.0 gives the
  median of 9 runs. In the older decode test of 2026-10-13, with an older build, one session decoded at 77 tok/s to
  79 tok/s on code and 60 tok/s to 67 tok/s on prose, from 1K to
  128K. Four sessions at 32K gave 130 tok/s in total on code. That test used a single
  synthetic request and not an agent conversation, so its rates are not comparable with the table at the top.
  The draft head gave 3.3 to 3.6 accepted tokens for each forward pass on
  code, and 2.4 to 2.7 on prose. In the head-to-head run of 2026-10-14,
  the first token of a cold prompt came after 20.4 s at 32K and 82.8 s at
  130K.

**Run-to-run spread (Crucible).** Engine v0.22.0, measured Oct 17 to 19, 2026 (4.05) and Oct 18 to 19, 2026 (3.05). Each value is the median of the runs that measured the row. The range is
the lowest to the highest run, with the number of runs.

| Row | Crucible 4.05 | Crucible 3.05 |
|---|---|---|
| Cold 32K, first token (s) | 21.04 (20.67 to 21.29; n 5) | 20.06 (19.91 to 20.22; n 9) |
| Cold 32K, prefill (tok/s) | 1,561 (1,543 to 1,589; n 5) | 1,638 (1,625 to 1,650; n 9) |
| Cold 130K, first token (s) | 83.90 (83.69 to 84.66; n 5) | 80.63 (80.36 to 81.18; n 9) |
| Cold 130K, prefill (tok/s) | 1,550 (1,536 to 1,554; n 5) | 1,613 (1,602 to 1,619; n 9) |
| Decode 4K, 1 session, code (tok/s) | 64.9 (64.6 to 65.0; n 5) | 70.7 (70.6 to 70.8; n 9) |
| Decode 32K, 1 session, code (tok/s) | 57.6 (57.5 to 57.8; n 5) | 72.0 (71.7 to 72.1; n 9) |
| Decode 100K, 1 session, code (tok/s) | 57.6 (56.8 to 57.7; n 5) | 75.3 (74.9 to 75.5; n 8) |
| Decode 4K, 1 session, prose (tok/s) | 52.7 (52.4 to 52.7; n 5) | 56.5 (56.4 to 56.5; n 9) |
| Decode 32K, 1 session, prose (tok/s) | 50.2 (49.9 to 50.2; n 5) | 58.4 (58.3 to 58.5; n 9) |
| Decode 100K, 1 session, prose (tok/s) | 49.6 (49.1 to 49.8; n 5) | 55.0 (54.9 to 55.1; n 8) |
| Decode 4K, 4 sessions, each / total (tok/s) | 25.6 / 109.0 (24.5 to 26.5 / 107.6 to 112.1; n 5) | 29.0 / 128.2 (27.5 to 30.8 / 125.0 to 134.4; n 9) |
| Decode 32K, 4 sessions, each / total (tok/s) | 24.1 / 109.0 (23.9 to 25.1 / 106.2 to 113.4; n 5) | 28.5 / 131.8 (27.5 to 29.2 / 128.6 to 135.8; n 9) |
| Decode 100K, 4 sessions, each / total (tok/s) | 22.4 / 96.9 (21.7 to 23.1 / 95.5 to 101.4; n 5) | 27.0 / 119.5 (25.8 to 27.8 / 116.7 to 122.4; n 8) |
| 32K, 4 sessions, shared prompt start, each / total (tok/s) | 11.4 / 105.5 (11.3 to 11.6 / 101.5 to 110.0; n 5) | 12.7 / 128.4 (12.6 to 12.9 / 122.9 to 131.9; n 9) |
| 4 sessions extend a 32K prompt, tokens / wall (tok/s) | 70.8 (68.9 to 71.1; n 5) | 79.6 (76.4 to 82.7; n 9) |
| 4 sessions extend a 32K prompt, first token (s) | 7.64 (7.59 to 8.38; n 5) | 7.17 (7.12 to 7.92; n 9) |
| 32K + 4K new tokens, first token (s) | 3.31 (2.70 to 3.34; n 5) | 3.13 (2.53 to 3.22; n 9) |
| 130K + 4K new tokens, first token (s) | 5.15 (5.15 to 5.19; n 5) | 4.87 (4.84 to 4.92; n 9) |
| Image first, first token (s) | 0.93 (0.93 to 0.94; n 5) | 0.86 (0.86 to 0.87; n 9) |

At 32K + 4K new tokens, the Crucible runs fall into two groups, about 0.6 s apart. 4 of the 14 runs
(2 of 5 for Crucible 4.05 and 2 of 9 for Crucible 3.05) give the first token after about 2.5 to 2.7 s.
The other 10 runs (3 of 5 and 7 of 9) give it after about 3.1 to 3.3 s. The cause is the GPU clock. In
the 5 s pause between requests, the clock falls to about 600 MHz. At the next request, it rises to full
speed in 2 to 3 s, and in some requests the rise starts up to 0.7 s later. The cache use and the work
are the same in both groups. The clock behavior comes from the power settings of the machine, so it is
the same for all engines. Halogen and Gufo ran once, so their value can be in either group. The same
clock effect explains part of the spread of the cold 32K first token.

- **Release ladder:** the harness is a private script that is not in this tree. Each build starts its own server with its own server code
  and its own original settings, with 4 sessions of 262,144 tokens and MTP on. The rows are: serial decode (MTP off),
  cold 32K and 130K, the re-send of the 32K prompt, decode at 32K for 1 session (code and prose), and decode with 4 sessions.
  Each value is the median of 2 runs.
- **Prefill by context length:** one cold chat request per point, a coding conversation, thinking off, temperature 0,
  512 tokens. Prefill tok/s is the prompt tokens divided by the time to the first streamed token. Each point is the median
  of 4 runs, one lease for each build and pack.

## History of earlier tables

These tables are kept unchanged from the README of earlier releases. Each one names its engine and its dates.
They are not measured again.

### What it is like to use

The first table shows one session on the 3.05 bpw pack. It decodes faster with a smaller model
file. The second table shows the 4.05 bpw pack: one session
decodes at 57.6 tok/s at 32K, the cold prefill at 32K gives 1,561 tok/s,
and four sessions reach 109 tok/s in total. Its next-token accuracy is 0.0038 higher
(p 0.12, not significant at 0.05), and the published KL divergence from BF16 is 0.0066 against 0.0174 ([Quality](QUALITY.md)).
Speculative decoding (MTP) is on, as in daily use. A cold prompt has no part in the cache. The server
ran with four sessions and image input on, as in daily use.

The numbers in this section and in the later sections, except [v0.26.0 against v0.22.0](#v0260-against-v0220), are from the v0.22.0 engine, and each table names its dates.

**3.05 bpw pack (the faster option)**

*Engine v0.22.0, measured Oct 18 to 19, 2026.*

| Context | First token, cold prompt | Prefill | Decode, code | Decode, prose |
|---|---:|---:|---:|---:|
| 4K | not measured | not measured | 71 tok/s | 56 tok/s |
| 32K | 20.1 s | 1,638 tok/s | 72 tok/s | 58 tok/s |
| 100K | not measured | not measured | 75 tok/s | 55 tok/s |
| 130K | 80.6 s ¹ | 1,613 tok/s ¹ | not measured | not measured |

All values are the median of 9 runs (Oct 18 to 19, 2026), 8 for the 100K decode cells, with the same engine binary and prompts as the 4.05 runs. A run that did not measure a row does not count for that row. First token and prefill: the median of two cold requests in each run. Decode: one session, from the first to the last token of the code turn and of the prose turn. "not measured": those runs did not measure this cell.\
¹ A prompt of 130,079 tokens.

**4.05 bpw pack (the higher-quality option)**

*Engine v0.22.0, measured Oct 17 to 19, 2026.*

| Context | First token, cold prompt | Prefill | Decode, code | Decode, prose |
|---|---:|---:|---:|---:|
| 4K | not measured | not measured | 65 tok/s | 53 tok/s |
| 32K | 21.0 s | 1,561 tok/s | 58 tok/s | 50 tok/s |
| 100K | not measured | not measured | 58 tok/s | 50 tok/s |
| 130K | 83.9 s ¹ | 1,550 tok/s ¹ | not measured | not measured |

All values are the median of 5 runs (Oct 17 to 19, 2026) with the v0.22.0 build. A run that did not measure a row does not count for that row. First token and prefill: the median of two cold requests in each run. Decode: one session, from the first to the last token of the code turn and of the prose turn. "not measured": those runs did not measure this cell.\
¹ A prompt of 130,080 tokens.

**Four sessions at once:** 132 tok/s in total at 32K and 119 tok/s at 100K on
code, 106 tok/s and 102 tok/s on prose (median of 8 or 9 runs). Each session has its own
prompt start, as agents have. At 32K, each session decodes at 28 tok/s.

**Four sessions with one shared prompt start (the cost case):** all four sessions start with the same new 32K
prompt at the same time. The total is 128 tok/s at 32K, but each session decodes at only
13 tok/s (median). The sessions get their first token after 1.7 s to
65.9 s, because one slot holds the prompt start and each other session prefills it
again (median of 9 runs).

**A follow-up turn in a cached conversation:** when 4K new tokens follow a cached prompt, the first token comes
after 3.13 s at 32K and 4.87 s at 130K. An identical re-send gives the first token
after 0.21 s at 32K and 2.18 s at 130K (median of 9 runs). In real turns with an older build
and the 3.05 bpw pack (Oct 13 to 15), the median first token came after 0.34 s for up to 300 new
tokens, 0.50 s for 300 to 1,000, 1.14 s for 1,000 to 3,000, and
2.22 s for 3,000 to 10,000 new tokens. Eight sessions of that older build gave
148 tok/s in total at 32K (Oct 12).

- **The cache makes later turns fast.** A later turn pays only for its new tokens. In the real turns of the
  older build, that cost was about 0.19 s plus about 1 ms for each new
  token. A long context costs its cold prefill only once. An optional disk tier restored a conversation of
  87,867 tokens in 0.55 s (Oct 15, an older build).
- **Decode changes little with context.** One session on the 3.05 pack decodes at 71 to 75 tok/s on
  code from 4K to 100K, and one session on the 4.05 pack decodes at 58 to 65 tok/s. The rate
  changes little from 32K to 100K. The draft head predicts code better than prose, so prose decodes at
  55 to 58 tok/s on the 3.05 pack and 50 to 53 tok/s on the 4.05 pack.
- Batching and speculation do not change the tokens of a request, except with session replay
  (see [session replay](SESSION_REPLAY.md)). Speculative decoding changes the speed, not the tokens. Some speed changes
  are not bitwise equal and are on by default: see the [exactness rules](ARCHITECTURE.md#exactness-rules).
- **Real use.** On one day of agent work (Oct 12, 2,890 turns, an older build), the median time to
  the first token was 0.52 s. One session decoded at 74.9 tok/s (median). The median
  prefill was 1,076 tok/s for turns with 1,024 or more new tokens.

How each value was measured: [measurement details](#measurement-details).

**Repeat runs.** The tables and the image come from repeat runs on Oct 18 to 19, 2026 (3.05 pack) and on
Oct 17 to 19, 2026 (4.05 pack). Each Crucible value is the median of its runs. Values from an earlier run or
an older build name their date and their build.

### v0.26.0 against v0.22.0

Most rows are equal or faster in v0.26.0. Decode with 4 sessions on the 4.05 pack is 5% slower, and code decode with 1 session is 2% to 3% slower: see the notes under the tables. The tables below come
from one run of the two engines on one machine, one after the other. The tables in the other sections keep their dates
and are not measured again.

The tables compare v0.22.0 (A) with v0.26.0 (B). The releases v0.22.1 to v0.22.4 use the same engine as v0.22.0. Each cell is the median of 5 pairs. The v0.22.0 cell for 4 sessions on the 4.05 pack is the median of 4 pairs, because one pair gave no value. The ratio is B divided by A. For the rows in tok/s, a ratio above 1
means that v0.26.0 is faster. For the rows in seconds, a ratio below 1 means that it is faster.

Setup: Strix Halo with 128 GB. Each pack ran 5 pairs of A and B, in the order AB, BA, AB, BA, AB. A pair that failed a
rule (low GPU clock, high disk wait, or a missing value) was run again once. The 4.05 pack had 7 tries (14 runs) and the 3.05 pack had 5 tries (10 runs). The median GPU clock
was about 2,330 MHz in both builds. The server ran 4 sessions of 262,144 tokens, with MTP on and image input on. Only
the serial row has MTP off. The cold rows use prompts that no cache has seen.

**4.05 bpw pack**

| Row | A: v0.22.0 | B: v0.26.0 | B/A |
|---|---:|---:|---:|
| Serial decode, short context (tok/s) | 30.9 | 32.0 | 1.036 |
| Decode at 32K, 1 session, code (tok/s) | 66.1 | 64.9 | 0.982 |
| Decode at 32K, 1 session, prose (tok/s) | 49.0 | 49.3 | 1.005 |
| Decode at 32K, 4 sessions, total (tok/s) | 110.8 | 105.2 | 0.949 |
| Cold prefill 32K, time to first token (s) | 19.74 | 19.04 | 0.965 |
| Cold prefill 130K, time to first token (s) | 84.15 | 81.94 | 0.974 |
| Re-send of the same 32K prompt, time to first token (s) | 1.872 | 0.021 | 0.011 |

**3.05 bpw pack**

| Row | A: v0.22.0 | B: v0.26.0 | B/A |
|---|---:|---:|---:|
| Serial decode, short context (tok/s) | 35.4 | 36.5 | 1.029 |
| Decode at 32K, 1 session, code (tok/s) | 75.3 | 73.4 | 0.974 |
| Decode at 32K, 1 session, prose (tok/s) | 59.5 | 59.2 | 0.995 |
| Decode at 32K, 4 sessions, total (tok/s) | 129.6 | 129.2 | 0.997 |
| Cold prefill 32K, time to first token (s) | 18.75 | 18.78 | 1.001 |
| Cold prefill 130K, time to first token (s) | 80.39 | 80.77 | 1.005 |
| Re-send of the same 32K prompt, time to first token (s) | 1.728 | 0.021 | 0.012 |

What the tables show:

- A prompt that you send again gets its first token in about 0.02 s instead of 1.7 to 1.9 s.
- Cold prefill is 2.6% to 3.5% faster on the 4.05 pack. On the 3.05 pack it is equal within 0.5%.
- Serial decode is 3% to 4% faster.
- Decode with 4 sessions on the 4.05 pack is 5% slower: 110.8 to 105.2 tok/s (0.949). One of the 5 runs of v0.26.0
  was low (86.4 tok/s). In the 4.05 test, 3 of the 14 runs gave no value for this row: 2 of v0.22.0 and 1 of v0.26.0.
  This is a known fault of the measurement and is not new in v0.26.0. The 3.05 test had no failed run.
- The 3.05 pack shows no loss with 4 sessions (0.997).
- Decode at 32K with 1 session varies more between runs in v0.26.0 on the code prompt. The medians are within 3%.

How each value was measured: [measurement details](#measurement-details).

## Archived release sweeps

Earlier multi-family sweeps, single-family release checks, the `v0.42.6` long-context suite, and dated October 2026 fixed-suite baselines are preserved below. See [Benchmarks](BENCHMARKS.md) for the current `v0.58.2` five-family sweep and measurement method.

## Unified v0.53.0 sweep (five families, historical)

As of `v0.53.0` (Dec 22, 2026, commit `10260e8`), we ran a unified five-family sweep on Radeon 8060S (`gfx1151`, 128 GB LPDDR5X UMA, ROCm 10.2, Linux `7.2.11-arch1-1`, performance profile: 120 W sustained, 140 W boost).
The six sweep binaries (`crucible` and the five swept model plugins, from the seven-binary `v0.53.0` release) matched their `v0.53.0` `manifest.json` SHA-256 hashes.
Every decode, source-code prefill, and verbatim copy rate is the median of 3 runs (`--conversation-cache-mib 0` unless stated otherwise).
Cold `16K` and `32K` prefill prompts use real non-repeating Crucible source code from commit `10260e8` with unique nonces and `cache_control: "bypass"` (`cached=0`).
NemoChonk Nano ran with explicit `--lookup 7` and default MTP on 512-token prose, Python code, and math prompts (`C=1` and `C=4`) and 256-token 8-prompt bursts (`C=8`). NemoChonk ships with default `--lookup 0`.

### Five-family decode rates (`v0.53.0`, 3-run medians)

| Model | Pack | Streams | Mode | Greedy (tok/s) | Sampled (tok/s) | Mean power (W) | Median clock (MHz) |
|---|---|---:|---|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 1 | MTP-5/3 + `--lookup 7` | 97.48 | 93.39 | 112.0 / 114.1 | 2,900 / 2,900 |
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 4 | MTP-5/3 + `--lookup 7` | 170.28 | 168.29 | 126.0 / 126.8 | 2,899 / 2,899 |
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 8 | MTP-5/3 + `--lookup 7` | 220.96 | 218.53 | 137.1 / 124.7 | 2,891 / 2,884 |
| Qwen 4 35B | `4.08 HQ` | 1 | MTP-7 | 126.00 | 117.46 | 121.8 / 120.6 | 2,898 / 2,899 |
| Qwen 4 35B | `4.08 HQ` | 16 | MTP-7 | 509.47 | 464.72 | 126.8 / 129.7 | 2,889 / 2,891 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 1 | MTP-7 | 81.11 | 77.47 | 127.9 / 127.0 | 2,898 / 2,899 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 8 | MTP-7 | 173.23 | 164.59 | 128.9 / 130.3 | 2,879 / 2,881 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 1 | MTP-3 | 30.40 | 28.41 | 116.7 / 119.2 | 2,899 / 2,854 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 4 | MTP-3 | 47.85 | 46.73 | 135.0 / 132.2 | 2,896 / 2,816 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 1 | DSpark 5 | 33.68 | 26.99 | 122.7 / 121.6 | 2,867 / 2,837 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 8 | DSpark 5 | 83.35 | 73.52 | 140.6 / 135.9 | 2,695 / 2,651 |

NemoChonk `C=1` per-prompt medians (`512` tokens) were `86.85` prose, `93.01` Python code, and `117.54` math (`T=0`), and `87.56` prose, `91.19` code, and `101.81` math (sampled).
NemoChonk `C=4` full-wall aggregate throughput was `162.45` (`T=0`) and `160.65` tok/s (sampled) at `--ctx 1048576`.

### Five-family cold source prefill (`v0.53.0`, 3-run medians, `cached=0`)

| Model | 16K source (tok/s) | 16K TTFT (s) | 32K source (tok/s) | 32K TTFT (s) | Mean power 16K/32K (W) |
|---|---:|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | 2,529.49 | 6.477 | 2,474.61 | 13.242 | 141.9 / 135.5 |
| Qwen 4 35B | 4,628.82 | 3.540 | 4,516.42 | 7.255 | 142.6 / 139.9 |
| Qwen 3.8 Flash Next | 2,351.99 | 6.966 | 2,305.31 | 14.214 | 142.7 / 139.7 |
| GLM 5.3 Flash (`91 GB`) | 688.62 | 23.793 | 659.22 | 49.707 | 140.1 / 125.9 |
| DeepSeek V4.1 Flash (`1.60 bpw`) | 1,102.05 | 14.867 | 1,102.08 | 29.733 | 139.5 / 139.6 |

### Five-family verbatim copy (`v0.53.0`, `T=0`, `--lookup 7`, `256` output tokens)

All five families reproduced the same deterministic 85-line `engine/runtime/conversation_cache.h` C++ block (`prompt_sha256` `7f4918e1058b`, 3-run medians).
NemoChonk closed `[THINK][/THINK]` via `/v1/completions` token IDs (`0` reasoning tokens).

| Model | Measured pack | Speculative mode | Copy `T=0` median (tok/s) | Trials (tok/s) |
|---|---|---|---:|---|
| **NemoChonk Nano (Mistral 5 Nano)** | Native `4.41` (`MXFP4` + `Q4/Q5/Q6`) | `--lookup 7` (`[THINK][/THINK]` closed) | **133.0** | `133.04 / 133.41 / 132.35` |
| **Qwen 4 35B** | EXL3 `4.08 HQ` | `--lookup 7` | **298.0** | `310.41 / 295.74 / 297.95` |
| **Qwen 3.8 Flash Next** | EXL3 `4.05` | `--lookup 7` | **155.8** | `160.62 / 154.46 / 155.83` |
| **GLM 5.3 Flash** | EXL3 `91 GB` (`2.32 bpw`) | `--lookup 7` | **62.4** | `62.01 / 62.43 / 62.49` |
| **DeepSeek V4.1 Flash** | EXL3 `1.60` | `--lookup 7` | **53.7** | `53.03 / 53.68 / 53.75` |

### Historical continuity delta (`v0.50.0` to `v0.53.0`, identical `v0.50.0` method)

To keep the `v0.50.0` to `v0.53.0` delta directly comparable, we also ran NemoChonk under the legacy `v0.50.0` settings (`--lookup 0`, 256-token Qwen prompts).

| Model | Streams | `v0.50.0` greedy / sampled | `v0.53.0` greedy / sampled | Delta greedy / sampled | 16K prefill delta |
|---|---:|---:|---:|---:|---:|
| NemoChonk Nano (`--lookup 0`, 256 tok) | 1 | 78.18 / 76.45 | 88.35 / 86.72 | +13.0% / +13.4% | +0.6% |
| NemoChonk Nano (`--lookup 0`, 256 tok) | 8 | 194.26 / 187.19 | 237.81 / 233.21 | +22.4% / +24.6% | +0.6% |
| Qwen 4 35B | 1 | 125.22 / 116.71 | 126.00 / 117.46 | +0.6% / +0.6% | +14.2% |
| Qwen 4 35B | 16 | 501.51 / 458.89 | 509.47 / 464.72 | +1.6% / +1.3% | +14.2% |
| Qwen 3.8 Flash Next | 1 | 81.31 / 77.44 | 81.11 / 77.47 | -0.2% / +0.0% | +7.3% |
| Qwen 3.8 Flash Next | 8 | 176.11 / 164.85 | 173.23 / 164.59 | -1.6% / -0.2% | +7.3% |
| GLM 5.3 Flash | 1 | 28.72 / 26.72 | 30.40 / 28.41 | +5.8% / +6.3% | +0.2% |
| GLM 5.3 Flash | 4 | 48.00 / 43.92 | 47.85 / 46.73 | -0.3% / +6.4% | +0.2% |
| DeepSeek V4.1 Flash | 1 | 31.62 / 25.36 | 33.68 / 26.99 | +6.5% / +6.4% | -0.3% |
| DeepSeek V4.1 Flash | 8 | 42.19 / 34.32 | 83.35 / 73.52 | +97.6% / +114.2% | -0.3% |

### NemoChonk `v0.53.0` multi-agent and long-context receipts

As of `v0.53.0` (Dec 22, 2026), we measured stock `4.41 bpw` NemoChonk Nano across three external reference protocols on Radeon 8060S (`ROCm 10.2`, `performance` profile).

**`sojufx` (`eval/checks.py`) 1:1 check (`--streams 4 --ctx 1048576`, `T=0`, `512` tokens, 2-run medians)**

| Prompt | `C=1` decode (tok/s) | `C=4` full-wall aggregate (tok/s) | `C=4` decode span (tok/s) |
|---|---:|---:|---:|
| `code` (Python CLI task manager) | 92.47 | 180.12 | 189.62 |
| `prose` (900-word observatory narrative) | 86.86 | 177.46 | 186.75 |

**Cold source prefill and vision GTT footprint (`cache=0`, `spec=0`, 2-run medians)**

| Server mode | Loaded GTT (MiB) | 2K (tok/s) | 8K (tok/s) | 16K (tok/s) | 32K (tok/s) |
|---|---:|---:|---:|---:|---:|
| Default vision | 56,457.1 | 2,384.2 | 2,543.1 | 2,523.7 | 2,481.0 |
| `--no-vision` (-3,712 MiB / -3.63 GiB) | 52,745.1 | 2,394.8 | 2,552.8 | 2,532.5 | 2,450.4 |

**`2K` HTTP multi-user concurrency ladder (`pp2048 + tg128`, `T=0`, `--streams 8 --ctx 8192 --conversation-cache-mib 2048`, 2-run medians)**

Warm `2,048`-token prefixes are cached in the 2,048 MiB conversation cache (`cached=2048`, warm TTFT `31` to `85 ms`).
Identical-prompt runs verified 100% output equality across all streams (`C=1` through `C=8`).

| Concurrency | Identical prompt active sum / decode span / e2e (tok/s) | Diverse prompts active sum / decode span / e2e (tok/s) |
|---:|---:|---:|
| `C=1` | 94.00 / 94.00 / 92.47 | 94.13 / 94.13 / 92.62 |
| `C=2` | 159.44 / 159.43 / 156.71 | 139.26 / 134.30 / 132.43 |
| `C=4` | 245.37 / 245.34 / 240.09 | 191.15 / 179.55 / 176.96 |
| `C=8` | 300.42 / 300.36 / 295.41 | 224.75 / 212.37 / 210.24 |

**Multi-turn agentic decode at `32K` and `89K` depth (`--streams 4 --ctx 131072 --conversation-cache-mib 2048`, 3 warm follow-up turns of ~512 new tokens + 256 output tokens)**

| Depth and mode | Prime prefill (tok/s) | Median cached tokens | Warm TTFT (s) | Warm append (tok/s) | Decode (tok/s) | Peak GTT (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `32K` greedy (`T=0`) | 2,443.9 | 33,307 | 0.545 | 965.7 | 79.94 | 57,201 |
| `32K` sampled | 2,434.2 | 33,308 | 0.550 | 956.9 | 80.99 | 57,201 |
| `89K` greedy (`T=0`) | 2,253.7 | 89,740 | 0.614 | 857.4 | 83.07 | 57,605 |
| `89K` sampled | 2,230.7 | 89,740 | 0.630 | 835.3 | 80.58 | 58,413 |

## Unified v0.50.0 sweep (five families)

On Dec 19, 2026, we ran a unified five-family sweep on Radeon 8060S (`gfx1151`, 128 GB LPDDR5X UMA, ROCm 10.2, Linux `7.2.11-arch1-1`, performance profile: 120 W sustained, 140 W boost) against `main` commit `b59c87c` (`--conversation-cache-mib 0`, no `--state-dir`, zero kernel compute diffs between `b59c87c` and `v0.50.0`).
Every decode and source-code prefill value is the median of 3 runs. Cold `16K` and `32K` prefill prompts use real non-repeating Crucible source code with unique nonces and `cache_control: "bypass"` (`cached=0`). Kept below as dated history.

### Five-family decode rates (`v0.50.0`, 3-run medians)

| Model | Pack | Streams | Mode | Greedy (tok/s) | Sampled (tok/s) | Mean power (W) | Median clock (MHz) |
|---|---|---:|---|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 1 | MTP-5/3 | 78.18 | 76.45 | 110.2 / 108.9 | 2,900 / 2,900 |
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 8 | MTP-5/3 | 194.26 | 187.19 | 127.0 / 129.0 | 2,898 / 2,899 |
| Qwen 4 35B | `4.08 HQ` | 1 | MTP-7 | 125.22 | 116.71 | 117.2 / 116.1 | 2,896 / 2,898 |
| Qwen 4 35B | `4.08 HQ` | 16 | MTP-7 | 501.51 | 458.89 | 121.5 / 125.0 | 2,858 / 2,879 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 1 | MTP-7 | 81.31 | 77.44 | 123.0 / 122.4 | 2,898 / 2,898 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 8 | MTP-7 | 176.11 | 164.85 | 124.8 / 127.4 | 2,873 / 2,881 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 1 | MTP-3 | 28.72 | 26.72 | 114.3 / 112.0 | 2,900 / 2,877 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 4 | MTP-3 | 48.00 | 43.92 | 135.4 / 129.6 | 2,894 / 2,840 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 1 | DSpark 5 | 31.62 | 25.36 | 119.3 / 119.2 | 2,842 / 2,665 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 8 | DSpark 5 | 42.19 | 34.32 | 131.1 / 125.8 | 2,867 / 2,833 |

### Five-family cold source prefill (`v0.50.0`, 3-run medians, `cached=0`)

| Model | 16K source (tok/s) | 16K TTFT (s) | 32K source (tok/s) | 32K TTFT (s) | Mean power 16K/32K (W) |
|---|---:|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | 2,514.71 | 6.515 | 2,421.55 | 13.532 | 140.2 / 139.8 |
| Qwen 4 35B | 4,052.20 | 4.043 | 3,892.20 | 8.419 | 142.1 / 139.9 |
| Qwen 3.8 Flash Next | 2,192.84 | 7.472 | 2,106.88 | 15.553 | 141.1 / 139.8 |
| GLM 5.3 Flash (`91 GB`) | 687.04 | 23.847 | 678.64 | 48.285 | 140.0 / 136.1 |
| DeepSeek V4.1 Flash (`1.60 bpw`) | 1,104.98 | 14.827 | 1,100.08 | 29.787 | 139.2 / 132.0 |

## Mistral 5 Nano (NemoChonk) v0.49.0

As of `v0.49.0` (Dec 18, 2026), we verified the unified dynamic shared KV pool (Phases 2B and 2C) on the 128 GB Radeon 8060S (`gfx1151`, ROCm 10.2) with the default `4.41 bpw` packed `NemoChonk-Nano-95B-A7B-Preview` checkpoint.
The build compiled `446` kernels in `libcrucible_nemochonk.so` with `0` register spills.
See [UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md) for the segment layout, spill guards, and `GET /v1/crucible/kv-pool` schema.

| Check | Result | Notes |
|---|---|---|
| Startup KV allocation | **0.79 GiB** (`2` segments) | Down from `62.4 GiB` Phase 2B upfront slab (`402.25 MiB` per `1,024`-page segment) |
| Dynamic segment expand and shrink | **16/16 bitwise exact** | `1 -> 4 -> 1` segments with `CopyKvPageRowsKernel` relocation and `hipStreamSynchronize(0)` before `hipFree` |
| Prefix sharing parity | **0.0000 nats KLD** | Exact across `12,582,912` FP32 logits (`C=1..16` bitwise exact vs `C=1`) |
| 8-stream `crucible serve` A/B/B/A decode | **-0.01% (`T=0`) / +0.01% (`T=1`)** | Chunked Phase 2C vs Phase 2B monolithic slab: `66.94` vs `66.94` tok/s (`T=0`) and `71.04` vs `71.04` tok/s (`T=1`, `256` tokens, `6` runs per arm) |
| Single-stream paged `nemochonk_unified_kv_gpu` | **90.05 / 89.48 tok/s** | `T=0 spec=5` / `T=1 spec=3` |
| Mid-generation LIFO pause and resume | **8/8 bitwise exact** | SSE keepalives during pause; zero lost or duplicated tokens |

## Mistral 5 Nano (NemoChonk) v0.48.1

As of `v0.48.1` (Dec 18, 2026), we measured the lossless 2-branch tree MTP, 32K LLSQ draft head (`-25 MB` VRAM), and `R<=4` expert deduplication on the 128 GB Radeon 8060S (`gfx1151`, ROCm 10.2).
The runs used the default `4.41 bpw` packed `NemoChonk-Nano-95B-A7B-Preview` checkpoint in the direct engine benchmark (`n=256` output tokens).
Parity and build checks confirmed `0.0000` nats KLD, `50,000`-draw `TwoBranchSample` `TVD = 0.00027650`, bit-exact `spec=0` parity on all `262,144` FP32 logits, and `0` register spills across `443` kernels.

| Workload | Speculation | Measured rate (tok/s) | Notes |
|---|---|---:|---|
| `C=1` `orig_prose`, `T=0` | `MTP-5` (`spec=5`, `lkp=0`) | **99.22** | Post-rebase direct bench; paired `v0.48.0` to pre-hardening `96.26` to `99.49 tok/s` (`99.2` in README) |
| `C=1` `orig_prose`, `T=0` | `MTP-5` + `--lookup 7` | **102.47** | `2.87` tokens/pass (direct bench) |
| `C=1` `orig_prose`, `T=1` | `MTP-3` (`spec=3`, `lkp=0`) | **91.12** | Post-hardening 3-seed mean, peak `96.14 tok/s` (`91.1` in README); paired `89.55` to `91.15 tok/s` (`+1.60`, peak `96.50`, `2.37` to `2.42` tpp) |
| `C=1` `prose`, `T=0` | `MTP-3` (`spec=3`, `lkp=0`) | **82.30** | Up from `77.13 tok/s` (`+5.17`, direct bench) |
| `C=1` `math`, `T=0` | `MTP-3` (`spec=3`, `lkp=0`) | **97.35** | Up from `94.01 tok/s` (`+3.34`, direct bench) |
| `C=1` `code`, `T=0` | `MTP-3` (`spec=3`, `lkp=0`) | **88.40** | Up from `84.94 tok/s` (`+3.46`, direct bench); `90.12 tok/s` with `--lookup 7` |
| `C=8`, `T=0` / `T=1` | Default | **221.63 / 173.15** | Eight concurrent streams (direct bench; distinct from `v0.46.7` HTTP `8`-stream sweep) |
| Cold prefill (`26.7K`) | Default | **2,454** | `26.7K` prompt prefill (direct bench) |

## Mistral 5 Nano (NemoChonk) v0.48.0

As of `v0.48.0` (Dec 18, 2026), we measured the strictly lossless decode roofline optimizations (`0.0000` nats KLD delta, bit-exact tokens, `0` register spills) on the 128 GB Radeon 8060S (`gfx1151`, ROCm 10.2) using the default `4.41 bpw` packed Mistral 5 Nano checkpoint in the direct engine benchmark (`64` decode tokens per prompt, `prose` and `math` suites, `T=1` with `top_p=0.95` and `min_p=0.005`, `3`-run mean).

| Workload | Speculation | Measured rate (tok/s) | Notes |
|---|---|---:|---|
| `C=1` prose, `T=1` | `MTP-3` (`spec=3`) | **89.35** | Up from `83.54 tok/s` (`+7.0%`, direct bench) |
| `C=1` prose, `T=0` | `MTP-5` (`spec=5`) | **95.25** | Single-stream greedy default (direct bench) |
| `C=1` math, `T=1` | `MTP-3` / `MTP-5` | **106.49 / 111.78** | Sampled reasoning and math (direct bench) |
| `C=4` prose, `T=1` | `MTP-3` (`spec=3`) | **170.85** | Four concurrent streams (direct bench; distinct from `v0.46.7` HTTP `8`-stream sweep) |
| Cold prefill (`n=2048`) | Default | **2,653.6** | `2K` prompt prefill (direct bench) |

## Verbatim Copy Sweep v0.46.7

We measured single-stream greedy (`T=0`) verbatim C++ snippet reproduction across all six model families on the 128 GB Radeon 8060S with ROCm 10.2.
Each row gives the `3`-run median on an idle dedicated `v0.46.7` server (`256` output tokens, `0` reasoning tokens).
This column shows the upper bound on prompt-copy workloads (`--lookup 7` on five families, DFlash2 on Inkling-2-Mini) next to the real-world prose and code column in the [README](../README.md).

| Model | Measured pack | Speculative mode | Copy `T=0` median (tok/s) | Trials (tok/s) |
|---|---|---|---:|---|
| **Qwen4-35B-A3B** | EXL3 `4.08 HQ` | `--lookup 7` | **310.8** | `310.99 / 310.81 / 310.83` |
| **Qwen3.8-Flash-Next** | EXL3 `4.05` | `--lookup 7` | **164.8** | `164.18 / 164.82 / 166.70` |
| **Mistral 5 Nano (NemoChonk)** | Native `4.41` (`MXFP4` + `Q4/Q5/Q6`) | `--lookup 7` (`[THINK][/THINK]` closed) | **155.9** | `155.86 / 154.66 / 155.88` |
| **Inkling-2-Mini** | EXL3 `4.09 SAGE` | `--dflash` (`Thinking effort level: 0`) | **122.6** | `122.56 / 121.74 / 122.62` |
| **GLM-5.3-Flash** | EXL3 `91 GB` | `--lookup 7` | **75.9** | `75.79 / 75.93 / 75.89` |
| **DeepSeek-V4.1-Flash** | EXL3 `1.60` | `--lookup 7` | **57.6** | `57.52 / 57.64 / 57.64` |

With normal short thinking enabled on Mistral 5 Nano, the same copy prompt measured `146.5 tok/s` (`v0.46.7`).

## DeepSeek-V4.1-Flash v0.44.31

We measured the MIT `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw` checkpoint (commit `4c50e518`) on the 128 GB Radeon 8060S with ROCm 10.2.
Rate columns give medians across five paired trials in alternating order with one stream and 2,048 prefill rows.
`Paired change` is the median of the five paired percentage changes, and `Clock (MHz)` and `Power (W)` are sample means.
The performance profile used 120 W sustained and 140 W boost limits.

| Decode | Tokens/s | Passes/s | Tokens/pass | Clock (MHz) | Power (W) |
|---|---:|---:|---:|---:|---:|
| Greedy AR | 20.68 | 20.68 | 1.00 | 2,862 | 119.2 |
| Greedy DSpark 5 | 31.42 | 10.54 | 2.98 | 2,876 | 130.5 |
| Sampled AR | 19.47 | 19.47 | 1.00 | 2,861 | 120.0 |
| Sampled DSpark 5 | 25.71 | 9.96 | 2.77 | 2,802 | 131.1 |

Each decode trial combined two 80-token replies and excluded the first token.
Sampling used temperature 1.0 and top-p 1.0.
Median paired changes for DSpark 5 against AR were +51.63% greedy (39.92% draft acceptance) and +32.09% sampled (33.40% acceptance).
In default fast-math mode, greedy AR and DSpark 5 diverged on all 10 paired 80-token replies (matching at 420 of 800 positions).
In exact mode (`CRUCIBLE_EXACT=1`), AR and DSpark 5 matched 4,136,960 logits at 0 ULP and all 7 rollback lengths across two prompts (14 comparisons).

| Cold input | AR prefill (tok/s) | DSpark 5 prefill (tok/s) | Paired change | Clock (MHz), AR / DSpark 5 | Power (W), AR / DSpark 5 |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 849.47 | 850.97 | +0.75% | 2,707 / 2,735 | 133.9 / 133.1 |
| 8,192 | 923.27 | 921.39 | -0.11% | 2,731 / 2,734 | 131.9 / 131.5 |
| 16,384 | 930.30 | 929.36 | -0.06% | 2,727 / 2,728 | 131.5 / 131.5 |
| 65,536 | 894.31 | 899.94 | +0.06% | 2,717 / 2,733 | 130.0 / 131.8 |

On 1214, live 262,144-token passkey retrieval returned `61546638` from offset 65,536 and reached 262,191 KV positions (711.95 tok/s prefill, 14.23 tok/s decode).
A 1,048,576-token slot allocated 897.09 MiB (including rollback and host history) and left 8.88 GiB of free HIP memory at 1,920 prefill rows.
In a four-turn Engram cache test on 1214, the 254 MiB host row cache reached an 81.37% hit rate.
On 1017, the native FP4/FP8 KV tier matched BF16 KV with 0.0 mean and max KL across 512 continuation rows at 8K and 24K.

## DeepSeek-V4.1-Flash v0.44.30

We compared the v0.44.29 control with the v0.44.30 prefill changes on the 1017 EXL3 1.68 bpw checkpoint.
Both production plugins used the same CLI, ROCm 10.2 and one stream. The performance profile permits 120 W sustained and 140 W boost.
Power samples include boost. We sampled power, clock and GTT every 100 ms.

Each row shows medians for six pairs in ABBA order. We divided the prompt length by server time to first token.
We used 66,048 context tokens, `--prefill 2048`, a 4 GiB host reserve and a 1 MiB cache.
Each request bypassed prompt reuse and generated four greedy tokens with MTP off. We excluded one warm-up per load.

| Input | Profiling | Prefill (tok/s), before / after | First token (s), after | Power (W), before / after | Clock (MHz), before / after |
|---|---|---:|---:|---:|---:|
| 2K | Off | 506.21 / 1,003.04 | 2.04 | 135.9 / 140.2 | 2,812 / 2,815 |
| 2K | On | 505.36 / 999.46 | 2.05 | 134.6 / 136.3 | 2,807 / 2,788 |
| 8K | On | 490.26 / 1,097.47 | 7.46 | 131.2 / 140.2 | 2,736 / 2,812 |
| 16K | On | 481.41 / 1,108.19 | 14.78 | 135.6 / 140.4 | 2,762 / 2,815 |
| 64K | On | 452.57 / 1,057.82 | 61.95 | 132.1 / 139.9 | 2,783 / 2,821 |

The default path limits decoder work to 140 rows. It can change the output. For full prefill, set `CRUCIBLE_EXACT=1`.
See the [release notes](../CHANGELOG.md#v04430-2026-12-15) for continuation quality and exact-mode checks.

| Decode | Greedy (tok/s), before / after | Sampled (tok/s), before / after | Power (W), greedy / sampled after |
|---|---:|---:|---:|
| AR | 21.90 / 21.91 | 20.88 / 20.85 | 107.8 / 106.0 |
| DSpark 3 | 27.53 / 27.60 | 27.42 / 27.46 | 118.9 / 120.5 |
| DSpark 5 | 28.54 / 28.54 | 26.15 / 26.32 | 132.1 / 129.9 |

Each trial combined 158 decode tokens from two 80-token replies. The first token of each reply counts toward prefill.
We used the Merkle tree and HIP prompts with thinking off. Sampling used temperature 1, top-p 0.95, top-k 0 and fixed seeds.
The sampled AR median was 20.845445 tok/s before display rounding. Direct rounding gives 20.85 at two decimal places and 20.8 at one.
The median paired changes ranged from -0.17% to +0.52%. All 5,760 IDs matched across builds at the same width.

## DeepSeek-V4.1-Flash v0.44.28

One ROCm 10.2 plugin ran the 1017 EXL3 1.68 bpw checkpoint on the Radeon 8060S.
The checkpoint uses 304.15 GiB on disk, including the 188.83 GiB NVMe Engram table.
Peak sampled GTT usage was 115.19 GiB.
The GPU code (`.text`) in the release plugin has the same SHA-256 hash as the code in these tests.
The performance profile used 120 W sustained and 140 W boost. Power samples include boost.

| One stream | Greedy (tok/s) | Sampled (tok/s) | Power (W), greedy / sampled | Clock (MHz), greedy / sampled |
|---|---:|---:|---:|---:|
| AR | 21.90 | 20.81 | 110.2 / 109.1 | 2,878 / 2,889 |
| DSpark 3 | 27.68 | 27.47 | 124.1 / 127.6 | 2,887 / 2,860 |
| DSpark 5 | 28.47 | 26.35 | 134.9 / 133.2 | 2,875 / 2,854 |

Each rate is the median of three trials. Each trial combined the Merkle tree and HIP prompts, with 80 output tokens per prompt.
The first token counts toward prefill. Thinking was off. Greedy used temperature 0. Sampling used temperature 1, top-p 0.95 and top-k 0.
The sampled DSpark 5 median was 26.34897 tok/s. It rounds directly to 26.35 here and 26.3 in the v0.44.28 changelog.

| Cold input | Prefill (tok/s) | First token (s) | Attention core (ms/step) | Power (W) | Clock (MHz) |
|---|---:|---:|---:|---:|---:|
| 2K | 434.95 | 4.709 | 2.04 | 100.3 | 2,199 |
| 8K | 462.70 | 17.705 | 2.05 | 129.5 | 2,681 |
| 16K | 475.22 | 34.476 | 2.04 | 135.0 | 2,764 |
| 64K | 450.57 | 145.451 | 2.05 | 138.1 | 2,811 |

The prefill profile used one cold request per length, 2,048 rows per chunk and four output tokens with MTP off.
The core time is the median of three decode steps. It excludes the indexer.
The [memory estimates](DEEPSEEK_V41_DESIGN.md) cover 262,144 and 1,048,576 tokens. The longest measured prompt was 65,536 tokens.

## Unified v0.44.28 sweep

On Dec 15, 2026, we tested the [v0.44.28 release archive](https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.44.28) (commit `fe67437`).
We verified the SHA-256 hashes of the archive, the server and all five plugins.
Each server used ROCm 10.2 on Linux `7.2.11-arch1-1` with the performance profile (120 W sustained, 140 W boost).
We used the v0.44.23 prompts and settings for all four chart families. The `v0.44.28` tables below preserve the historical numbers (including Inkling-2-Mini). See [Benchmarks](BENCHMARKS.md) and [results.json](results.json) for the current `v0.58.2` five-family sweep.
The [DeepSeek tests](#deepseek-v41-flash-v04428) use a separate single-stream workload.

### Decode settings

The decode charts use MTP-7 for both Qwen models, DFlash2 for Inkling and MTP-3 for GLM.
The table also shows GLM with MTP-7 on the same prompts. The number after MTP sets the draft limit.
Greedy decoding uses temperature 0. These are the sampling settings:

- Qwen4 (4.08 bpw HQ) and Flash-Next (`4.05bpw_h6_ng6`): temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, thinking off.
- Inkling-2-Mini (Sage 4.09 bpw): temperature 1, default thinking setting. The server used `--dflash`. The AR requests used `spec=0`.
- GLM-5.3-Flash (`sc_2.60bpw`): temperature 1, top-p 0.95, top-k 0, presence penalty 0, thinking off.

For Qwen4, we also tested the ProCreations 4.5 bpw pack with the same settings. Only rows marked **Qwen4 4.5** use this pack.
Both Qwen4 packs used the RadixArk DFlash2 draft model with `spec=7` for the DFlash2 rows.

### Decode rates

Each pair lists greedy first and sampled second. Pass times exclude stalls.
In the JSON data, `accept` is the mean number of output tokens per pass, including the first token and any forced tokens.
The benchmark client sampled power (`power1_average`), GPU clock (`pp_dpm_sclk`) and GTT usage every 100 ms. Power samples include boost.

| Model | Streams | Mode | Greedy (tok/s) | Sampled (tok/s) | ms/pass | Mean power (W) | Median clock (MHz) |
|---|---:|---|---:|---:|---:|---:|---:|
| Qwen4 | 1 | AR | 80.73 | 79.81 | 12.39 / 12.53 | 106.5 / 99.2 | 2,895 / 2,900 |
| Qwen4 | 1 | MTP-7 | 128.04 | 119.52 | 17.76 / 17.49 | 109.3 / 112.8 | 2,899 / 2,899 |
| Qwen4 | 12 | MTP-7 | 403.09 | 358.01 | 52.26 / 54.11 | 107.9 / 119.1 | 2,823 / 2,899 |
| Qwen4 | 16 | MTP-7 | 412.48 | 403.56 | 56.24 / 58.52 | 108.1 / 118.3 | 2,865 / 2,899 |
| Qwen4 | 1 | DFlash2 | 137.39 | 124.59 | 19.89 / 19.87 | 102.8 / 116.5 | 2,662 / 2,895 |
| Flash-Next | 1 | AR | 42.64 | 42.34 | 23.45 / 23.62 | 113.5 / 109.7 | 2,898 / 2,900 |
| Flash-Next | 1 | MTP-7 | 76.61 | 74.38 | 36.18 / 35.93 | 120.7 / 119.7 | 2,899 / 2,899 |
| Flash-Next | 4 | MTP-7 | 127.96 | 129.44 | 67.19 / 68.05 | 115.0 / 126.4 | 2,831 / 2,897 |
| Flash-Next | 8 | MTP-7 | 169.86 | 169.93 | 94.87 / 99.34 | 117.7 / 125.1 | 2,888 / 2,900 |
| Inkling-2 | 1 | AR | 52.07 | 49.35 | 19.36 / 20.43 | 87.9 / 84.9 | 2,892 / 2,892 |
| Inkling-2 | 1 | DFlash2 | 92.09 | 87.64 | 47.97 / 49.85 | 109.9 / 116.2 | 2,864 / 2,864 |
| Inkling-2 | 8 | DFlash2 | 190.69 | 156.42 | 144.14 / 143.95 | 142.0 / 140.4 | 2,749 / 2,874 |
| GLM-5.3 | 1 | AR | 19.21 | 19.73 | 52.47 / 51.12 | 105.6 / 95.6 | 2,896 / 2,899 |
| GLM-5.3 | 1 | MTP-3 | 27.11 | 24.48 | 71.83 / 76.77 | 109.8 / 110.3 | 2,896 / 2,884 |
| GLM-5.3 | 1 | MTP-7 | 27.74 | 24.94 | 75.83 / 80.52 | 112.0 / 111.5 | 2,897 / 2,880 |
| GLM-5.3 | 4 | MTP-3 | 43.02 | 41.62 | 142.10 / 152.49 | 126.4 / 128.9 | 2,897 / 2,854 |
| GLM-5.3 | 4 | MTP-7 | 43.05 | 41.42 | 139.17 / 150.20 | 130.2 / 130.6 | 2,897 / 2,860 |
| Qwen4 4.5 | 1 | MTP-7 | 147.53 | 129.76 | 23.35 / 22.95 | 97.1 / 110.8 | 2,609 / 2,892 |
| Qwen4 4.5 | 1 | DFlash2 | 142.79 | 129.84 | 22.90 / 22.57 | 102.0 / 110.8 | 2,637 / 2,894 |

All 4,864 output tokens in the Inkling decode tests were reasoning tokens.
At eight streams, the Inkling rates including prefill were 167.42 / 140.53 tok/s.
Qwen4 at 16 streams measured 412.48 / 403.56 tok/s, compared with 470.16 / 462.11 tok/s in v0.44.23.
The charts use one burst per batch size and sampling mode, as in v0.44.23.
We repeated the 16-stream Qwen4 test five more times per setting, alternating which setting ran first.
The greedy median was 414.72 tok/s (411.03 to 416.95). The sampled median was 411.18 tok/s (403.19 to 442.25).
These runs measure variation within v0.44.28. They do not isolate the effect of a single change.

The client counts the first token as part of prefill.
For one stream, it divides the remaining tokens by the sum of the decode times.
For concurrent requests, it divides the remaining tokens across all streams by the interval from the first output to the last.

- The single-stream Qwen tests used a ring buffer and a Merkle tree, with 256 output tokens each.
- Inkling used a derivative and a ring buffer, with 256 tokens each for AR and 192 each for DFlash2.
- GLM used the Merkle tree for AR (128 tokens). MTP used the Merkle tree and a HIP kernel (192 tokens each).
  Some GLM responses contain a token that closes the thinking section. The counts include that token.
- Each concurrent stream produced 192 tokens. The prompts covered code and systems design. Inkling used eight math and code prompts.

### Cold prefill

The server used `--conversation-cache-mib 0`. Each request had zero cached tokens.
For each input size, the table shows the median of two rates. Each rate is the input token count divided by time to first token.

| Model | Tier | Input tokens | Prefill (tok/s) | First token (s) | Mean power (W) | Median clock (MHz) |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 | 4K | 4,402 | 4,385.30 | 1.004 | 107.8 | 2,168 |
| Qwen4 | 16K | 17,954 | 4,517.81 | 3.974 | 147.4 | 2,796 |
| Qwen4 | 32K | 35,874 | 4,439.22 | 8.081 | 141.7 | 2,750 |
| Flash-Next | 16K | 17,943 | 2,393.84 | 7.496 | 142.8 | 2,689 |
| Flash-Next | 32K | 35,863 | 2,326.44 | 15.415 | 139.9 | 2,645 |
| Inkling-2 | 4K | 4,283 | 1,109.12 | 3.862 | 117.6 | 2,769 |
| Inkling-2 | 16K | 17,051 | 1,024.58 | 16.642 | 129.0 | 2,894 |
| Inkling-2 | 32K | 34,075 | 900.30 | 37.848 | 128.3 | 2,894 |
| GLM-5.3 | 16K | 16,997 | 686.09 | 24.774 | 140.7 | 2,738 |

Peak sampled GTT usage was 26.94 GiB for Qwen4 HQ and 109.78 GiB for Flash-Next.
It was 21.77 GiB for Inkling-2 and 105.56 GiB for GLM-5.3. The ProCreations pack used up to 28.07 GiB.

<details>
<summary>Reproduce the prompts, seeds and request order</summary>

Use `crucible serve` from the release archive. Set `--conversation-cache-mib 0`. Set `--streams` to the stream count.
For one stream, set `--ctx 40960` for Qwen and Inkling. Use `--ctx 20480` for GLM.
For multiple streams, use `--ctx 4096`. Start a separate server for each stream count and draft model.
Use the default kernel settings. Send one user message per request to `/v1/chat/completions`.
Include `"stream": true` and `"stream_options": {"include_usage": true}` to receive the token counts.
Set `enable_thinking=false` for Qwen and GLM. Omit this field for Inkling.

**Warm-up.** Before each test series, send one greedy request with seed 1 and a limit of 16 output tokens.
Use `Hello.` for all single-stream tests and both Inkling tests.
For concurrent Qwen and GLM tests, use the first prompt from their list below.
Use `spec=7` for Qwen and `spec=3` for GLM. Omit `spec` for Inkling.
Run the cold prefill tests before decode on the four single-stream servers for the chart packs.
For Qwen4 DFlash2 and both ProCreations tests, start decode immediately after warm-up.
For each decode mode, run greedy before sampled.

**Cold input.** Use the following Python code for each prompt. Set `tier` to `"4K"`, `"16K"` or `"32K"` and `run` to 1 or 2.
Use `spec=0`, temperature 0, `max_tokens=8` and seeds 500 and 501.

```python
n = {"4K": 112, "16K": 448, "32K": 896}[tier]
line = ("Architecture review note on distributed consensus, cache coherency, lock-free queues, "
        "memory ordering, and kernel scheduling in modern heterogeneous compute nodes. ")
prompt = "\n".join(f"[{tier}R{run}:{i:04d}] {line}" for i in range(n))
prompt += "\nSummarize the key themes in three concise bullets."
```

**Qwen and GLM prompts:**

1. You are a systems performance engineer. Write a complete, self-contained C++20 lock-free SPSC ring buffer with cache-line padding, acquire-release memory ordering, and batch push/pop.
2. Write a detailed technical design and Python implementation of an incremental Merkle tree and content-addressed chunk store for a distributed build cache.
3. Explain how AMD RDNA3 wave32 execution, scalar vs vector registers, LDS bank conflicts, and memory coalescing interact in a tiled GEMV kernel, and write a clean HIP kernel example.
4. Write a complete Rust implementation of an adaptive token-bucket rate limiter with per-key sharding, monotonic clock handling, burst smoothing, and unit tests.

**Inkling prompts:**

1. Compute the first and second derivatives of f(x) = x^4 * exp(-2x) step by step and find all critical points.
2. Write a concise C++20 lock-free ring buffer with atomic head and tail indices and batch push/pop.
3. Explain the mathematical derivation of the Kalman filter predict and update equations, including the optimal Kalman gain, step by step.
4. Write a Python implementation of Dijkstra's shortest path algorithm using heapq with path reconstruction and complexity analysis.
5. Derive the closed-form solution for the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with a_0 = 1, a_1 = 4, and verify for n = 0..6.
6. Explain how RDNA3 wave32 execution, LDS bank conflicts, and non-temporal buffer loads work in AMD GPUs.
7. Write a clean Rust implementation of an LRU cache with O(1) get and put operations and brief unit tests.
8. Prove that the sum of the first n odd positive integers equals n^2 by mathematical induction and give a geometric interpretation.

For one stream, use prompts 1 and 2. For GLM, use prompt 2 for AR and prompts 2 and 3 for MTP.
Start the AR seeds at 100 for greedy and 110 for sampled decoding. Start the speculative seeds at 120 and 130, respectively.
Increase the seed by one per prompt. For Inkling DFlash2, omit `spec` on the request.

For concurrent requests, number the streams from zero. Repeat the prompt list in order. Prefix each message with `[S0]`, `[S1]` and so on, followed by one space.
For Qwen and GLM with `C` streams, start the greedy seeds at `200 + 10*C` and the sampled seeds at `400 + 10*C`.
For Inkling, start at 400 and 500. Increase the seed by one per stream.

</details>

## Crucible v0.44.23: Unified Greedy vs Vendor-Sampled Sweep (All 4 Families, ROCm 10.2)

As of `v0.44.23` (Dec 14, 2026, commit `e26bc8e`), all four shipped model families ran in one unified greedy and vendor-sampled sweep on one AMD Ryzen AI Max+ 395 system (Radeon 8060S `gfx1151`, 128 GB LPDDR5X unified memory, ROCm 10.2 runtime, Linux `7.2.11-arch1-1`, `platform_profile=performance`, isolated single-process runs).
Every run used the SHA-256-verified `v0.44.23` release binary and plugins with `--conversation-cache-mib 0` (`cached_tokens=0` on every prefill).
Power and GPU clock telemetry sampled `power1_average` and `pp_dpm_sclk` at 100 ms intervals during every arm.

### Decode: greedy vs vendor-sampled (`v0.44.23`)

Vendor-sampled presets match each family's published coding settings:
- **Qwen4-35B-A3B** (`4.08 HQ`) and **Qwen3.8-Flash-Next** (`4.05bpw`): thinking off, `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`.
- **GLM-5.3-Flash** (`sc_2.60bpw`): thinking off, `temperature=1.0`, `top_p=0.95`, `top_k=0`, `presence_penalty=0`.
- **Inkling-2-Mini** (`SAGE 4.09` + `--dflash`): `temperature=1.0`.

| Model family and pack | Mode | Greedy (tok/s) | Vendor-sampled (tok/s) | No-stall ms/pass (G / S) | PPT mean W (G / S) | Median clock (G / S) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=1` AR (`spec=0`) | `71.49` | `71.50` | `13.99 / 13.99` | `105.3 / 99.0` | `2,897 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=1` MTP-7 | `113.62` | `107.91` | `19.62 / 19.21` | `107.2 / 106.5` | `2,900 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=12` MTP-7 | `407.02` | `416.56` | `49.94 / 50.97` | `111.6 / 123.5` | `2,820 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=16` MTP-7 | `470.16` | `462.11` | `52.98 / 54.38` | `112.3 / 124.3` | `2,848 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=1` AR (`spec=0`) | `40.49` | `40.31` | `24.70 / 24.81` | `113.8 / 110.3` | `2,899 / 2,900 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=1` MTP-7 | `74.90` | `72.47` | `37.21 / 36.88` | `117.3 / 119.4` | `2,900 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=4` MTP-7 | `125.61` | `127.65` | `68.46 / 68.85` | `117.8 / 126.0` | `2,838 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=8` MTP-7 | `169.16` | `169.59` | `94.45 / 99.48` | `118.0 / 125.1` | `2,887 / 2,899 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=1` AR (`spec=0`) | `18.91` | `19.73` | `53.30 / 51.12` | `106.3 / 97.8` | `2,896 / 2,899 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=1` MTP-3 | `26.98` | `24.25` | `77.72 / 80.09` | `108.3 / 108.9` | `2,898 / 2,886 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=4` MTP-3 | `42.81` | `40.46` | `140.11 / 151.41` | `125.9 / 125.3` | `2,899 / 2,862 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=1` AR (`spec=0`) | `49.85` | `49.54` | `20.23 / 20.35` | `88.0 / 83.5` | `2,892 / 2,893 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=1` `--dflash` (pooled) | `91.09` | `87.86` | `48.41 / 49.62` | `107.8 / 114.4` | `2,868 / 2,862 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=8` `--dflash` (decode / e2e) | `192.37 / 168.65` | `156.62 / 140.58` | `142.43 / 143.93` | `140.9 / 140.7` | `2,784 / 2,865 MHz` |

Notes on decode arms:
- Compared to `v0.44.22` on the same prompts and hardware, `v0.44.23` lifts `GLM-5.3-Flash` `C=1` AR by `+23.7%` greedy / `+24.1%` sampled (`+17.0%` / `+18.7%` `C=1` MTP-3, `+9.9%` / `+14.1%` `C=4` MTP-3), `Inkling-2-Mini` `B=8 --dflash` by `+25.3%` greedy / `+6.5%` sampled (`accept=4.31 / 3.98` via batched multi-stream DFlash2), `Qwen4-35B-A3B` `C=16` MTP-7 by `+7.0%` greedy / `+2.8%` sampled (`-6.6%` / `-6.3%` ms/pass), and `Qwen3.8-Flash-Next` `C=8` MTP-7 by `+4.4%` greedy / `+9.8%` sampled (`accept=2.36 / 2.38` with `R=32` packed `C=8`).
- Inkling-2-Mini `B=1 --dflash` pooled throughput combines the math and code prompts (`192` tokens each): greedy measured `145.72 tok/s` on math and `66.25 tok/s` on code (`105.99 tok/s` unweighted mean); vendor-sampled (`T=1.0`) measured `141.84 tok/s` on math and `63.64 tok/s` on code (`102.74 tok/s` unweighted mean).
- Concurrent decode speeds report steady-state aggregate decode throughput across all streams (`192` tokens per stream); Inkling-2-Mini `B=8` also lists end-to-end throughput including prompt prefill.
- GLM-5.3-Flash `C=4` MTP-3 sampled ran with full-vocabulary `top_k=0` (`accept=2.05`, `151.41 ms/pass` no-stall).

### Cold prefill (`v0.44.23`, median of 2 runs, `cached_tokens=0`)

| Model family and pack | Tier | Prompt tokens | Speed (tok/s) | TTFT | PPT mean (min to max) | Median clock |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`4.08 HQ`) | `4K` | `4,402` | `4,408.02` | `0.999 s` | `110.2 W` (`62 to 136`) | `2,187 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `16K` | `17,954` | `4,513.48` | `3.978 s` | `147.1 W` (`132 to 152`) | `2,792 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `32K` | `35,874` | `4,442.18` | `8.076 s` | `141.5 W` (`132 to 150`) | `2,753 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `16K` | `17,943` | `2,372.34` | `7.563 s` | `143.6 W` (`68 to 155`) | `2,626 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `32K` | `35,863` | `2,331.26` | `15.383 s` | `139.9 W` (`128 to 144`) | `2,648 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `16K` | `16,997` | `682.63` | `24.899 s` | `141.1 W` (`88 to 153`) | `2,731 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `4K` | `4,283` | `1,109.74` | `3.860 s` | `117.1 W` (`40 to 133`) | `2,772 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `16K` | `17,051` | `1,026.35` | `16.614 s` | `128.8 W` (`108 to 135`) | `2,894 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `32K` | `34,075` | `902.06` | `37.775 s` | `127.9 W` (`106 to 134`) | `2,895 MHz` |

## Crucible v0.44.22: Unified Greedy vs Vendor-Sampled Sweep (All 4 Families, ROCm 10.2)

As of `v0.44.22` (Dec 13, 2026, commit `3c09a4f`), all four shipped model families ran in one unified greedy and vendor-sampled sweep on one AMD Ryzen AI Max+ 395 system (Radeon 8060S `gfx1151`, 128 GB LPDDR5X unified memory, ROCm 10.2 runtime, Linux `7.2.11-arch1-1`, `platform_profile=performance`, isolated single-process runs).
Every run used the verified `v0.44.22` release binary and plugins with `--conversation-cache-mib 0` (`cached_tokens=0` on every prefill).
Power and GPU clock telemetry sampled `power1_average` and `pp_dpm_sclk` at 100 ms intervals during every arm.

### Decode: greedy vs vendor-sampled (`v0.44.22`)

Vendor-sampled presets match each family's published coding settings:
- **Qwen4-35B-A3B** (`4.08 HQ`) and **Qwen3.8-Flash-Next** (`4.05bpw`): thinking off, `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`.
- **GLM-5.3-Flash** (`sc_2.60bpw`): thinking off, `temperature=1.0`, `top_p=0.95`, `top_k=0`, `presence_penalty=0`.
- **Inkling-2-Mini** (`SAGE 4.09` + `--dflash`): `temperature=1.0`.

| Model family and pack | Mode | Greedy (tok/s) | Vendor-sampled (tok/s) | No-stall ms/pass (G / S) | PPT mean W (G / S) | Median clock (G / S) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=1` AR (`spec=0`) | `71.18` | `71.31` | `14.05 / 14.02` | `106.1 / 99.6` | `2,897 / 2,900 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=1` MTP-7 | `113.45` | `108.05` | `19.64 / 19.19` | `107.5 / 108.4` | `2,899 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=12` MTP-7 | `374.87` | `393.83` | `52.89 / 54.04` | `107.7 / 120.2` | `2,833 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=16` MTP-7 | `439.41` | `449.34` | `56.74 / 58.01` | `110.6 / 122.6` | `2,858 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=1` AR (`spec=0`) | `39.43` | `39.51` | `25.36 / 25.31` | `112.8 / 110.8` | `2,899 / 2,900 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=1` MTP-7 | `70.94` | `72.41` | `37.66 / 37.73` | `119.6 / 120.1` | `2,900 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=4` MTP-7 | `126.82` | `128.56` | `68.58 / 67.13` | `117.6 / 128.2` | `2,831 / 2,898 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=8` MTP-7 | `162.05` | `154.42` | `79.46 / 83.16` | `121.4 / 131.9` | `2,886 / 2,898 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=1` AR (`spec=0`) | `15.29` | `15.90` | `65.94 / 63.43` | `98.7 / 89.4` | `2,898 / 2,900 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=1` MTP-3 | `23.06` | `20.43` | `91.54 / 92.41` | `99.9 / 100.4` | `2,897 / 2,885 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=4` MTP-3 | `38.97` | `35.46` | `170.61 / 161.13` | `117.4 / 116.4` | `2,899 / 2,862 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=1` AR (`spec=0`) | `49.04` | `48.51` | `20.56 / 20.79` | `89.5 / 86.5` | `2,893 / 2,893 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=1` `--dflash` (pooled) | `88.84` | `85.01` | `49.69 / 51.56` | `108.4 / 113.5` | `2,865 / 2,820 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=8` `--dflash` (decode / e2e) | `153.56 / 138.95` | `147.02 / 133.62` | `52.45 / 54.79` | `112.0 / 121.0` | `2,882 / 2,805 MHz` |

Notes on decode arms:
- Inkling-2-Mini `B=1 --dflash` pooled throughput combines the math and code prompts (`192` tokens each): greedy measured `142.00 tok/s` on math and `64.64 tok/s` on code (`103.32 tok/s` unweighted mean); vendor-sampled (`T=1.0`) measured `134.94 tok/s` on math and `62.05 tok/s` on code (`98.50 tok/s` unweighted mean).
- Concurrent decode speeds report steady-state aggregate decode throughput across all streams (`192` tokens per stream); Inkling-2-Mini `B=8` also lists end-to-end throughput including prompt prefill.
- GLM-5.3-Flash `C=4` MTP-3 sampled ran with full-vocabulary `top_k=0` (`accept=1.78`, `161.13 ms/pass` no-stall).

### Cold prefill (`v0.44.22`, median of 2 runs, `cached_tokens=0`)

| Model family and pack | Tier | Prompt tokens | Speed (tok/s) | TTFT | PPT mean (min to max) | Median clock |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`4.08 HQ`) | `4K` | `4,402` | `4,388.54` | `1.003 s` | `110.4 W` (`53 to 138`) | `2,132 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `16K` | `17,954` | `4,517.28` | `3.974 s` | `146.9 W` (`134 to 151`) | `2,795 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `32K` | `35,874` | `4,449.44` | `8.062 s` | `141.6 W` (`132 to 150`) | `2,757 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `16K` | `17,943` | `2,268.47` | `7.910 s` | `142.9 W` (`34 to 159`) | `2,608 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `32K` | `35,863` | `2,263.38` | `15.845 s` | `140.0 W` (`131 to 143`) | `2,620 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `16K` | `16,997` | `676.30` | `25.133 s` | `140.4 W` (`85 to 149`) | `2,761 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `4K` | `4,283` | `1,107.81` | `3.867 s` | `119.0 W` (`42 to 132`) | `2,769 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `16K` | `17,051` | `1,023.53` | `16.659 s` | `130.5 W` (`111 to 137`) | `2,890 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `32K` | `34,075` | `900.32` | `37.847 s` | `129.6 W` (`110 to 138`) | `2,892 MHz` |

## Crucible v0.44.21: Inkling-2-Mini `+34%` to `+38%` Cold Prefill (`1,126 / 1,030 / 907 tok/s`) (ROCm 10.2)

As of `v0.44.21` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling-2-Mini replaces inline WHT-128 input transforms in wide (`>= 64` rows) EXL3 prefill projections and routed MoE with once-per-matrix/expert-group pre-transform kernels and 128-row `RM=8` Wave32 WMMA (`119` VGPRs, `32 KiB` LDS, `0` spills), raises default non-exact prefill chunk size from `512` to `2048` rows (`0` dynamic LDS in both MoE grouping kernels), and enables 2-WG/CU overlapped-LDS `InklingAttnFlashKernel` on SWA and within-rel chunks (`123/123` zero-spill kernels on both ROCm 10.2 and ROCm 7.2, `10/10` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are 2-round interleaved ABBA runs on live `crucible serve` against shipped `v0.44.20` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling-2-Mini `SAGE 4.09` workload (2-round ABBA) | `v0.44.20` | `v0.44.21` | Delta | Notes |
|---|---:|---:|---:|---|
| Cold prefill `4K` | `816.2 tok/s` | `1,126.0 tok/s` | `+37.95%` | 128-row WMMA + 2048-row chunk + 2-WG/CU flash |
| Cold prefill `16K` | `747.2 tok/s` | `1,029.9 tok/s` | `+37.84%` | `4x` fewer routed expert weight DRAM reads |
| Cold prefill `32K` | `674.8 tok/s` | `906.7 tok/s` | `+34.38%` | `10/10` `CRUCIBLE_EXACT=1` SHA-256 parity |
| Decode (`B=1` AR, `B=1` `--dflash`, `B=8` greedy/sampled) | `v0.44.20` | flat to faster | `+0.12%` to `+0.45%` | `< 64`-row and DFlash `P=7` paths preserved |

## Crucible v0.44.20: Qwen4-35B-A3B Opt-In Hybrid `Q8` K / `Q4_1` V KV Cache (`-9.65 GiB` at `C=16 256K`, `12/12` `32K`/`128K` NIAH) (ROCm 10.2)

As of `v0.44.20` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), `--kv-cache-dtype q8-q4_1` stores QSA keys in `Q8_0-g32` (`272 B/head`) and values in affine `Q4_1-g32` (`160 B/head`, `864 B/pos` total: `-57.8%` vs `fp16`, `-20.6%` vs `q8`), keeping `fp16` as the default and `q8` unchanged (`1,182/1,182` Qwen4 and `955/955` Flash-Next zero-spill ROCm 10.2 kernels, `9/9` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are on live `crucible serve` with `Qwen4-35B-A3B` EXL3 `4.08 HQ`.

| `Qwen4-35B-A3B` `4.08 HQ` metric (`C=16` capacity / 2-round ABBA) | `fp16` | `q8` | `q8-q4_1` | Delta vs `q8` / `fp16` |
|---|---:|---:|---:|---|
| Peak UMA `C=16` `128K` (VRAM + GTT) | `72.16 GiB` | `51.50 GiB` | `46.69 GiB` | `-4.81 GiB` / `-25.47 GiB` |
| Peak UMA `C=16` `256K` (VRAM + GTT) | OOM (`>96 GiB`) | `76.53 GiB` | `66.88 GiB` | `-9.65 GiB` / fits (`~29 GiB` headroom) |
| Teacher-forced KL `short_256` / `long_4k` (vs `FP8 fp16`, `64` steps) | `0.001474` / `0.000850` | `0.001546` / `0.000692` | `0.002312` / `0.000259` | `64/64` (`100.0%`) top-1 on both |
| Benign `32K` + `128K` needle-in-a-haystack (`6` depths each) | `6/6` + `6/6` | `6/6` + `6/6` | `6/6` + `6/6` | `12/12` exact recall |
| `C=1` greedy `spec=0` (pure kernel) | `71.57 tok/s` | `71.16 tok/s` | `71.44 tok/s` | `+0.39%` / `-0.18%` |
| `C=16` sampled `spec=7` (`6K` long context) | `62.61 tok/s` | `65.28 tok/s` | `66.81 tok/s` | `+2.34%` / `+6.71%` |
| `16K` prefill (`14,733` tok) | `4,469.86 tok/s` | `4,487.87 tok/s` | `4,474.84 tok/s` | `-0.29%` / `+0.11%` |
| `128K` prefill (`124,610` tok, 6-run mean) | `32.8 s` | `31.7 s` | `31.3 s` | `-1.3%` / `-4.6%` wall time |

## Crucible v0.44.19: Inkling 2 Mini Multi-Stream `--dflash` (`158.7 tok/s` `B=8` Greedy, `151.0 tok/s` `T=1.0`, `1.82x to 1.92x`) (ROCm 10.2)

As of `v0.44.19` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini routes concurrent `--dflash` bursts (`B >= 3`) into batched AR while staging per-slot FP32 target taps via `DFlashScatterTapsSlotsKernel` (`9` VGPRs, `0` spills) into a pre-allocated 256-row deferred ring, flushing surviving slots back into solo DFlash via one batched `CommitDFlashContextTu` call (`119/119` zero-spill kernels on both ROCm 10.2 and ROCm 7.2, `7/7` `CRUCIBLE_EXACT=1` SHA-256 parity across `B=1 -> B=4 -> B=1` transitions). All measurements are 2-round interleaved ABBA runs on live `crucible serve --dflash --streams 8` against shipped `v0.44.18` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling 2 Mini `SAGE 4.09` `--dflash --streams 8` (2-round ABBA) | `v0.44.18` | `v0.44.19` | Delta | Notes |
|---|---:|---:|---:|---|
| `B=8` `--dflash` greedy (decode / e2e) | `87.06` / `78.22 tok/s` | `158.70` / `137.26 tok/s` | `+82.3%` (`1.82x`) / `+75.5%` | Deferred tap sync; `7/7` `CRUCIBLE_EXACT=1` parity |
| `B=8` `--dflash` `T=1.0` (decode / e2e) | `78.63` / `71.31 tok/s` | `150.98` / `131.41 tok/s` | `+92.0%` (`1.92x`) / `+84.3%` | Deferred tap sync; `7/7` `CRUCIBLE_EXACT=1` parity |
| `B=4` `--dflash` greedy (decode / e2e) | `86.71` / `78.06 tok/s` | `109.84` / `99.14 tok/s` | `+26.7%` (`1.27x`) / `+27.0%` | Batched AR burst + deferred tap flush |
| `B=2` `--dflash` greedy (decode / e2e) | `91.25` / `81.55 tok/s` | `91.21` / `81.52 tok/s` | `1.00x` | Threshold `B >= 3` keeps `B=2` on serial DFlash |
| `B=1` solo `--dflash` before / after burst | `103.56` / `103.61 tok/s` | `103.70` / `103.74 tok/s` | `+0.13%` (`1.00x`) | Math `142.3 tok/s`, code `65.1 tok/s` preserved |

## Crucible v0.44.18: Inkling 2 Mini Wave 2 (`159.7 tok/s` `B=8` OpenAI, `103.6 tok/s` `--dflash`, `49.8 tok/s` `B=1` AR) (ROCm 10.2)

As of `v0.44.18` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini adds split-K `B=8` EXL3 projections (`S=2` `qkvrg`, `S=4` `wo`), fused MoE weighted sum plus post-MLP ShortConv/residual on both multi-slot and solo `B=1` AR, 2-stage prefetch plus `LoadNT` in DFlash, decode-only `LoadNT` in BF16 message/router gates, and single-launch 2D rollback copy (`118/118` zero-spill kernels on both ROCm 10.2 and ROCm 7.2, `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are 2-round interleaved ABBA runs on live `crucible serve` against shipped `v0.44.17` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling 2 Mini `SAGE 4.09` workload (2-round ABBA) | `v0.44.17` | `v0.44.18` | Delta | Notes |
|---|---:|---:|---:|---|
| `B=1` `--dflash` (`spec=7`, math + code) | `101.41 tok/s` | `103.58 tok/s` | `+2.14%` | Math `137.91 -> 142.16 tok/s` (`+3.08%`) |
| `B=8` default OpenAI `T=1.0` (no `"spec"`) | `156.57 tok/s` | `159.71 tok/s` | `+2.01%` | `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity |
| `B=8` default OpenAI greedy (no `"spec"`) | `153.42 tok/s` | `155.97 tok/s` | `+1.67%` | `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity |
| `B=1` AR greedy (`spec=0`) | `49.27 tok/s` | `49.84 tok/s` | `+1.16%` | Fused `B=1` MoE + post-MLP ShortConv (`-48` launches/tok) |
| Cold prefill `4K` / `16K` / `32K` | `815.01 / 750.21 / 675.68` | `814.90 / 751.29 / 676.84` | `-0.01% / +0.14% / +0.17%` | Flat / slightly faster |

## Crucible v0.44.17: Inkling 2 Mini `+19.3%` `B=8` OpenAI Decode (`156.3 tok/s`) and `101.5 tok/s` `--dflash` (ROCm 10.2)

As of `v0.44.17` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini fuses all five per-slot decode loops (`1,920 -> 240` launches/step), enables bitwise-exact `LoadNT` (`CACHE=4`) EXL3 streaming loads plus single-barrier `DevAttnResMixFused`, and adds numerics-B split-K=4 `wo` (`107/107` zero-spill kernels on both ROCm 10.2 and ROCm 7.2, `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are 2-round interleaved ABBA runs on live `crucible serve` against shipped `v0.44.16` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling 2 Mini `SAGE 4.09` workload (2-round ABBA) | `v0.44.16` | `v0.44.17` | Delta | Power / notes |
|---|---:|---:|---:|---|
| `B=8` default OpenAI greedy (no `"spec"`) | `128.68 tok/s` | `153.43 tok/s` | `+19.23%` | `101.6 -> 111.1 W`; bit-exact under `CRUCIBLE_EXACT=1` |
| `B=8` default OpenAI `T=1.0` (no `"spec"`) | `130.99 tok/s` | `156.32 tok/s` | `+19.34%` | `101.6 -> 114.2 W`; bit-exact under `CRUCIBLE_EXACT=1` |
| `B=1` `--dflash` (`spec=7`, math + code) | `98.64 tok/s` | `101.45 tok/s` | `+2.85%` | `97.7 -> 98.8 W`; bit-exact under `CRUCIBLE_EXACT=1` |
| `B=1` AR greedy (`spec=0`) | `48.53 tok/s` | `49.23 tok/s` | `+1.45%` | `78.9 -> 79.7 W` (split-K=4 `wo` in numerics B) |
| Cold prefill `4K` / `16K` / `32K` | `814.97 / 748.53 / 674.36` | `811.88 / 747.72 / 674.66` | `-0.38% / -0.11% / +0.05%` | Flat; `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity |

## Crucible v0.44.16: Inkling 2 Mini Default OpenAI `B=8` (`3.36x`) and Qwen4 BF16 GDN State (`+8.3%` `C=16`, `449.4 tok/s`) (ROCm 10.2)

As of `v0.44.16` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini routes concurrent standard OpenAI requests (`B=2..8`) directly into batched AR with no `"spec": 0` flag needed (`99/99` zero-spill, `8/8` `CRUCIBLE_EXACT=1` parity across `B=1 -> B=4 -> B=1` transitions), and Qwen4-35B-A3B enables BF16 GDN recurrent state storage by default in numerics B (`1,159/1,159` zero-spill, `kl_mean = 0.000115..0.000201`, `128/128` top-1 agreement, `6/6` `32K`/`128K` needles, `9/9` `CRUCIBLE_EXACT=1` parity). All measurements are 2-round interleaved ABBA runs on live `crucible serve`.

| Model and workload (2-round ABBA) | Baseline | `v0.44.16` | Delta | Quality / notes |
|---|---:|---:|---:|---|
| Inkling 2 Mini `SAGE 4.09`, `B=8` standard OpenAI greedy (`--streams 8`) | `38.69 tok/s` | `130.12 tok/s` | `+236.30%` (`3.36x`) | No `"spec": 0` needed; `8/8` exact parity |
| Inkling 2 Mini `SAGE 4.09`, `B=8` standard OpenAI `T=1.0` (`--streams 8`) | `35.66 tok/s` | `118.63 tok/s` | `+232.62%` (`3.33x`) | No `"spec": 0` needed; `8/8` exact parity |
| Inkling 2 Mini `SAGE 4.09`, `B=1` solo DSpark greedy / sampled / `--dflash` | `34.38 / 30.62 / 57.06` | `34.33 / 30.63 / 57.08` | `-0.13% / +0.05% / +0.03%` | Solo speculation preserved |
| Qwen4 `4.08 HQ`, `C=16` MTP-7 sampled (BF16 GDN vs FP32) | `414.89 tok/s` (`60.52 ms`) | `449.36 tok/s` (`57.85 ms`) | `+8.31%` (`-4.42%` ms/pass) | Peak `450.01 tok/s`; `128/128` top-1, `6/6` needles |
| Qwen4 `4.08 HQ`, `C=12` MTP-7 sampled (BF16 GDN vs FP32) | `56.34 ms/pass` | `54.66 ms/pass` | `-2.98%` ms/pass | Default-unset verify: `379.39 tok/s` (`54.07 ms`) |
| Qwen4 `4.08 HQ`, `C=1` MTP-7 sampled (BF16 GDN vs FP32) | `107.23 tok/s` | `110.47 tok/s` | `+3.02%` | `-1.7 W`; default-unset verify `110.69 tok/s` |
| Qwen4 `4.08 HQ`, `16K` cold prefill (BF16 GDN vs FP32) | `4,433.2 tok/s` | `4,490.0 tok/s` | `+1.28%` | Default-unset verify `4,537.59 tok/s` |

## Crucible v0.44.15: Qwen3.8-Flash-Next `4.05 bpw` `+29.1%` `C=8` and `+8.9%` `C=4` Sampled Decode (ROCm 10.2)

As of `v0.44.15` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Qwen3.8-Flash-Next adds single-pass `LoadNT` INT8 WMMA hyper-connection decode (`hc_wmma2.h`), `R=9..32` wide-verify WMMA (`PrefillGemmOutKernel<1,2>`), default-on bitwise-equal `GdnVerifyKernel`, and `C=8` 16-row batched MTP (`938/938` zero-spill ROCm 10.2 kernels, `9/9` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are cumulative 2-round interleaved ABBA results against `v0.44.13` on `Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6`.

| Flash-Next `4.05 bpw` workload (2-round ABBA) | `v0.44.13` | `v0.44.15` | Delta | Latency / notes |
|---|---:|---:|---:|---|
| `C=1` MTP-7 sampled | `71.19 tok/s` | `73.39 tok/s` | `+3.08%` | No-stall `39.36 -> 37.91 ms/pass` (`-3.69%`) |
| `C=4` MTP-7 sampled | `118.16 tok/s` | `128.62 tok/s` | `+8.86%` | No-stall `73.10 -> 68.66 ms/pass` (`-6.08%`) |
| `C=8` MTP-7 sampled | `119.12 tok/s` | `153.74 tok/s` | `+29.06%` | 16-row batched MTP (`accept 1.00 -> 1.79`) |
| Cold prefill `16K` | `2,363.99 tok/s` | `2,368.76 tok/s` | `+0.20%` | Flat; `9/9` `CRUCIBLE_EXACT=1` SHA-256 parity |

## Crucible v0.44.14: Inkling 2 Mini `B=8` Batched AR (`2.57x`) and `64K` Split-KV / Long-Context Prefill (ROCm 10.2)

As of `v0.44.14` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini adds `B=1..8` multi-slot batched AR decode (`gpu_slot_batch.h`), tiled long full-attention, and `64K` split-KV attention (`gpu_attention_flash.h`) with `99/99` zero-spill kernels across ROCm 7.2 and 10.2. All measurements ran live on unmodified `crucible serve` against the shipped `v0.44.13` ROCm 10.2 plugin on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling 2 Mini `SAGE 4.09` workload | `v0.44.13` | `v0.44.14` | Delta | Parity / verification |
|---|---:|---:|---:|---|
| `B=8` batched AR, greedy (`8 x 256` tok, `spec=0`) | `46.98 tok/s` | `120.60 tok/s` | `+156.7%` (`2.57x`) | `8/8` exact SHA-256 match vs `B=1` |
| `B=8` batched AR, `T=1.0` (`8 x 256` tok, `spec=0`) | `46.36 tok/s` | `114.59 tok/s` | `+147.2%` (`2.47x`) | `8/8` exact SHA-256 match vs `B=1` |
| Cold prefill `4K` (`3,823` tok, 2-round ABBA) | `803.96 tok/s` | `818.39 tok/s` | `+1.79%` | `cache=0` |
| Cold prefill `16K` (`15,289` tok, 2-round ABBA) | `707.90 tok/s` | `752.55 tok/s` | `+6.31%` | `cache=0` |
| Cold prefill `32K` (`30,556` tok, 2-round ABBA) | `617.45 tok/s` | `684.85 tok/s` | `+10.92%` | `cache=0` |
| `78K` (`78,056` tok) prefill (`> 64K` split-KV) | `437.75 tok/s` | `534.86 tok/s` | `+22.18%` | Exact needle retrieved |
| `78K` (`78,056` tok) AR decode (`64` tok) | `9.96 tok/s` | `24.89 tok/s` | `+149.9%` (`2.50x`) | Exact needle retrieved |
| `78K` (`78,056` tok) DSpark decode (`64` tok) | `10.11 tok/s` | `24.83 tok/s` | `+145.6%` (`2.46x`) | Exact needle retrieved |
| `128K` (`118,061` tok, `--ctx 131072`) AR | `> 300 s` timeout | `453.89` pf / `13.48` dec | End-to-end pass | `260.1 s` prefill, exact needle retrieved |

## Crucible v0.44.13: Inkling 2 Mini Native DFlash 2 (`--dflash`) + HIP Graphs and GLM-5.3-Flash `C=4` Pass-Time Cut (ROCm 10.2)

As of `v0.44.13` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini adds opt-in native zero-Python DFlash 2 (`--dflash`, `incoai/Inkling-2-Mini-DFlash2`) and bounded `1..8`-row HIP graph replay (`96/96` zero-spill, `4/4` exact SHA-256 text parity against AR), and GLM-5.3-Flash expands `K=4..6` decode WMMA (`>= 32` output groups) plus non-temporal KDA state streaming at `B >= 2` (`191/191` zero-spill, `7/7` `CRUCIBLE_EXACT=1` parity).

| Model and workload | Baseline | `v0.44.13` | Delta | Notes |
|---|---:|---:|---:|---|
| Inkling 2 Mini `SAGE 4.09`, math greedy (`256` tok, `--dflash` `spec=7` vs AR) | `47.62 tok/s` | `76.75 tok/s` | `+61.2%` | Exact SHA-256 text match (`e641eef12464268f`) |
| Inkling 2 Mini `SAGE 4.09`, math `T=1.0` (`256` tok, `--dflash` `spec=7` vs AR) | `47.00 tok/s` | `69.01 tok/s` | `+46.8%` | Exact SHA-256 text match (`8c13a70cf503b281`) |
| Inkling 2 Mini `SAGE 4.09`, code greedy (`256` tok, `--dflash` `spec=7` vs AR) | `47.89 tok/s` | `57.66 tok/s` | `+20.4%` | Exact SHA-256 text match (`b7048af599f930a7`) |
| Inkling 2 Mini `SAGE 4.09`, code `T=1.0` (`256` tok, `--dflash` `spec=7` vs AR) | `47.25 tok/s` | `48.43 tok/s` | `+2.5%` | Exact SHA-256 text match (`7e8704931f1d35d3`) |
| Inkling 2 Mini `SAGE 4.09`, cold prefill (`5,614` tok, `cache_n=0`) | n/a (`5,614`-tok prompt) | `771.72 tok/s` | Preserved | Wave32 WMMA prefill retained (`v0.44.12` `4K` ref: `801.01 tok/s`) |
| GLM-5.3-Flash `sc_2.60bpw`, `C=4` MTP-3 sampled (2-round ABBA vs `v0.44.11`) | `185.24 ms/pass` (`41.17 tok/s`) | `172.49 ms/pass` (`41.69 tok/s`) | `-6.88%` ms/pass (`-8.94%` no-stall) | `179.83 -> 163.75 ms/pass` all-4 no-stall; `+1.24%` agg tok/s |
| GLM-5.3-Flash `sc_2.60bpw`, `C=1` AR / `C=1` MTP-3 greedy / `16K` prefill | `15.86 / 25.47 / 730.71 tok/s` | `15.84 / 25.50 / 729.25 tok/s` | `-0.09% / +0.10% / -0.20%` | Flat; `7/7` `CRUCIBLE_EXACT=1` parity |

## Crucible v0.44.12: Inkling 2 Mini `+142.3%` Prefill and Qwen4 `425.6 tok/s` Sampled `C=16` (ROCm 10.2)

As of `v0.44.12` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), paired interleaved same-prompt ABAB runs vs `v0.44.11` measured Wave32 WMMA prefill and vectorized BF16 message/router gates on Inkling 2 Mini (`SAGE 4.09 bpw`, `83/83` zero-spill, `6/6` `CRUCIBLE_EXACT=1` parity) and MALL-preserving streaming GDN state stores plus single-pass 32-row EXL3 ring projections on Qwen4 `4.08 HQ` (`1,159/1,159` zero-spill, `9/9` `CRUCIBLE_EXACT=1` parity).

| Model and workload (same-prompt ABAB) | `v0.44.11` baseline | `v0.44.12` | Delta | Power / notes |
|---|---:|---:|---:|---|
| Inkling 2 Mini `SAGE 4.09`, `4K` prefill (`3,765` tok) | `330.58 tok/s` | `801.01 tok/s` | `+142.31%` (`2.42x`) | `138.9 W` (`-5.9 W`, `4.70 s`) |
| Inkling 2 Mini `SAGE 4.09`, `AR` (`spec=0`, `2x256` tok) | `40.03 tok/s` | `48.31 tok/s` | `+20.70%` | `79.1 W` |
| Inkling 2 Mini `SAGE 4.09`, `spec=3` (`2x256` tok) | `39.67 tok/s` | `44.32 tok/s` | `+11.70%` | `98.5 W` |
| Inkling 2 Mini `SAGE 4.09`, `spec=7` (`2x256` tok) | `30.75 tok/s` | `32.30 tok/s` | `+5.05%` | `113.3 W` |
| Qwen4 `4.08 HQ`, `C=16` MTP-7 sampled (`T=0.7, top_p=0.80, top_k=20, P=1.5`) | `389.37 tok/s` (`62.41 ms/pass`) | `425.56 tok/s` (`60.42 ms/pass`) | `+9.30%` (`-3.19%` ms/pass) | `110.4 W` (`+12.68%` vs `v0.44.10`) |
| Qwen4 `4.08 HQ`, `C=12` MTP-7 sampled (`T=0.7, top_p=0.80, top_k=20, P=1.5`) | `351.73 tok/s` (`57.81 ms/pass`) | `354.49 tok/s` (`56.21 ms/pass`) | `+0.78%` (`-2.78%` ms/pass) | `107.1 W` |
| Qwen4 `4.08 HQ`, `C=1` MTP-7 sampled | `107.58 tok/s` | `107.60 tok/s` | `+0.02%` | `97.3 W` (flat) |
| Qwen4 `4.08 HQ`, `16K` prefill (`14,733` tok) | `4,511.38 tok/s` | `4,503.30 tok/s` | `-0.18%` | `138.3 W` (flat) |

## Crucible v0.44.11: Qwen4 `406.6 tok/s` Sampled `C=16`, Flash-Next `+6.5%` Prefill, and GLM Hardening (ROCm 10.2)

As of `v0.44.11` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), paired interleaved same-prompt ABAB runs vs `v0.44.10` measured single-pass `R=17..32` INT8 WMMA hyper-connections on Qwen4 `4.08 HQ` (`1,158/1,158` zero-spill, `9/9` `CRUCIBLE_EXACT=1` parity), the FP16 bulk prefill residual stream on Flash-Next `4.05 bpw` (`929/929` zero-spill, `6/6` `CRUCIBLE_EXACT=1` parity), and GLM-5.3-Flash review hardening (`188/188` zero-spill, `7/7` `CRUCIBLE_EXACT=1` parity).

| Model and workload (same-prompt ABAB) | `v0.44.10` baseline | `v0.44.11` | Delta | Power / notes |
|---|---:|---:|---:|---|
| Qwen4 `4.08 HQ`, `C=16` MTP-7 sampled (`T=0.7, top_p=0.80, top_k=20, P=1.5`) | `377.67 tok/s` | `406.57 tok/s` | `+7.65%` | `108.7 W`, `62.96 ms/pass` (`-5.43%`) |
| Qwen4 `4.08 HQ`, `C=12` MTP-7 sampled (`T=0.7, top_p=0.80, top_k=20, P=1.5`) | `335.00 tok/s` | `352.60 tok/s` | `+5.25%` | `107.1 W`, `57.05 ms/pass` (`-7.26%`) |
| Qwen4 `4.08 HQ`, `C=1` MTP-7 sampled | `107.58 tok/s` | `107.69 tok/s` | `+0.10%` | `98.0 W` (flat) |
| Qwen4 `4.08 HQ`, `16K` prefill (`14,733` tok) | `4,488.68 tok/s` | `4,507.48 tok/s` | `+0.42%` | `137.8 W` (flat) |
| Flash-Next `4.05 bpw`, `16K` prefill (`14,722` tok) | `2,180.96 tok/s` | `2,321.75 tok/s` | `+6.46%` | `136.6 W`, `64/64` exact greedy match |
| Flash-Next `4.05 bpw`, `C=4` MTP-7 sampled (`4x256` tok) | `113.70 tok/s` | `115.99 tok/s` | `+2.02%` | `125.8 W` (`-0.6 W`) |
| Flash-Next `4.05 bpw`, `C=1` MTP-7 greedy (`2x256` tok) | `69.59 tok/s` | `69.57 tok/s` | `-0.04%` | `106.1 W` (`-1.8 W`) |
| GLM-5.3-Flash `sc_2.60bpw`, `C=1` AR / `C=1` MTP-3 greedy / `C=4` MTP-3 sampled | `15.79 / 25.45 / 41.34 tok/s` | `15.86 / 25.51 / 41.28 tok/s` | `+0.41% / +0.24% / -0.15%` | `-0.8 W` at `C=4`; `8/8` review items hardened |

## Crucible v0.44.10: GLM-5.3-Flash Cold-Start, Prefill, and Decode Updates (ROCm 10.2)

As of `v0.44.10` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), GLM-5.3-Flash (`sc_2.60bpw`, `108.92 GB`) gains sequential single-shard streaming cold starts (`Fixes #69`), tiled prefill projections with shared KDA state, and a Q2 coarse draft head with `RM=1` WMMA and fused rollback (`188/188` zero-spill kernels, `7/7` `CRUCIBLE_EXACT=1` raw token-ID parity).

| GLM-5.3-Flash workload (`sc_2.60bpw`, same-prompt ABAB) | Baseline (`v0.44.9` / prefill-only) | `v0.44.10` | Delta | Notes |
|---|---:|---:|---:|---|
| Cold start to ready (`108.92 GB`, evicted) | `93.5 s` (`20.0 GiB` RSS, `609 MiB` swap) | `39.8 s` (`982 MiB` RSS, `0 MiB` swap) | `20.8x` lower RSS | `1` open shard fd, `2,126` `fadvise` evictions |
| Cold `16K` prefill (`16,195` tok, vs `v0.44.9`) | `609.4 tok/s` (`26.53 s`) | `665.7 tok/s` (`24.28 s`) | `+9.24%` | `141.0 W`, `2,784 MHz` |
| Cold `32K` prefill (`32,570` tok, vs `v0.44.9`) | `606.5 tok/s` (`53.73 s`) | `659.7 tok/s` (`49.39 s`) | `+8.78%` | `139.9 W`, `2,756 MHz` |
| `C=1` MTP-3 greedy decode (ABAB vs prefill-only) | `24.54 tok/s` | `25.46 tok/s` | `+3.75%` | `-1.7 W` vs prefill-only |
| `C=4` MTP-3 sampled decode (ABAB `T=1.0, top_p=0.95`, vs prefill-only) | `37.43 tok/s` | `40.45 tok/s` | `+8.07%` | `-0.7 W` vs prefill-only |

Qwen4 `4.08 HQ` (`1,155/1,155` zero-spill, `5/5` `CRUCIBLE_EXACT=1` parity) overlaps sampled solo MTP catch-up and removes one redundant `choice_` D2H sync per draft step (`C=1` sampled `108.59 -> 108.88 tok/s`, `+0.27%`, `19.47 ms/round` vs `19.54 ms` greedy; `C=16` sampled `368.77 -> 371.21 tok/s`, `+0.66%`).

## Crucible v0.44.9: Paired ABAB Updates and Inkling 2 Mini 4-Pack Shootout (ROCm 10.2)

As of `v0.44.9` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), paired interleaved ABAB runs measured the penalty-aware GPU top-k shortlist, Qwen4 expert-ordered route compaction, Flash-Next spill-free grouped keyed-sampled MTP drafts, and the prebuilt Inkling 2 Mini plugin (`libcrucible_inkling2.so`).

### Penalty-aware shortlist, Qwen4 wide routing, and Flash-Next grouped drafts (`P=1.5`, `384` tokens)

All Qwen4 (`4.08 HQ`) and Flash-Next (`4.05 bpw`) runs used the vendor non-thinking sampled preset (`T=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`) and matched `100%` raw token-ID SHA-256 digests under `CRUCIBLE_EXACT=1` (including `16/16` Qwen4 and `4/4` Flash-Next concurrent streams).

| Model and mode | `v0.44.8` baseline (tok/s) | Shortlist only (tok/s) | `v0.44.9` final (tok/s) | Cumulative gain vs `v0.44.8` | Final PPT (W) |
|---|---:|---:|---:|---:|---:|
| Qwen4 `4.08 HQ`, `C=1` AR | `69.48` | `70.45` | `70.47` | `+1.4%` | `95.1 W` |
| Qwen4 `4.08 HQ`, `C=1` MTP-7 | `107.41` | `111.78` | `111.82` | `+4.1%` | `94.3 W` |
| Qwen4 `4.08 HQ`, `C=12` MTP-7 | `309.07` | `328.90` | `336.78` | `+9.0%` | `111.5 W` (`-8.9 W` vs shortlist) |
| Qwen4 `4.08 HQ`, `C=16` MTP-7 | n/a | `353.63` | `368.98` | `+4.3%` vs shortlist | `111.9 W` (`-9.3 W` vs shortlist) |
| Flash-Next `4.05 bpw`, `C=1` AR | `38.21` | `38.46` | `38.46` | `+0.7%` | `103.3 W` |
| Flash-Next `4.05 bpw`, `C=1` MTP-7 | `66.25` | `68.21` | `68.27` | `+3.0%` | `104.6 W` |
| Flash-Next `4.05 bpw`, `C=4` MTP-7 | `108.09` | `112.08` | `119.86` | `+10.9%` | `121.7 W` (`-1.6 W` vs shortlist) |

Flash-Next `C=1` greedy MTP-7 measured `66.32 -> 66.52 tok/s` (`+0.30%`, `102.1 W`).

### Inkling 2 Mini 4-Pack Shootout (`libcrucible_inkling2.so`, `63/63` zero-spill kernels)

Measured on `512`-token prompts across `5` interleaved pairs (`63` decode tokens per mode, `performance` profile). All four Phase 2 kernel commits preserved bit-exact `kl = 0` parity across `256` full-vocabulary logit rows and `2,224,512` router IDs.

| Pack | KL vs Native (`256` rows) | Top-1 agreement | `512`-tok prefill | `spec=0` (AR) | `spec=3` | `spec=7` | `spec=7` PPT (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SAGE EXL3 (`4.09 bpw`)** | `0.01192 nats` | `96.09%` | `418.0 tok/s` | `37.8 tok/s` | `69.8 tok/s` | `92.9 tok/s` | `129.2 W` |
| **turboderp EXL3 (`sc_5.10 bpw`)** | `0.00707 nats` | `95.70%` | `413.0 tok/s` | `32.3 tok/s` | `63.5 tok/s` | `84.1 tok/s` | `127.9 W` |
| **Hybrid (Native exp + SAGE K6)** | `0.00627 nats` | `97.27%` | `156.1 tok/s` | `30.1 tok/s` | `44.7 tok/s` | `53.7 tok/s` | `131.5 W` |
| **Native (`NVFP4/MXFP8` ref)** | `0.00000 nats` | `100.00%` | `145.2 tok/s` | `22.9 tok/s` | `37.1 tok/s` | `44.8 tok/s` | `128.0 W` |

## Crucible v0.44.8: Greedy Roofline vs Vendor Sampled (ROCm 10.2, 102-Arm Sweep)

As of `v0.44.8` (Dec 12, 2026), all `102` arms across `12` suites ran on one AMD Ryzen AI Max+ 395 system (Radeon 8060S `gfx1151`, 128 GB unified memory, ROCm 10.2, `platform_profile=performance`, isolated runs with zero concurrent GPU work).
Power and GPU clock telemetry sampled `power1_average` and `pp_dpm_sclk` at 100 ms intervals during every arm.

### Why show both greedy and vendor-sampled decoding?

Greedy decoding (`T=0`) is myopic: it always picks the single highest-probability next token.
When a model faces a 51% vs 49% choice during reasoning or tool calling, greedy takes the same wrong turn on every retry.
Repeated thoughts reinforce the same next token and trap the model in loops.

Modern reasoning models are trained with sampled rollouts, not greedy decoding.
For daily coding use, set `temperature > 0` with `top_p`, `top_k`, and `presence_penalty` at the model producer's recommended values.
In `v0.44.8`, Crucible applies those family defaults automatically when the request omits them, while explicit `temperature: 0` stays strictly greedy.

We publish both columns side by side: greedy gives an apples-to-apples engine ceiling against public leaderboards, and vendor-sampled shows the speed you get in daily coding work.

### Power regimes: 140 W boost prefill vs bandwidth-bound decode

- **Cold prefill is compute-bound and holds `140 W` boost continuously:** Qwen4 `4.08 HQ` reaches `4,616 tok/s` at `16K` (`3.42 s`), `4,498 tok/s` at `32K` (`7.04 s`), and `4,119 tok/s` at `122K` (`29.59 s`, `140.0 W`). During a 4-minute continuous soak (`52` back-to-back `16K` prefills), the GPU held `139.9 W` (`2,676 to 2,690 MHz`) throughout.
- **Sustained decode is memory-bandwidth-bound and runs below the `140 W` prefill boost ceiling:** Single-stream MTP decode draws `103 to 123 W` (`89 to 112 W` AR) at `2,883 to 2,900 MHz`, and multi-stream decode draws `111 to 138 W` because LPDDR5X-8533 memory bandwidth caps throughput before power does.

### 1. Qwen4-35B-A3B (`4.08 bpw HQ` and `5.05 bpw`)

Vendor-sampled settings (thinking off): `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`.
Thinking on (`2,048` cap): `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0`.
Decode runs generated `384` output tokens with MTP-7.
Exact AR-vs-MTP token-ID SHA-256 parity matched on every `C=1`, `C=4`, and `C=8` pair (`C=12` and `C=16` ran with default `CRUCIBLE_EXACT=0`).

| Pack and mode | Build | Greedy AR -> MTP-7 (tok/s) | Vendor-sampled AR -> MTP-7 (tok/s) | MTP-7 PPT (W) | Median clock |
|---|---|---:|---:|---:|---:|
| `4.08 HQ`, `C=1` | `v0.44.7` | `72.08 -> 138.63` | `71.27 -> 122.91` | `116.4 / 112.4` | `2,898 MHz` |
| `4.08 HQ`, `C=1` | `v0.44.8` | `70.34 -> 138.09` | `69.35 -> 121.35` | `116.5 / 112.1` | `2,896 MHz` |
| `4.08 HQ`, `C=1` (thinking on) | `v0.44.8` | `69.70 -> 128.29` | `69.03 -> 115.98` | `115.8 / 115.0` | `2,900 MHz` |
| `4.08 HQ`, `C=4` | `v0.44.8` | `181.76 -> 245.67` | `175.22 -> 241.39` | `123.0 / 122.0` | `2,898 MHz` |
| `4.08 HQ`, `C=8` | `v0.44.8` | `248.76 -> 285.78` | `239.06 -> 275.07` | `127.8 / 123.7` | `2,899 MHz` |
| `4.08 HQ`, `C=12` | `v0.44.7` | `286.00 -> 397.53` | `263.78 -> 303.48` | `122.1 / 112.2` | `2,900 MHz` |
| `4.08 HQ`, `C=12` | `v0.44.8` | `272.76 -> 386.74` | `261.05 -> 370.49` (`+22.1%`) | `125.1 / 121.7` | `2,899 MHz` |
| `4.08 HQ`, `C=16` | `v0.44.8` | `297.50 -> 399.25` | `281.47 -> 383.12` | `127.0 / 118.1` | `2,900 MHz` |
| `5.05 bpw`, `C=1` | `v0.44.8` | `59.38 -> 101.18` | `58.82 -> 98.51` | `105.2 / 103.3` | `2,898 MHz` |
| `5.05 bpw`, `C=12` | `v0.44.8` | `266.35 -> 331.56` | `249.59 -> 313.54` | `114.6 / 111.3` | `2,900 MHz` |

| Pack and prefill workload | Build | Prompt tokens (cached) | Speed (tok/s) | TTFT | Measured PPT (mean / range) | Median clock |
|---|---|---:|---:|---:|---:|---:|
| `4.08 HQ`, cold `4K` | `v0.44.8` | `4,020` (`0`) | `4,283.17` | `0.939 s` | `92.7 W` (`55 to 113`) | `1,877 MHz` |
| `4.08 HQ`, cold `16K` (boost) | `v0.44.8` | `15,803` (`0`) | `4,615.54` | `3.424 s` | `140.1 W` (`111 to 152`) | `2,717 MHz` |
| `4.08 HQ`, cold `32K` (boost) | `v0.44.8` | `31,689` (`0`) | `4,498.49` | `7.044 s` | `150.3 W` (`140 to 154`) | `2,784 MHz` |
| `4.08 HQ`, cold `122K` (boost) | `v0.44.8` | `121,864` (`0`) | `4,119.07` | `29.585 s` | `140.0 W` (`123 to 147`) | `2,708 MHz` |
| `4.08 HQ`, cold `16K` (post-4m soak) | `v0.44.8` | `15,805` (`0`) | `4,529.60` | `3.489 s` | `139.6 W` (`133 to 143`) | `2,677 MHz` |
| `4.08 HQ`, cold `32K` (post-4m soak) | `v0.44.8` | `31,691` (`0`) | `4,412.23` | `7.183 s` | `139.7 W` (`130 to 144`) | `2,683 MHz` |
| `4.08 HQ`, warm `64K` + `2K` tail | `v0.44.7` | `63,476` (`61,440`) | `2,949.2` | `0.691 s` | `137.1 W` | `2,750 MHz` |
| `4.08 HQ`, warm `64K` + `2K` tail | `v0.44.8` | `63,476` (`61,440`) | `3,026.8` | `0.673 s` | `137.6 W` | `2,786 MHz` |
| `5.05 bpw`, cold `16K` (boost) | `v0.44.8` | `15,803` (`0`) | `4,578.75` | `3.451 s` | `125.0 W` (`52 to 150`) | `2,502 MHz` |
| `5.05 bpw`, cold `32K` (boost) | `v0.44.8` | `31,689` (`0`) | `4,443.61` | `7.131 s` | `150.7 W` (`134 to 155`) | `2,760 MHz` |

### 2. GLM-5.3-Flash (`sc_2.60bpw`)

Vendor-sampled settings: `temperature=1.0`, `top_p=0.95`, `top_k=0`, `presence_penalty=0`.
Decode runs generated `384` output tokens with MTP-3.
Every `v0.44.8` AR-vs-MTP-3 pair matched exact token-ID SHA-256 digests.

| Concurrency | Build | Greedy AR -> MTP-3 (tok/s) | Vendor-sampled AR -> MTP-3 (tok/s) | MTP-3 PPT (W) | Median clock |
|---|---|---:|---:|---:|---:|
| `C=1` | `v0.44.7` | `15.73 -> 29.18` | `15.45 -> 27.27` | `103.9 / 105.0` | `2,900 / 2,849 MHz` |
| `C=1` | `v0.44.8` | `15.71 -> 28.74` | `15.58 -> 27.28` | `104.2 / 104.7` | `2,900 / 2,883 MHz` |
| `C=4` | `v0.44.7` | `41.03 -> 47.15` | `35.41 -> 42.79` | `121.5 / 118.1` | `2,899 / 2,810 MHz` |
| `C=4` | `v0.44.8` | `39.62 -> 57.02` (`+20.9%`) | `36.07 -> 49.64` (`+16.0%`) | `125.7 / 123.5` | `2,899 / 2,854 MHz` |

| Prefill workload | Build | Prompt tokens | Speed (tok/s) | TTFT | Measured PPT | Median clock |
|---|---|---:|---:|---:|---:|---:|
| Cold `16K` | `v0.44.7` | `16,103` | `557.52` | `28.883 s` | `129.2 W` | `2,859 MHz` |
| Cold `16K` | `v0.44.8` | `16,103` | `616.24` (`+10.5%`) | `26.131 s` | `135.5 W` | `2,804 MHz` |
| Cold `32K` | `v0.44.7` | `32,019` | `545.83` | `58.661 s` | `133.3 W` | `2,855 MHz` |
| Cold `32K` | `v0.44.8` | `32,019` | `611.97` (`+12.1%`) | `52.321 s` | `138.9 W` | `2,809 MHz` |

### 3. Qwen3.8-Flash-Next (`4.05 bpw`, `CRUCIBLE_PF_LAUNCH_ROWS=8192+128`)

Vendor-sampled settings (thinking off): `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`.
Decode runs generated `384` output tokens with MTP-7.

| Concurrency | Build | Greedy AR -> MTP-7 (tok/s) | Vendor-sampled AR -> MTP-7 (tok/s) | MTP-7 PPT (W) | Median clock |
|---|---|---:|---:|---:|---:|
| `C=1` | `v0.44.7` | `38.50 -> 90.49` | `38.20 -> 82.69` | `125.2 / 122.3` | `2,895 MHz` |
| `C=1` | `v0.44.8` | `38.34 -> 90.20` | `38.13 -> 82.81` | `123.2 / 121.5` | `2,892 MHz` |
| `C=4` | `v0.44.7` | `97.15 -> 149.14` | `92.96 -> 132.85` | `134.5 / 129.9` | `2,897 MHz` |
| `C=4` | `v0.44.8` | `96.97 -> 142.71` | `91.90 -> 132.08` | `137.8 / 131.9` | `2,898 MHz` |

| Prefill workload (`v0.44.8`) | Prompt tokens | Speed (tok/s) | TTFT | Measured PPT (mean / range) | Median clock |
|---|---:|---:|---:|---:|---:|
| Cold `16K` (boost) | `15,792` | `2,085.35` | `7.573 s` | `137.4 W` (`25 to 157`) | `2,728 MHz` |
| Cold `32K` (boost) | `31,678` | `2,062.06` | `15.362 s` | `142.4 W` (`131 to 154`) | `2,665 MHz` |
| Cold `122K` (boost) | `121,853` | `1,983.35` | `61.438 s` | `139.9 W` (`113 to 149`) | `2,649 MHz` |
| Cold `16K` (post-122K warm) | `15,792` | `2,059.26` | `7.669 s` | `139.7 W` (`131 to 144`) | `2,644 MHz` |
| Cold `32K` (post-122K warm) | `31,678` | `2,051.06` | `15.445 s` | `139.8 W` (`127 to 145`) | `2,642 MHz` |

## Reproducible long-context suite (4K to 1M)

`tools/bench_prompts.py` builds deterministic, license-clean prompts for three workloads that separate speculative
decoding behavior: `prose` (original technical narrative), `code` (C++20 module implementation), and `copy` (verbatim
retrieval and 2-field edit of a target specification placed at 50% context depth).

Measured live on Radeon 8060S (128 GB, ROCm 7.2.4, performance power profile, Dec 4, 2026, `v0.42.6`, greedy
decoding at `temperature 0`, `--prefill 4096 --spec 7 --lookup 7 --n 256`, 1 run per cell, 255 decode tokens). Prefill
rates are the average over the whole prompt (median of the 3 workloads `prose`, `code`, and `copy`, 1 run each), plus
the incremental depth-segment rate `(N1 - N0) / (T1 - T0)` derived from the runs at 2 tiers. Decode rates are measured
at that context depth. In every `copy` run, all 255 generated tokens (about half of the 524-token block, including
both edits) matched the edited target block verbatim. The binary of the sweep is not recorded. The MTP code path is the
same in v0.42.0 to v0.42.6. The DFlash2 rows finished before the v0.42.3 NaN-row fix. That fix does not change the
tokens of normal rows.

### Qwen3.8-Flash-Next (EXL3 4.05 bpw, MTP (`mtp.fc` K5) + prompt lookup, 4K to 512K YaRN)

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/flashnext-405-decode-by-workload-dark.svg"><img src="img/flashnext-405-decode-by-workload-light.svg" width="412" alt="Line chart: Flash-Next 4.05 bpw: Decode at depth, greedy decode speed at this context depth (MTP (mtp.fc K5) + lookup, --spec 7 --lookup 7; 512K yarn:2 test mode), in tokens per second: copy from 121.1 at 4K to 104.4 at 512K; code from 84.5 at 4K to 74.7 at 512K; prose from 52.0 at 4K to 49.1 at 512K. v0.42.6, Dec 4, 2026."></picture>
</p>

The 512K row ran with `CRUCIBLE_ROPE_MODE=yarn:2`, a test-only mode that applies YaRN from token 0; the served `long`
layout uses `auto:2`.

| Context | RoPE mode | Prompt tokens | Prefill avg over whole prompt (median, 3 workloads, 1 run each) | Prefill segment at depth `(N1-N0)/(T1-T0)`, derived from 2 tiers | `prose` decode at depth (greedy) | `code` decode at depth (greedy) | `copy` decode at depth (greedy) |
|---|---|---:|---:|---:|---:|---:|---:|
| 4K | plain | 3,584 | 1,925 tok/s | 1,925 tok/s | 52.0 tok/s | 84.5 tok/s | 121.1 tok/s |
| 32K | plain | 32,256 | 2,143 tok/s | 2,173 tok/s | 53.0 tok/s | 79.1 tok/s | 122.7 tok/s |
| 128K | plain | 130,560 | 2,059 tok/s | 2,033 tok/s | 50.6 tok/s | 82.9 tok/s | 118.6 tok/s |
| 256K | plain | 261,632 | 1,783 tok/s | 1,574 tok/s | 50.5 tok/s | 85.9 tok/s | 111.8 tok/s |
| 512K | `yarn:2` | 523,776 | 1,497 tok/s | 1,290 tok/s | 49.1 tok/s | 74.7 tok/s | 104.4 tok/s |

Reproduce the Flash-Next suite:

```sh
python3 tools/bench_prompts.py --suite-dir /tmp/flashnext-bench --tiers 4k,32k,128k,256k,512k \
  --reserve 512 --checkpoint ~/models/Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6
CRUCIBLE_ROPE_MODE=yarn:2 build/engine/crucible gen ~/models/Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6 \
  --ids-file /tmp/flashnext-bench/copy_512k.ids --ctx 524288 --prefill 4096 --spec 7 --lookup 7 --n 256
```

### Qwen4-35B-A3B (4K to 1M summary, greedy)

Full per-context tables, `MTP + lookup` vs `DFlash2` comparisons, and the reproducible `v0.42.13` head-to-head comparison against `Gufo v0.40.0` and `llama.cpp` (Vulkan and ROCm) live in [QWEN4.md](QWEN4.md). Summary at `4K`
(`3,584` prompt tokens) and `1M` (`1,048,064` prompt tokens, native 1M context, `CRUCIBLE_PLE_HOST=1`, greedy
`temperature 0`, `--spec 7 --lookup 7`, performance profile, Radeon 8060S, ROCm 7.2.4, Dec 4, 2026, `v0.42.6`):

| Checkpoint and drafter | 4K / 1M prefill avg over whole prompt (median, 3 workloads, 1 run each) | 4K `prose` / `code` / `copy` decode at depth (greedy) | 1M `prose` / `code` / `copy` decode at depth (greedy) |
|---|---:|---:|---:|
| EXL3 `5.05 bpw` (K8 `mtp.fc_hidden` + prompt lookup) | 3,358 / 1,908 tok/s | 69.4 / 107.7 / 178.3 tok/s | 55.6 / 73.7 / 140.5 tok/s |
| Official `FP8` (BF16 `mtp.fc_hidden` + prompt lookup) | 1,385 / 1,059 tok/s | 55.3 / 68.6 / 116.7 tok/s | 40.9 / 53.1 / 99.0 tok/s |


Reproduce the Qwen4 suite:

```sh
python3 tools/bench_prompts.py --suite-dir /tmp/qwen4-bench --tiers 4k,32k,128k,256k,512k,1m \
  --reserve 512 --checkpoint ~/models/Qwen4-35B-A3B-EXL3-5.05bpw
CRUCIBLE_PLE_HOST=1 build/engine/crucible-qwen4 gen ~/models/Qwen4-35B-A3B-EXL3-5.05bpw \
  --ids-file /tmp/qwen4-bench/copy_1m.ids --ctx 1048576 --prefill 4096 --spec 7 --lookup 7 --n 256
```

## Published main results: October 3, 2026

Engine source: `origin/main` `c286bda`, with bulk prefill rows set to 4,096.
The engine and all 46 recorded source hashes match that published main commit.
The suite uses the 3.05 checkpoint and the fixed committed prompt IDs.

| Prompt tokens | Prefill tok/s | Compute TTFT s | Percent of 2,310 tok/s reference |
|---:|---:|---:|---:|
| 4,096 | 1,193.87 | 3.431 | 51.68% |
| 16,384 | 1,275.75 | 12.843 | 55.23% |
| 65,536 | 1,185.11 | 55.300 | 51.30% |

Each long run measures prefill through one target ID, with no warmup or decode loop.
The 64K small-row comparison is not run because it exceeds the 300-second execution limit.
The 2,310 tok/s reference includes EXL3 decode work. It does not model every long-context cost.

| Prompt | Serial tok/s | Serial ceiling % | Spec2 tok/s | Spec2 ceiling % | Accept % | Serial TTFT s | Spec2 TTFT s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code Fibonacci | 34.31 | 64.50 | 65.12 | 62.86 | 91.96 | 0.144 | 0.155 |
| Chat planning | 34.28 | 64.45 | 49.35 | 64.66 | 55.26 | 0.154 | 0.167 |
| Prose story | 34.31 | 64.49 | 50.34 | 65.08 | 56.00 | 0.155 | 0.167 |
| Copy Python | 34.31 | 64.49 | 67.44 | 62.77 | 99.07 | 0.288 | 0.324 |

All four measured 160-ID speculative sequences match their serial sequences.
The short run uses one warmup and one measured repetition per mode.
The full-head spec2 ceilings are 103.59, 76.33, 77.35, and 107.43 tok/s, respectively.
They use the 27.41 ms R=3 weight-read floor and measured delivered IDs per forward.
These percentages are model ratios, not hardware utilization measurements.

Bulk chat IDs differ from the earlier `e0bf131` small-row chat IDs.
The other three short outputs remain equal. Do not claim cross-path bitwise equality or an exact chat speedup.
Raw main evidence ([bench/suite/results/2026-10-03-main-c286bda/README.md](../bench/suite/results/2026-10-03-main-c286bda/README.md)) includes commands, hashes, complete IDs, and logs.

## Three-repetition spread: published main 093fc4c

These six sessions use the newest published main available when they entered the queue.
Main `a60dfe2` was published during the wait. Its post-push regression is separate.
Every workload has three genuine measurements. All six process exit codes are zero.
All 46 engine source hashes match the exact `093fc4c` archive.
All short serial/spec2 pairs and all repeated output sequences match exactly.

Values below use **min / median / max**.

| Prompt tokens | Prefill tok/s | Compute TTFT s | Percent of 2,310 tok/s reference |
|---:|---|---|---|
| 4,096 | 1,245.95 / 1,268.30 / 1,272.63 | 3.219 / 3.230 / 3.287 | 53.94 / 54.90 / 55.09 |
| 16,384 | 1,278.20 / 1,286.31 / 1,293.91 | 12.662 / 12.737 / 12.818 | 55.33 / 55.68 / 56.01 |
| 65,536 | 1,172.26 / 1,185.20 / 1,189.86 | 55.079 / 55.295 / 55.906 | 50.75 / 51.31 / 51.51 |

One long session serves all three lengths, with no warmup and one target ID per length.
The context allocation fits the 64K request for every long measurement.
The short sessions use one discarded warmup per mode and 160 measured output IDs.

| Prompt | Serial tok/s | Full-head spec2 tok/s | Serial TTFT s | Spec2 TTFT s |
|---|---|---|---|---|
| Code Fibonacci | 34.488 / 34.603 / 34.638 | 65.279 / 65.716 / 66.395 | 0.144 / 0.144 / 0.147 | 0.153 / 0.155 / 0.157 |
| Chat planning | 34.596 / 34.625 / 34.626 | 49.499 / 49.528 / 49.555 | 0.154 / 0.154 / 0.155 | 0.167 / 0.167 / 0.167 |
| Prose story | 34.611 / 34.614 / 34.621 | 50.475 / 50.519 / 50.533 | 0.154 / 0.155 / 0.155 | 0.167 / 0.167 / 0.179 |
| Copy Python | 34.612 / 34.617 / 34.622 | 67.628 / 67.636 / 67.694 | 0.288 / 0.288 / 0.288 | 0.324 / 0.325 / 0.344 |

Median serial ceiling ratios are 65.06%, 65.10%, 65.08%, and 65.08%, respectively.
Median spec2 ceiling ratios are 63.44%, 64.89%, 65.31%, and 62.96%, respectively.
The model still uses the 27.41 ms R=3 floor and representative expert union of 22.4.
These are model ratios, not hardware utilization measurements.
The short TTFT spread includes isolated increases above five percent. Do not treat one sample as stable performance.

The tables above preserve the min, median, and max rates and TTFT values from those six runs.
The repaired spread tool rejects renamed copies as independent samples.
It also protects primary inputs and rechecks their hashes before publication.

## Three-repetition spread: frozen main 45c3f0e

These six sessions freeze published main `45c3f0e`. They are not current-main `c5dfa33` results.
All 61 source hashes match the archive in every report. Every workload has three genuine measurements.
All repeated output sequences match. Each short serial/spec2 pair has 160 equal IDs.
Values use **min / median / max**.

| Prompt tokens | Prefill tok/s | Compute TTFT s | Percent of 2,310 tok/s reference |
|---:|---|---|---|
| 4,096 | 1103.204 / 1314.965 / 1349.608 | 3.035 / 3.115 / 3.713 | 47.758 / 56.925 / 58.425 |
| 16,384 | 1267.617 / 1321.632 / 1331.127 | 12.308 / 12.397 / 12.925 | 54.875 / 57.213 / 57.625 |
| 65,536 | 1155.110 / 1201.228 / 1206.973 | 54.298 / 54.557 / 56.736 | 50.005 / 52.001 / 52.250 |

| Prompt | Serial tok/s | Full-head spec2 tok/s | Median serial ceiling % | Median spec2 ceiling % |
|---|---|---|---:|---:|
| Code Fibonacci | 35.919 / 36.380 / 36.606 | 68.725 / 69.517 / 69.982 | 68.393 | 67.107 |
| Chat planning | 36.032 / 36.521 / 36.596 | 51.315 / 51.829 / 52.029 | 68.658 | 67.901 |
| Prose story | 36.061 / 36.437 / 36.557 | 52.466 / 52.709 / 52.871 | 68.501 | 68.145 |
| Copy Python | 36.296 / 36.323 / 36.565 | 70.627 / 70.727 / 71.036 | 68.286 | 65.837 |

The 4K range is wide. Do not use one sample as a stable performance claim.
Percentages are analytical model ratios, not measured hardware utilization.
The tables above preserve the min, median, and max rates from all six frozen `45c3f0e` sessions.

## Post-push regression check

The command in [the suite guide](../bench/suite/README.md#post-push-regression) runs two short prompts and 4K prefill.
One checkpoint load serves serial/spec2 warmups, measured decode, and the first 4K target ID.
It compares complete IDs and rates with frozen published main reports.
The default threshold is five percent for throughput decreases and TTFT increases.
The tool returns nonzero on missing data, changed IDs, failed processes, or larger slowdowns.
A completed `c286bda` smoke passes all five comparisons with exact baseline IDs.
Its conservative admission estimate is 104.18 seconds.
The exact published `a60dfe2` regression also returns zero and passes all five comparisons.
Its two serial rates increase by 1.73% and 2.00%. Its two spec2 rates increase by 2.85% and 1.09%.
Its 4K prefill rate increases by 12.42%, with an 11.04% lower compute TTFT.
All five complete ID sequences match the frozen published baseline.
The `a60dfe2` run exited zero and passed all five comparisons.
This performance check does not replace the mandatory correctness gates.

## Historical engine measurements

These runs predate `bench/suite`. Their prompt sets and timing paths differ.
The entries below preserve that distinction.

| Workload | Branch and commit | Measured result | Ceiling model | Percent |
|---|---|---:|---:|---:|
| Serial, 3.05, 160 outputs | speculative-decoding branch `44450ab` | 34.24 to 34.62 tok/s | 53.19 tok/s weight model | 64.4 to 65.1% |
| Code Fibonacci, adaptive speculation | speculative-decoding branch `72fcd5a` | 97.2 tok/s | Workload ceiling not measured | n/a |
| Copy, adaptive speculation and lookup | speculative-decoding branch `72fcd5a` | 130.6 tok/s | Estimated 235 to 260 tok/s | 50.2 to 55.6% |
| 4K prefill, v33 | prefill branch `5431bde` | 1,375.2 tok/s | 2,310 tok/s current dataflow | 59.5% |
| 16K prefill, v33 | prefill branch `5431bde` | 1,304.4 tok/s | Context-specific ceiling not established | n/a |

Evidence:

- Recorded from October 2, 2026 development-branch runs before `bench/suite` existed.
- [Forward specification](FLASHNEXT_FORWARD.md#5-per-token-checkpoint-weight-byte-accounting), logical weight bytes.

The historical speculative runs use depth seven, a 32K adaptive draft head, and `--draft-q 0.3`.
The copy run also uses lookup depth seven.
Their percentages are estimates, not measured DRAM utilization.

The v33 prefill runs use a bulk path with different arithmetic from the small-row decode path.
The findings report oracle qualification and separate long-prompt checks.
Do not describe those prefill values as bitwise equality with serial recurrence.

## Fixed suite results: October 3, 2026

Engine source: speculative-decoding branch `44450ab`. Harness source: suite branch `933cd15`.
The run used the 3.05 checkpoint, one warmup, and one measured repetition.
It used the full draft head, depth two, and no lookup or adaptive policy.

| Prompt | Serial tok/s | Serial ceiling % | Spec tok/s | Acceptance % | Serial TTFT s | Spec TTFT s |
|---|---:|---:|---:|---:|---:|---:|
| Code Fibonacci | 34.11 | 64.13 | 65.90 | 91.96 | 0.385 | 0.389 |
| Chat planning | 34.16 | 64.21 | 50.49 | 57.43 | 0.451 | 0.463 |
| Prose story | 34.09 | 64.09 | 51.41 | 58.90 | 0.446 | 0.457 |
| Copy Python | 34.12 | 64.14 | 66.91 | 99.07 | 1.516 | 1.550 |

All four 160-ID speculative outputs match their serial outputs exactly.
One checkpoint load serves all 16 requests, including warmups.
Load plus plan preparation takes 33.97 seconds. The checkpoint loader itself reports 22.2 seconds.
The run uses `HSA_USERPTR_FOR_PAGED_MEM=0`.

The tables above and below record the timings and ceiling ratios from that run.
These short-prefill rates are not the bulk prefill measurements above.
The separate ceiling annotation applies the representative R=3 route model to measured acceptance.
It preserves the original raw report and records its SHA-256.

| Prompt | Full-head spec2 ceiling tok/s | Measured percent of ceiling |
|---|---:|---:|
| Code Fibonacci | 103.59 | 63.62% |
| Chat planning | 78.39 | 64.41% |
| Prose story | 79.47 | 64.69% |
| Copy Python | 107.43 | 62.29% |

These are weight-read estimates, not measured hardware utilization.
The two full-head drafts and R=3 verification give a 27.41 ms step floor.
The ceiling ratios apply the representative `R=3` route model to the measured acceptance from that run.

The published main table above contains the completed 4K, 16K, and 64K bulk measurements.
The 64K small-row case remains not run under the 300-second execution limit.
