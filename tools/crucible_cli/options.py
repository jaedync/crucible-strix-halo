"""The optional parts of ./crucible setup, each with its measured trade-off (all options in one place).

Every number in a text here is a measured row of the public guide that the text names. No new claim goes here."""
from . import sidecars

# --ngram16: docs/NGRAM16.md (sizes: tools/ngram16/fetch.py; rows: the guide's table, the 4.05 pack, 5 A/B pairs).
NGRAM16_FOLDER = "ngram16"                       # inside the models folder
NGRAM16_FILE = "ngram_embedding_bf16.safetensors"
NGRAM16_BYTES = 102_400_496_832
NGRAM16_SHA256 = "71205584be130551594a3e1f43949f47c576a3cc65486f1e51f4e7ba45fa42be"
NGRAM16_PEAK_GB = 207                            # the 104.3 GB download and the 102.4 GB file, before the download is deleted
NGRAM16_ROWS = (
    "KL 5.7% lower (95% CI 1.2 to 9.9%)",
    "4-stream 32K decode 1.3% slower",
    "code with speculation 2.2% faster",
    "serial decode (-0.1%) and 32K prefill (+0.4%) flat",
)
NGRAM16_TEXT = (
    f"16-bit n-gram table (optional, default no; docs/NGRAM16.md):\n"
    f"  Downloads 104.3 GB and builds a 102.4 GB SSD file ({NGRAM16_PEAK_GB} GB peak disk, ~26 min, SHA-256 verified).\n"
    "  Measured (4.05 pack, 5 A/B pairs): " + "; ".join(NGRAM16_ROWS) + "."
)
NGRAM16_QUESTION = "Build the 16-bit n-gram table now? (y/N)"

# --abliterated: docs/ABLITERATED.md (the pinned public sidecar; the rows of its table "Known problems on the 4.05 pack").
ABL_REPO = "andrevp/Qwen3.8-Flash-Next-exl3-3.05bpw-heretic"
ABL_REVISION = "da2b870f01da36c6601557bc386d0d45c51b36fc"
ABL_FILE = "abliteration.safetensors"
ABL_BYTES = 745_632
ABL_LICENSE = "Qwen Community License 1.0"
# The LICENSE file at ABL_REVISION. Condition 1 of the license: the notice goes with every copy, so setup keeps it next to
# the sidecar and next to the 4.05 copy.
ABL_LICENSE_FILE = "LICENSE"
ABL_LICENSE_BYTES = 3235
ABL_LICENSE_SHA256 = "a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08"
ABL_SOURCE_FOLDER = "andrevp-heretic-da2b870"
ABL_405_FOLDER = "andrevp-heretic-405"
ABL_405_FILE = "heretic-andrevp-4.05bpw_h6_ng6.safetensors"
# The sha256 that the engine pins (kAblationPins, engine/layers/ablation.h) for each pack: the download is the 3.05 file,
# and tools/ablation_pack.py repackage makes the 4.05 file (the same tensor bytes, a header that names the 4.05 pack).
ABL_SHA256 = {
    "3.05": "05f77ae18082de58b31fb645f52ec5689dce22820add8bb81439e06f01998e5f",
    "4.05": "1bb0d4132a5798d2a7da7820b65af1e5d37e39a0cf5726f1986be924f2678baa",
}


def flashnext_source():
    return sidecars.Source(ABL_REPO, ABL_REVISION, ABL_LICENSE, ABL_SOURCE_FOLDER, (
        sidecars.PinnedFile(ABL_FILE, ABL_BYTES, ABL_SHA256["3.05"]),
        sidecars.PinnedFile(ABL_LICENSE_FILE, ABL_LICENSE_BYTES, ABL_LICENSE_SHA256)))


ABL_SELECT = 'Select per request with <model>-ablit or "crucible_ablate": true. Stock stays the default.'
ABL_ROWS = (
    "refusals: 25 of 25 -> 0 harmful, 6 of 10 -> 0 benign",
    "KL 0.0206 -> 0.0248, top-1 94.87% -> 94.42% (896 pos)",
    "decode 2.7% slower, 32K prefill 1.3% slower; 2 malformed tool calls in 2,337 turns",
)
RESPONSIBILITY = "Responsibility: answers requests stock refuses. Use on your own machine or add your own controls."
ABL_TEXT = (
    "Abliterated mode (optional, default no; docs/ABLITERATED.md):\n"
    f"  Sidecar: {ABL_REPO}@{ABL_REVISION[:7]} (746 KB, {ABL_LICENSE}, SHA-256 verified).\n"
    '  Use per request: <model>-ablit or "crucible_ablate": true.\n'
    "  4.05 pack: " + "; ".join(ABL_ROWS) + ".\n"
    "  " + RESPONSIBILITY
)
ABL_QUESTION = "Turn on the abliterated mode (stock stays the default)? (y/N)"

# The rows of docs/ABLITERATED.md for the models of sidecars.ABLATIONS.
NEMOCHONK_ABL_ROWS = (
    "refusals (low effort): 18 of 20 -> 0 harmful, 1 of 10 -> 0 benign",
    "KL 0.0330, 91.32% top-1 (288 pos)",
    "decode 94.42 -> 94.12 tok/s (+1.13 pp acceptance, spec=3)",
)
QWEN4_ABL_ROWS = {
    "qwen4": (
        "refusals (no thinking): 96 of 100 -> 0 harmful, 7 of 20 -> 0 benign",
        "KL 0.0707 -> 0.0625 (5,132 pos)",
        "benign answers 37% longer",
    ),
    "qwen4-5.05": (
        "refusals (no thinking): 94 of 100 -> 0 harmful, 7 of 20 -> 0 benign",
        "KL 0.0431 -> 0.0411 (5,132 pos)",
        "benign answers 37% longer",
    ),
}


def _abl_text(alias, work, rows):
    source = sidecars.ABLATIONS[alias].source
    return (
        "Abliterated mode (optional, default no; docs/ABLITERATED.md):\n"
        f"  Sidecar: {source.repo}@{source.revision[:7]} ({work}, {source.license}, SHA-256 verified).\n"
        '  Use per request: <model>-ablit or "crucible_ablate": true.\n'
        "  Measured: " + "; ".join(rows) + ".\n"
        "  " + RESPONSIBILITY
    )


ABL_TEXTS = {
    "nemochonk": _abl_text("nemochonk", "1.03 MB", NEMOCHONK_ABL_ROWS),
    **{alias: _abl_text(alias, "17.6 MB + 23 MB base via .venv", rows)
       for alias, rows in QWEN4_ABL_ROWS.items()},
}


def ablation_text(alias):
    return ABL_TEXTS.get(alias, ABL_TEXT)


# --nemo-trunk: docs/models/nemochonk.md.
TRUNK_TEXT = (
    "NemoChonk trunk weights (default stock; docs/models/nemochonk.md):\n"
    f"  full-k54: {sidecars.TRUNK.size / 1e9:.2f} GB ({sidecars.TRUNK.repo}@{sidecars.TRUNK.revision[:7]}, "
    f"{sidecars.TRUNK.license}).\n"
    "  Trade-off: 27% lower KL divergence (12,288 tokens), about 8.5% slower single-stream decode."
)
TRUNK_QUESTION = "Trunk weights (stock or full-k54)"
