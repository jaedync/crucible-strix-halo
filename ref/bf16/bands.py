"""The next-token accuracy band of `bf16.validate`: one band per text set, recorded by texts sha256 in `bands.json`.

The accuracy of the argmax against the real next token depends on the text (code prose mix): 0.714 on the old 16 chunks and
0.758 on the new 16 chunks of the kl-ruler. A band for one text set must not judge another. A band is set from a number that
does not come from the reference under test (for example the argmax accuracy of an engine on the same positions), with the
width of the old band (0.02), and it is recorded with its source. A text set with no band fails the check; the way to set one is
`--band LO,HI` for one run, then a row in `bands.json`.
"""
import json
import os

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bands.json")


def load(path=PATH):
    return json.load(open(path))


def band_of(sha, path=PATH):
    """{lo, hi, source} of a texts sha256, or None."""
    return load(path).get(sha)


def check(sha, acc, path=PATH, override=None):
    """(ok, text) for the accuracy `acc` of the text set `sha`. `override` is a (lo, hi) of the command line, used only
    for a set that has no recorded band."""
    b = band_of(sha, path)
    if b is None and override is None:
        return False, (f"next-token accuracy of the argmax {acc:.4f}: no accuracy band recorded for texts sha256 {sha[:8]}; "
                       "run again with --band LO,HI (a band from a source that is not this reference, for example an engine's "
                       "argmax accuracy on the same positions), then record it with its source in ref/bf16/bands.json")
    if b is None:
        lo, hi = override
        return lo <= acc <= hi, f"next-token accuracy of the argmax {acc:.4f} (band {lo:g} to {hi:g} from the command line, not recorded)"
    return b["lo"] <= acc <= b["hi"], f"next-token accuracy of the argmax {acc:.4f} (band {b['lo']:g} to {b['hi']:g}, recorded for texts sha256 {sha[:8]})"
