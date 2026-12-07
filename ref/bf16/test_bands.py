"""The next-token accuracy band of bf16.validate is a property of the text set (recorded per texts sha256), not one constant.

Nov 10: the new 16 chunks of the kl-ruler (texts sha 411b7210) give 0.7582, and the engine on the same positions gives 0.7581,
while the old set gives 0.7143 (engine 0.7146). One band 0.70 to 0.72 failed the new set although every numeric check passed."""
import json

import pytest

from bf16 import bands, tokens, validate

OLD = tokens.TEXTS_SHA256
NEW16 = "411b7210385776f6daca9c653f29ca793bfd4836d5ed9e931b3584e7c335b7e1"


def test_the_old_set_keeps_its_band():
    b = bands.band_of(OLD)
    assert (b["lo"], b["hi"]) == (0.70, 0.72)


def test_the_new_16_chunks_have_their_own_recorded_band_with_a_source():
    b = bands.band_of(NEW16)
    assert b["lo"] < 0.7582 < b["hi"]
    assert b["hi"] - b["lo"] <= 0.0201                       # the same width as the old band: it is moved, not widened
    assert "0.7581" in b["source"]                           # the independent number that sets it (engine rows)


def test_a_band_is_not_shared_between_text_sets():
    assert not bands.check(OLD, 0.7582)[0]                   # the new-set accuracy fails the old set
    assert not bands.check(NEW16, 0.7143)[0]                 # and the old-set accuracy fails the new set
    assert bands.check(OLD, 0.7143)[0] and bands.check(NEW16, 0.7582)[0]


def test_an_unknown_text_set_fails_with_the_way_to_set_a_band():
    ok, text = bands.check("ab" * 32, 0.71)
    assert not ok and "no accuracy band recorded" in text and "--band" in text and "bands.json" in text


def test_every_recorded_band_is_sane():
    for sha, b in bands.load().items():
        assert len(sha) == 64 and 0 < b["lo"] < b["hi"] < 1 and b["source"].strip(), sha


def _run(tmp_path, monkeypatch, capsys, sha, acc, extra=()):
    """validate.main with the numeric checks stubbed out: only the accuracy line is under test."""
    monkeypatch.setattr(validate, "numeric_checks", lambda a, say: acc, raising=False)
    rc = validate.main(["--out", str(tmp_path), "--texts", str(tmp_path / "t.json"), "--texts-sha256", sha, *extra])
    return rc, capsys.readouterr().out


def test_validate_reads_the_band_of_its_texts_sha(tmp_path, monkeypatch, capsys):
    rc, out = _run(tmp_path, monkeypatch, capsys, NEW16, 0.7582)
    assert rc == 0 and "PASS next-token accuracy of the argmax 0.7582" in out, out
    rc, out = _run(tmp_path, monkeypatch, capsys, OLD, 0.7582)
    assert rc == 1 and "FAIL next-token accuracy" in out and "0.7 to 0.72" in out, out


def test_band_on_the_command_line_is_for_an_unrecorded_set_only(tmp_path, monkeypatch, capsys):
    rc, out = _run(tmp_path, monkeypatch, capsys, "cd" * 32, 0.74, ["--band", "0.73,0.75"])
    assert rc == 0 and "not recorded" in out, out
    with pytest.raises(SystemExit):                         # a recorded band changes only in bands.json, with a source
        _run(tmp_path, monkeypatch, capsys, NEW16, 0.7582, ["--band", "0.70,0.80"])
