"""Sysfs fixtures and power rejection, without a GPU."""
import itertools
import json
from threading import Event

import pytest

from tools.repro import bench_power as power
from tools.repro import readme_rows as rows


@pytest.fixture
def sensors(tmp_path, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_BENCH_SYSFS", str(tmp_path))
    profile = tmp_path / "firmware/acpi/platform_profile"
    profile.parent.mkdir(parents=True)
    profile.write_text("performance\n")
    device = tmp_path / "class/drm/card1/device"
    ppt = device / "hwmon/hwmon2/power1_average"
    ppt.parent.mkdir(parents=True)
    (device / "vendor").write_text("0x1002\n")
    ppt.write_text("120500000\n")
    (device / "pp_dpm_sclk").write_text("0: 300Mhz\n1: 2300Mhz *\n")
    return profile, ppt, device


def test_profile_is_not_an_opt_out(sensors, tmp_path):
    profile, ppt, _ = sensors
    profile.write_text("balanced")
    ppt.write_text("100000000")
    for flags in ([], ["--profile", "balanced"]):
        with pytest.raises(power.PowerError, match="balanced"):
            rows.main(["rows", "--url", "http://127.0.0.1:1/v1", "--out", str(tmp_path), *flags])
    assert not (tmp_path / "prompts.json").exists()
    assert power.Meter(allow_balanced=True).target == "100w_balanced"
    with pytest.raises(power.PowerError):
        power.Meter("burst", allow_balanced=True)
    profile.write_text("quiet")
    with pytest.raises(power.PowerError):
        power.Meter(allow_balanced=True)


def test_every_sample_must_agree_even_if_the_average_is_perfect():
    labels = {100: "100w_balanced", 120: "120w_sustained", 140: "140w_burst"}
    for values in itertools.product([100, 110, 120, 130, 140], repeat=4):
        expected = labels.get(values[0]) if len(set(values)) == 1 else None
        assert power.classify(values) == (expected or "mixed_power_invalid")
    assert power.classify([115, 125]) == "120w_sustained"
    assert power.classify([135, 145]) == "140w_burst"
    for values in ([], [120, float("nan")], [120, 120, 120, 140], [0]):
        assert power.classify(values) == "mixed_power_invalid"


def test_bookends_and_live_sampling(sensors, monkeypatch):
    profile, ppt, device = sensors
    meter = power.Meter()
    observed = Event()
    read = meter.sample
    count = 0

    def sample():
        nonlocal count
        count += 1
        if count == 2:
            ppt.write_text("119500000")
        row = read()
        if count == 2:
            observed.set()
        return row

    monkeypatch.setattr(meter, "sample", sample)
    value, rec = meter.measure(lambda: observed.wait(3))
    assert value and rec["power_regime"] == "120w_sustained"
    assert len(rec["samples"]) >= 3 and rec["sclk_median_mhz"] == 2300
    assert rec["ppt_min_w"] == 119.5 and rec["ppt_max_w"] == 120.5
    assert rec["ppt_mean_w"] == pytest.approx(119.5 + 1 / len(rec["samples"]))
    assert rec["test_sysfs"]
    assert power.check_power(rec, "120w_sustained") == "120w_sustained"
    with pytest.raises(power.PowerError):
        power.check_power(dict(rec, ppt_max_w=140), "120w_sustained")
    with pytest.raises(power.PowerError):
        meter.measure(lambda: profile.write_text("balanced"))
    profile.write_text("performance")
    (device / "pp_dpm_sclk").write_text("0: 300Mhz")
    with pytest.raises(power.PowerError):
        meter.measure(lambda: None)


def test_fail_closed_on_missing_or_ambiguous_sensor(sensors):
    _, ppt, device = sensors
    ppt.write_text("bad")
    with pytest.raises(power.PowerError):
        power.Meter().sample()
    other = device / "hwmon/hwmon3/power1_average"
    other.parent.mkdir()
    other.write_text("120000000")
    with pytest.raises(power.PowerError):
        power.Meter()


def test_reject_transition_and_wrong_regime_even_on_last_sample(sensors, tmp_path):
    _, ppt, _ = sensors
    meter = power.Meter()
    # The sampler must see one complete reading, even during the transition.
    burst_reading = ppt.with_suffix(".next")
    burst_reading.write_text("140000000")
    with pytest.raises(power.PowerError, match="mixed_power_invalid") as error:
        meter.measure(lambda: burst_reading.replace(ppt))
    assert error.value.record["ppt_max_w"] == 140
    with pytest.raises(power.PowerError, match="140w_burst"):
        meter.measure(lambda: None)
    _, burst = power.Meter("burst").measure(lambda: 7)
    assert burst["power_regime"] == "140w_burst"
    ppt.write_text("120000000")
    _, sustained = meter.measure(lambda: None)
    runs = [{"values": {"d3": 42}, "power": rec} for rec in (sustained, burst)]
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"rows": ["d3"], "runs": runs, "median": {"d3": 42},
                                "platform_profile": "performance", "power_regime": "120w_sustained"}))
    with pytest.raises(power.PowerError):
        rows.main(["table", str(path)])


def test_preheat_requires_consecutive_target_samples_and_excludes_burst(sensors, monkeypatch):
    _, ppt, _ = sensors
    meter = power.Meter()
    monkeypatch.setattr(power, "STABLE_SECONDS", 0)
    ppt.write_text("140000000")
    steps = iter([120, 140, 120, 120, 120])
    calls = []

    def warm():
        calls.append(next(steps))
        ppt.write_text(str(calls[-1] * 1000000))

    # Each step needs exactly one end sample. Keep the periodic read outside
    # the preheat window so it cannot sample a partial write or count a step twice.
    with monkeypatch.context() as patch:
        patch.setattr(power, "INTERVAL", 120)
        meter.preheat(warm)
    assert calls == [120, 140, 120, 120, 120]
    assert meter.measure(lambda: None)[1]["ppt_max_w"] == 120
    with pytest.raises(power.PowerError, match="preheat"):
        power.Meter("burst").preheat(lambda: None, timeout=0)


def test_preheat_restarts_on_a_burst_between_warm_requests(sensors, monkeypatch):
    meter = power.Meter()
    monkeypatch.setattr(power, "STABLE_SECONDS", 0)
    readings = iter([(120, 120), (120, 120), (140, 120), (120, 120), (120, 120)])
    runs = []

    def capture(_warm):
        start, end = next(readings)
        runs.append((start, end))
        t = len(runs) / 10
        return None, [(t, start, 2100), (t+0.05, end, 2100)]

    monkeypatch.setattr(meter, "_capture", capture)
    meter.preheat(lambda: None)
    assert len(runs) == 5


def test_balanced_history_stays_separate(sensors, tmp_path):
    profile, ppt, _ = sensors
    profile.write_text("balanced")
    ppt.write_text("100000000")
    _, reading = power.Meter(allow_balanced=True).measure(lambda: None)
    path = tmp_path / "history.json"
    path.write_text(json.dumps({"rows": ["d3"], "runs": [{"values": {"d3": 3}, "power": reading}],
                                "platform_profile": "balanced", "power_regime": "100w_balanced"}))
    assert rows.main(["table", "--allow-balanced", str(path)]) == 0
    with pytest.raises(power.PowerError):
        rows.main(["table", str(path)])
    with pytest.raises(power.PowerError):
        rows.main(["table", "--allow-balanced", "--power-regime", "burst", str(path)])


def test_background_sensor_failure_reaches_caller(sensors, monkeypatch):
    meter = power.Meter()
    original = meter.sample
    started = Event()

    def sample():
        if started.is_set():
            raise power.PowerError("sensor lost")
        started.set()
        return original()

    monkeypatch.setattr(meter, "sample", sample)
    with pytest.raises(power.PowerError, match="sensor lost"):
        meter.measure(lambda: Event().wait(0.3))
