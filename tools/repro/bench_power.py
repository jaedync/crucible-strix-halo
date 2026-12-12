"""Read-only power qualification for local benchmark arms. All readings must agree."""

import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

# Disjoint acceptance bands, not estimates of the firmware limits.
BANDS = {"120w_sustained": 120, "140w_burst": 140, "100w_balanced": 100}
TOLERANCE_W = 5
INVALID = "mixed_power_invalid"
INTERVAL = 0.1
STABLE_SECONDS = 1.0
MIN_SAMPLES = 3


class PowerError(ValueError):
    def __init__(self, message, record=None):
        super().__init__(message)
        self.record = record or {"power_regime": INVALID}


def add_arguments(parser):
    parser.add_argument("--power-regime", choices=("sustained", "burst"), default="sustained")
    parser.add_argument("--allow-balanced", action="store_true", help="permit a separate historical 100 W run")
    parser.add_argument("--card", help="DRM card, e.g. card1 (required for multiple AMD GPUs)")


def target(profile, regime, allow_balanced):
    if profile == "balanced" and allow_balanced and regime == "sustained":
        return "100w_balanced"
    if profile != "performance" or regime not in ("sustained", "burst"):
        raise PowerError(f"Expected performance for {regime}, got {profile!r}. Only historical runs allow balanced.")
    return "120w_sustained" if regime == "sustained" else "140w_burst"


def classify(watts):
    for label, center in BANDS.items():
        if watts and all(abs(w - center) <= TOLERANCE_W for w in watts):
            return label
    return INVALID


def _summary(samples):
    if len(samples) < 2:
        raise PowerError("Missing power samples")
    times, watts, clocks = zip(*samples)
    if any(not math.isfinite(v) or v <= 0 for row in samples for v in row):
        raise PowerError("Invalid power or clock sample")
    if any(not 0 < b - a <= 5 * INTERVAL for a, b in pairwise(times)):
        raise PowerError("Gap in power samples")
    return {"power_regime": classify(watts), "ppt_mean_w": mean(watts), "ppt_min_w": min(watts),
            "ppt_max_w": max(watts), "sclk_median_mhz": median(clocks)}


def check_power(record, expected):
    """Recompute the label before pooling, including on replay of saved arms."""
    if expected not in BANDS or not record:
        raise PowerError("Missing power evidence")
    summary = _summary(record.get("samples", []))
    profile = "balanced" if expected == "100w_balanced" else "performance"
    if summary["power_regime"] != expected or record.get("platform_profile") != profile:
        raise PowerError(f"Expected {expected}, measured {summary['power_regime']}", record)
    if any(record.get(k) != v for k, v in summary.items()):
        raise PowerError("Power summary does not match the samples", record)
    return expected


def _read(path):
    try:
        return path.read_text().strip()
    except OSError as err:
        raise PowerError(f"Cannot read {path.name}: {err.strerror}") from err


class Meter:
    def __init__(self, regime="sustained", allow_balanced=False, card=None):
        self.test = "CRUCIBLE_BENCH_SYSFS" in os.environ
        root = Path(os.environ.get("CRUCIBLE_BENCH_SYSFS", "/sys"))
        self.profile_file = root / "firmware/acpi/platform_profile"
        self.profile = _read(self.profile_file)
        self.target = target(self.profile, regime, allow_balanced)
        devices = [d for d in (root / "class/drm").glob("card*/device")
                   if re.fullmatch(r"card[0-9]+", d.parent.name) and card in (None, d.parent.name)
                   and _read(d / "vendor") == "0x1002"]
        if len(devices) != 1:
            raise PowerError("Select one AMD DRM device with --card")
        self.card = devices[0].parent.name
        paths = list(devices[0].glob("hwmon/hwmon*/power1_average"))
        if len(paths) != 1:
            raise PowerError("Need one power1_average sensor on the selected card")
        self.ppt = paths[0]
        self.clock = devices[0] / "pp_dpm_sclk"

    @classmethod
    def from_args(cls, args):
        return cls(args.power_regime, args.allow_balanced, args.card)

    def sample(self):
        if _read(self.profile_file) != self.profile:
            raise PowerError("Platform profile changed during measurement")
        active = re.findall(r"(\d+)\s*MHz\s*\*\s*$", _read(self.clock), re.IGNORECASE | re.MULTILINE)
        raw = _read(self.ppt)
        if len(active) != 1 or not raw.isdecimal() or int(raw) <= 0 or not int(active[0]):
            raise PowerError("Invalid PPT or active sclk reading")
        return (time.monotonic(), int(raw) / 1e6, int(active[0]))

    def _capture(self, work):
        # Synchronous bookends cover arms shorter than the sampling period.
        samples = [self.sample()]
        stop = threading.Event()

        def poll():
            while not stop.wait(INTERVAL):
                samples.append(self.sample())

        with ThreadPoolExecutor(1) as pool:
            monitor = pool.submit(poll)
            try:
                result = work()
            finally:
                stop.set()
                monitor.result()
        samples.append(self.sample())
        return result, samples

    def preheat(self, warm, timeout=90):
        """Apply load until the end of a warm-up request has a stable PPT history."""
        deadline = time.monotonic() + timeout
        streak = []
        while time.monotonic() < deadline:
            _, samples = self._capture(warm)
            # An off-band reading between requests breaks the streak, but a
            # pre-request reading alone cannot establish power under load.
            if classify([samples[0][1]]) != self.target:
                streak.clear()
            for t, watts, _ in samples[1:]:
                if classify([watts]) != self.target:
                    streak.clear()
                    continue
                if streak and t - streak[-1] > 5 * INTERVAL:
                    streak.clear()
                streak.append(t)
            if len(streak) >= MIN_SAMPLES and streak[-1] - streak[0] >= STABLE_SECONDS:
                return
        raise PowerError(f"Could not preheat to {self.target}")

    def measure(self, work):
        result, samples = self._capture(work)
        record = dict(platform_profile=self.profile, card=self.card, test_sysfs=self.test,
                      samples=samples, **_summary(samples))
        check_power(record, self.target)
        return result, record
