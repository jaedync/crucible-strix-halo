"""Sample the server process and the AMD device during each timed operation."""
import re
import threading
from pathlib import Path
from statistics import mean


def read(path):
    try:
        return path.read_text()
    except OSError:
        return ""


def number(path):
    raw = read(path).strip()
    return int(raw) if raw.isdecimal() else None


class Meter:
    def __init__(self, pid):
        self.status = Path(f"/proc/{pid}/status")
        devices = list(Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_gtt_used"))
        self.device = devices[0].parent if len(devices) == 1 else None
        self.ppt = next(self.device.glob("hwmon/hwmon*/power1_average"), None) if self.device else None
        self.samples = []
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self.sample, daemon=True)

    def once(self):
        point = {}
        rss = re.search(r"VmRSS:\s+(\d+)", read(self.status))
        if rss:
            point["rss_mib"] = int(rss[1]) / 1024
        if self.device:
            gtt = number(self.device / "mem_info_gtt_used")
            if gtt is not None:
                point["gtt_mib"] = gtt / (1 << 20)
            active = re.search(r"(\d+)\s*MHz\s*\*", read(self.device / "pp_dpm_sclk"), re.I)
            if active:
                point["clock_mhz"] = int(active[1])
            watts = number(self.ppt) if self.ppt else None
            if watts is not None:
                point["ppt_w"] = watts / 1e6
        self.samples.append(point)

    def sample(self):
        while not self.stop.wait(0.1):
            self.once()

    def __enter__(self):
        self.once()
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join()
        self.once()

    def summary(self):
        result = {}
        for key in ("rss_mib", "gtt_mib", "clock_mhz", "ppt_w"):
            values = [row[key] for row in self.samples if key in row]
            if values:
                result["peak_" + key] = max(values)
                if key == "gtt_mib":
                    result["gtt_delta_mib"] = max(values) - values[0]
                if key in ("ppt_w", "clock_mhz"):
                    result["mean_" + key] = mean(values)
        return result
