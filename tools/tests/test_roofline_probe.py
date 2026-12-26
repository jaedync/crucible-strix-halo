"""CPU tests for tools/perf/roofline_probe.py: telemetry, stage names, counter math and the loop audit."""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "perf"))
import roofline_probe as rp

NS = "crucible::nemochonk::kernels::"
TILE128 = f"void {NS}g64::TileProduct<128, true, true, false, false, unsigned short, std::nullptr_t>(unsigned short const*)"
DENSE128 = f"void {NS}g64::TileProduct<128, true, false, false, false, unsigned short, std::nullptr_t>(unsigned short const*)"
TILE256 = f"void {NS}g64::TileProduct<256, true, true, false, false, unsigned short, std::nullptr_t>(unsigned short const*)"
SPLIT = f"void {NS}g64::TileProduct<256, true, false, false, true, float, std::nullptr_t>(unsigned short const*)"
BANK3 = f"void {NS}native_scan::tile3b_detail::TileProduct3Bank256<true, true, false, unsigned short>(unsigned short const*)"
SCAN = f"void {NS}native_scan::detail::ScanWholeHead512<true, true, 8, 2>(int)"
MIX = f"{NS}native_experts::PrefillMixNormPanelKernel(unsigned short const*)"


def dispatch(name, blocks, wg, start=0, end=1000):
    return rp.Dispatch(name, blocks * wg, wg, start, end)


def test_parse_dpm_reads_the_active_level():
    assert rp.parse_dpm("0: 600Mhz \n1: 2874Mhz *\n2: 2900Mhz \n") == 2874
    assert rp.parse_dpm("0: 600Mhz\n") is None


def test_summary_uses_only_samples_of_the_window():
    samples = [rp.Sample(t, sclk, ppt, 70.0) for t, sclk, ppt in
               [(0, 600, 40.0), (10, 2900, 120.0), (20, 2800, 140.0), (30, 2850, 150.0), (99, 600, 40.0)]]
    s = rp.summarize(samples, 10, 30)
    assert (s["n"], s["sclk_min"], s["sclk_median"], s["sclk_max"]) == (3, 2800, 2850, 2900)
    assert s["ppt_median"] == 140.0
    assert rp.summarize(samples, 40, 50)["n"] == 0


def test_clock_loss_is_the_time_above_the_reference_clock():
    # Half of the time at 2,900 MHz and half at 2,610 MHz: the same cycles take 95% of the time at 2,900.
    assert rp.clock_loss_ms(1000.0, [2900, 2610], 2900) == pytest.approx(50.0)
    assert rp.clock_loss_ms(1000.0, [2900, 2950], 2900) == 0.0


def test_window_lines():
    text = "x\nWINDOW rep=1 len=16384 ms=5597.500 mono=100:200 boot=300:400\n"
    assert rp.parse_windows(text) == [rp.Window(1, 16384, 5597.5, (100, 200), (300, 400))]


def test_stages_of_the_shared_tile_kernel_follow_their_producer():
    rows = 8192
    run = [
        dispatch(BANK3, 32 * 144, 256), dispatch(SCAN, 24, 512), dispatch(TILE128, 64 * 24, 128),
        dispatch(SPLIT, 32 * 36, 256), dispatch(BANK3, 32 * 24, 256),
        dispatch(MIX, 1024, 256), dispatch(TILE128, 64 * 24, 128),
        dispatch(DENSE128, 64 * 32, 128), dispatch(TILE256, 32 * 24, 256),
        dispatch(DENSE128, 64 * 96, 128), dispatch(TILE256, 32 * 24, 256),
    ]
    got = rp.classify(run, rows)
    assert [s.stage for s in got] == ["gdp_in", "gdp_scan", "gdp_out", "dsa_qkv", "dsa_out", "moe_mix", "moe_up",
                                      "shared_w1", "shared_w2", "dense_w1", "dense_w2"]
    assert got[0].flop == 2 * rows * 18432 * 3072
    assert got[2].flop == 2 * rows * 3072 * 1536
    assert got[6].flop == 2 * rows * 3072 * 768
    assert got[10].flop == 2 * rows * 3072 * 12288


def test_stages_of_the_native_tile_and_expert_kernels():
    rows = 8192
    tile = f"void {NS}native_tile::TileProduct<({NS}native_tile::Out)2, false, unsigned short>(unsigned short const*)"
    qkv = f"void {NS}native_tile::TileProduct<({NS}native_tile::Out)3, false, float>(unsigned short const*)"
    scan = f"void {NS}native_scan::ring_detail::ScanUnits<true>(int)"
    first = [f"void {NS}native_experts::ExpertFirstKernel<{n}>({NS}native_experts::Experts)" for n in (2, 1)]
    second = [f"void {NS}native_experts::SparseSecondKernel<{n}>({NS}native_experts::Experts)" for n in (32, 16)]
    run = [
        dispatch(tile, 32 * 144, 256), dispatch(scan, 96, 128), dispatch(tile, 32 * 24, 256),
        dispatch(qkv, 32 * 36, 256), dispatch(tile, 32 * 24, 256),
        dispatch(f"{NS}native_route::RouteRows(float const*)", 64, 128),
        *(dispatch(name, 1000, 256) for name in first + second),
        dispatch(MIX, 1024, 256), dispatch(tile, 32 * 24, 256),
    ]
    got = rp.classify(run, rows)
    assert [s.stage for s in got] == ["gdp_in", "gdp_scan", "gdp_out", "dsa_qkv", "dsa_out", "moe_route", "moe_w1",
                                      "moe_w1", "moe_w2", "moe_w2", "moe_mix", "moe_up"]
    assert got[0].flop == 2 * rows * 18432 * 3072
    routed = 2 * rows * 10 * 768 * 4096
    assert sum(s.flop for s in got if s.stage == "moe_w1") == routed
    assert sum(s.flop for s in got if s.stage == "moe_w2") == routed


def test_unknown_kernel_keeps_its_time_in_other():
    s = rp.classify([dispatch("void foo::Bar<3>(int)", 4, 64)], 8192)[0]
    assert (s.stage, s.bucket, s.flop) == ("Bar", "other", 0)


def test_rates_against_the_live_clock():
    assert rp.peak_tflops(2900) == pytest.approx(59.392)
    assert rp.wmma_efficiency(1000.0, 59.392, 2900) == pytest.approx(1.0)
    # 59.392 TFLOP on 20 WGPs that are busy for 2,900 million cycles each.
    assert rp.cycle_efficiency(59.392e12, 20 * 2900e6) == pytest.approx(1.0)
    assert rp.cycle_efficiency(1e12, 0) is None


def test_union_time_does_not_count_an_overlap_twice():
    assert rp.busy_ns([(0, 10), (5, 20), (30, 40)]) == 30


def test_counters_sum_over_dimensions_and_give_the_clock():
    rows = [
        {"Dispatch_Id": "7", "Counter_Name": "SQ_INSTS_VALU", "Counter_Value": "10"},
        {"Dispatch_Id": "7", "Counter_Name": "SQ_INSTS_VALU", "Counter_Value": "32"},
        {"Dispatch_Id": "7", "Counter_Name": "SQ_BUSY_CYCLES", "Counter_Value": "58000"},
    ]
    c = rp.sum_counters(rows)
    assert c[7] == {"SQ_INSTS_VALU": 42.0, "SQ_BUSY_CYCLES": 58000.0}
    assert rp.clock_mhz(c[7], 1000) == 2900  # 20 WGPs, each busy for 2,900 cycles in 1,000 ns
    assert rp.clock_mhz({"SQ_INSTS_VALU": 42.0}, 1000) is None


def test_gpu_metrics_fields_and_unknown_layouts():
    raw = bytearray(rp.METRICS_SIZE)
    struct.pack_into("<HBB", raw, 0, rp.METRICS_SIZE, 3, 0)
    struct.pack_into("<2H", raw, 94, 60000, 7000)
    struct.pack_into("<IH", raw, 112, 120500, 500)
    struct.pack_into("<4I", raw, 120, 120500, 87500, 0, 24000)
    struct.pack_into("<2H", raw, 174, 2511, 1100)
    struct.pack_into("<H", raw, 182, 2000)
    struct.pack_into("<H", raw, 186, 4000)
    struct.pack_into("<5I", raw, 232, 1, 2, 3, 4, 5)
    got = rp.parse_metrics(bytes(raw))
    assert got == {
        "gfxclk": 2511, "gfx_w": 87.5, "cores_w": 24.0, "fclk": 2000, "dram_r": 60000, "dram_w": 7000,
        "spl": 1, "fppt": 2, "sppt": 3, "thm_gfx": 5,
        "socket_w": 120.5, "apu_w": 120.5, "ipu_w": 0.5, "dgpu_w": 0.0, "soc_w": 8.5,
        "socclk": 1100, "uclk": 4000,
    }
    # Zeroed apu_mw omits derived soc_w rather than producing negative watts.
    struct.pack_into("<I", raw, 120, 0)
    assert rp.parse_metrics(bytes(raw))["soc_w"] is None
    # Truncated buffer, wrong structure size, or unsupported format revision returns {}.
    assert rp.parse_metrics(bytes(raw[:100])) == {}
    bad_size = bytearray(raw)
    struct.pack_into("<H", bad_size, 0, 200)
    assert rp.parse_metrics(bytes(bad_size)) == {}
    raw[2] = 2
    assert rp.parse_metrics(bytes(raw)) == {}


def test_gpu_metrics_v3_0_power_rail_summary_and_formatting(tmp_path):
    s1 = rp.Sample(
        t=100, sclk=2800, ppt=120.0, temp=75.0, gfxclk=2750, gfx_w=85.0, cores_w=2.5,
        fclk=2000, dram_r=50000, dram_w=6000, spl=10, fppt=20, sppt=30, thm_gfx=0,
        socket_w=120.0, apu_w=120.0, ipu_w=0.0, dgpu_w=0.0, soc_w=32.5, socclk=1200, uclk=4000,
    )
    s2 = rp.Sample(
        t=200, sclk=2850, ppt=121.0, temp=76.0, gfxclk=2800, gfx_w=88.0, cores_w=1.5,
        fclk=2000, dram_r=52000, dram_w=6500, spl=15, fppt=22, sppt=30, thm_gfx=0,
        socket_w=120.5, apu_w=120.5, ipu_w=0.0, dgpu_w=0.0, soc_w=31.0, socclk=1200, uclk=4000,
    )
    summary = rp.summarize([s1, s2], 100, 200)
    assert summary["socket_w_mean"] == pytest.approx(120.25)
    assert summary["apu_w_mean"] == pytest.approx(120.25)
    assert summary["gfx_w_mean"] == pytest.approx(86.5)
    assert summary["soc_w_mean"] == pytest.approx(31.75)
    assert summary["cores_w_mean"] == pytest.approx(2.0)
    assert summary["ipu_w_mean"] == pytest.approx(0.0)
    # s1: 120.0 - (85.0 + 32.5 + 2.5) = 0.0; s2: 121.0 - (88.0 + 31.0 + 1.5) = 0.5 -> mean 0.25
    assert summary["unaccounted_w_mean"] == pytest.approx(0.25)
    assert summary["socclk_mean"] == pytest.approx(1200.0)
    assert summary["uclk_mean"] == pytest.approx(4000.0)

    # Legacy sample without soc_w/apu_w: unaccounted_w falls back to ppt - (gfx_w + cores_w).
    legacy = rp.Sample(t=300, sclk=2800, ppt=120.0, temp=70.0, gfxclk=2750, gfx_w=86.0, cores_w=3.0)
    assert rp.unaccounted_power_w(legacy) == pytest.approx(31.0)
    # Fallback to socket_w when hwmon ppt is absent.
    no_ppt = rp.Sample(t=400, sclk=2800, ppt=None, temp=70.0, gfxclk=2750, gfx_w=86.0, cores_w=3.0,
                       socket_w=119.0, apu_w=119.0, soc_w=30.0)
    assert rp.unaccounted_power_w(no_ppt) == pytest.approx(0.0)

    summary["rep"] = 0
    summary["len"] = 16384
    md = rp.format_rails_table([summary])
    assert "SoC/uncore derived (W)" in md
    assert "| 0 | 16384 | 120.5 | 120.2 | 120.2 | 86.5 | 31.8 | 2.00 | 0.00 | 0.25 | 2000 / 4000 / 1200 |" in md

    # CLI `rails` subcommand round-trip on CSV + JSON output (whole file and --windows).
    csv_path = tmp_path / "rails.csv"
    with open(csv_path, "w", newline="") as f:
        w = rp.csv.writer(f)
        w.writerow(rp.Sample._fields)
        w.writerows([s1, s2])
    json_out = tmp_path / "rails.json"
    assert rp.main(["rails", str(csv_path), "--json", str(json_out)]) == 0
    parsed = rp.json.loads(json_out.read_text())
    assert parsed["windows"][0]["soc_w_mean"] == pytest.approx(31.75)
    assert parsed["windows"][0]["cores_w_mean"] == pytest.approx(2.0)

    win_log = tmp_path / "run.log"
    win_log.write_text("WINDOW rep=0 len=16384 ms=5000.0 mono=100:150 boot=100:150\n"
                       "WINDOW rep=1 len=16384 ms=4900.0 mono=150:250 boot=150:250\n")
    win_json = tmp_path / "rails_win.json"
    assert rp.main(["rails", str(csv_path), "--windows", str(win_log), "--json", str(win_json)]) == 0
    win_parsed = rp.json.loads(win_json.read_text())
    assert len(win_parsed["windows"]) == 2
    assert win_parsed["windows"][0]["cores_w_mean"] == pytest.approx(2.5)
    assert win_parsed["windows"][1]["cores_w_mean"] == pytest.approx(1.5)

    # Small negative rounding residuals format as 0.00 rather than -0.00.
    neg_zero = {"rep": 0, "len": 16384, "unaccounted_w_mean": -0.001}
    assert "| 0.00 |" in rp.format_rails_table([neg_zero])


def test_report_renders_power_rails_section(tmp_path, capsys):
    win_log = tmp_path / "run.log"
    win_log.write_text("WINDOW rep=0 len=8192 ms=4000.0 mono=10:30 boot=100:200\n")
    tel = tmp_path / "telemetry.csv"
    with open(tel, "w", newline="") as f:
        w = rp.csv.writer(f)
        w.writerow(rp.Sample._fields)
        w.writerow(rp.Sample(
            t=20, sclk=2800, ppt=120.0, temp=65.0, gfxclk=2800, gfx_w=42.0, cores_w=0.5,
            fclk=1700, dram_r=55000, dram_w=26000, spl=0, fppt=10, sppt=20, thm_gfx=0,
            socket_w=120.0, apu_w=120.0, ipu_w=0.0, dgpu_w=0.0, soc_w=77.5, socclk=1240, uclk=1000,
        ))
    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()
    (trace_dir / "run.log").write_text("WINDOW rep=0 len=8192 ms=4000.0 mono=10:30 boot=100:200\n")
    (trace_dir / "kernel_trace.csv").write_text(
        "Kernel_Name,Grid_Size_X,Grid_Size_Y,Grid_Size_Z,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z,"
        "Start_Timestamp,End_Timestamp,Dispatch_Id\n"
        "void foo::Bar(int),256,1,1,256,1,1,110,190,1\n"
    )
    out_json = tmp_path / "report.json"
    assert rp.main(["report", "--windows", str(win_log), "--telemetry", str(tel),
                    "--trace", str(trace_dir), "--json", str(out_json)]) == 0
    stdout = capsys.readouterr().out
    assert "## Power rails (gpu_metrics_v3_0)" in stdout
    assert "| 0 | 8192 | 120.0 | 120.0 | 120.0 | 42.0 | 77.5 | 0.50 | 0.00 | 0.00 | 1700 / 1000 / 1240 |" in stdout
    rep_data = rp.json.loads(out_json.read_text())
    assert rep_data["windows"][0]["soc_w_mean"] == pytest.approx(77.5)


def test_telemetry_file_round_trip(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("t,sclk,ppt,temp,gfxclk,gfx_w,fclk,spl,fppt,sppt,thm_gfx\n"
                    "5,2900,120.5,70.0,2500,88.0,2000,10,20,30,0\n6,,,,2520,90.0,2000,10,25,30,0\n")
    got = rp.load_samples(path)
    assert got[0].sclk == 2900 and got[1].sclk is None
    assert got[0].soc_w is None and got[0].socket_w is None
    s = rp.summarize(got, 0, 10)
    assert (s["gfxclk_mean"], s["fppt"], s["spl"]) == (2510, 5, 0)


ASM = """
0000000000001000 <kern>:
\ts_mov_b32 s0, 0                                            // 000000001000: BE800080
\tv_mov_b32_e32 v0, 0                                        // 000000001004: 7E000280
\tds_load_b128 v[2:5], v0                                    // 000000001008: DB780000 02000000
\tds_store_b128 v0, v[2:5]                                   // 000000001010: DB7C0000 00000200
\ts_barrier                                                  // 000000001018: BFBD0000
\tv_perm_b32 v1, v2, v3, v4                                  // 00000000101C: D6440001 04120702
\tv_dual_mov_b32 v6, v7 :: v_dual_mov_b32 v9, v8             // 000000001024: CA100107 06080108
\tv_wmma_f32_16x16x16_bf16 v[32:39], v[0:7], v[8:15], v[32:39] // 00000000102C: CC4C4020 1C821100
\tv_wmma_f32_16x16x16_bf16 v[42:49], v[0:7], v[9:16], v[42:49] // 000000001034: CC4C402A 1CAA1300
\ts_waitcnt vmcnt(0)                                         // 00000000103C: BF8903F7
\ts_cbranch_scc1 65521                                       // 000000001040: BFA2FFF1 <kern+0x8>
\ts_endpgm                                                   // 000000001044: BFB00000
"""


def test_loop_audit_counts_and_banks():
    kernel = rp.parse_disassembly(ASM)["kern"]
    loops = rp.loops(kernel)
    assert len(loops) == 1
    a = rp.audit(loops[0])
    assert (a["wmma"], a["valu"], a["dual"], a["perm"]) == (2, 1, 1, 1)
    assert (a["lds_load"], a["lds_store"], a["barrier"], a["waitcnt"]) == (1, 1, 1, 1)
    assert a["wmma_bank_conflict"] == 1  # v32, v0 and v8 share bank 0; v42, v0 and v9 do not.


def test_issue_model_bounds_the_wmma_share():
    # 32 WMMA at 32 cycles and 301 other vector instructions of one cycle.
    m = rp.issue_model({"wmma": 32, "valu": 300, "dual": 1, "wmma_bank_conflict": 0})
    assert m["cycles"] == 32 * 32 + 301
    assert m["wmma_share"] == pytest.approx(1024 / 1325)
    assert rp.issue_model({"wmma": 32, "valu": 0, "dual": 0, "wmma_bank_conflict": 32})["cycles"] == 32 * 34


def test_kernels_without_wmma_have_no_share():
    assert rp.issue_model({"wmma": 0, "valu": 5, "dual": 0, "wmma_bank_conflict": 0})["wmma_share"] == 0.0
