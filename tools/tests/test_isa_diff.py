"""CPU tests for tools/isa_diff.py on small disassembly fixtures."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import isa_diff  # noqa: E402

SYMS = isa_diff.symbol_table("""
Symbol table '.symtab' contains 3 entries:
   Num:    Value          Size Type    Bind   Vis       Ndx Name
     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT   UND
     1: 0000000000001000    64 OBJECT  GLOBAL DEFAULT     4 table_a
     2: 0000000000002000    64 OBJECT  GLOBAL DEFAULT     4 table_b
     3: 0000000000000000     0 FUNC    GLOBAL DEFAULT   UND undefined_fn
""")


def listing(base, literal, tail="s_endpgm"):
    """One kernel whose PC-relative load reaches table_a at `base` + `literal` (the literal moves with the code)."""
    return f"""
{base:016x} <_ZN8crucible3FooILi4EEEvPf>:
\ts_getpc_b64 s[2:3]                                         // {base:012X}: BE824700
\ts_add_u32 s2, s2, {literal:#x}                             // {base + 4:012X}: 8002FF02 {literal:08X}
\ts_addc_u32 s3, s3, 0                                       // {base + 12:012X}: 8203FF03 00000000
\ts_cbranch_scc1 3                                          // {base + 20:012X}: BFA20003 <_ZN8crucible3FooILi4EEEvPf+0x20>
\t{tail}                                                     // {base + 24:012X}: BFB00000
"""


def test_symbol_table_skips_undefined_and_sorts():
    assert [s[2] for s in SYMS] == ["table_a", "table_b"]


def test_pcrel_literal_is_masked_to_its_target():
    # pc after getpc = base + 4; target 0x1000 for base 0x100 needs literal 0x1000 - 0x104
    a = isa_diff.parse_disassembly(listing(0x100, 0x1000 - 0x104), SYMS)
    # the same kernel moved to 0x300: the literal changes, the target (table_a+0) does not
    b = isa_diff.parse_disassembly(listing(0x300, 0x1000 - 0x304), SYMS)
    assert a == b
    assert "<pcrel hi> ; table_a+0x0" in a["_ZN8crucible3FooILi4EEEvPf"]


def test_pcrel_to_a_different_symbol_differs():
    a = isa_diff.parse_disassembly(listing(0x100, 0x1000 - 0x104), SYMS)
    b = isa_diff.parse_disassembly(listing(0x100, 0x2000 - 0x104), SYMS)
    assert isa_diff.compare_units(a, b)["changed"] == ["_ZN8crucible3FooILi4EEEvPf"]


def test_changed_instruction_is_found_and_unchanged_is_not():
    a = isa_diff.parse_disassembly(listing(0x100, 0x100), SYMS)
    b = isa_diff.parse_disassembly(listing(0x100, 0x100, tail="s_nop 0"), SYMS)
    assert isa_diff.compare_units(a, a) == dict(changed=[], added=[], removed=[])
    assert isa_diff.compare_units(a, b)["changed"] == ["_ZN8crucible3FooILi4EEEvPf"]


def test_added_and_removed():
    d = isa_diff.compare_units({"x": "a", "y": "b"}, {"y": "b", "z": "c"})
    assert d == dict(changed=[], added=["z"], removed=["x"])


def test_base_name_groups_instantiations():
    assert isa_diff.base_name("void crucible::Foo<4, 8>(float*)") == "Foo"
    assert isa_diff.base_name("crucible::Bar(int)") == "Bar"
    counts = isa_diff.group_counts(["a", "b", "c"], {"a": "void crucible::Foo<4>(int)",
                                                       "b": "void crucible::Foo<8>(int)", "c": "crucible::Bar(int)"})
    assert counts == {"Bar": 1, "Foo": 2}


def test_strict_mode_ignores_fill_after_a_function():
    a = isa_diff.strip_fill({"f": "s_mov_b32 s0, 1\ns_endpgm\ns_nop 0\ns_nop 0", "g": "s_endpgm\ns_code_end"})
    b = isa_diff.strip_fill({"f": "s_mov_b32 s0, 1\ns_endpgm", "g": "s_endpgm\ns_code_end\ns_code_end"})
    assert a == b == {"f": "s_mov_b32 s0, 1\ns_endpgm", "g": "s_endpgm"}
    # an s_nop 0 inside the function is code, not fill
    assert isa_diff.strip_fill({"f": "s_nop 0\ns_endpgm"})["f"] == "s_nop 0\ns_endpgm"


def test_kernel_descriptor_hash_skips_the_kernel_offset(tmp_path, monkeypatch):
    readelf = "LOAD 0x000000 0x0000000000001000 0x0 0x000100 0x000100 R 0x1000"
    monkeypatch.setattr(isa_diff.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": readelf})())

    def digest(offset, last_byte):
        # 64-byte descriptor at address 0x1040; bytes 16 to 24 are the offset to the kernel
        kd = bytes(16) + offset.to_bytes(8, "little") + bytes(39) + bytes([last_byte])
        co = tmp_path / f"{offset}-{last_byte}.co"
        co.write_bytes(bytes(0x40) + kd + bytes(0x80))
        return isa_diff.kernel_descriptors(co, Path("/x"), [(0x1040, 64, "k.kd"), (0x1000, 8, "f")])
    assert list(digest(0x100, 1)) == ["k.kd"]  # only .kd symbols count
    assert digest(0x100, 1) == digest(0x900, 1)  # the link layout moved the kernel: same descriptor
    assert digest(0x100, 1) != digest(0x100, 2)  # a resource field changed: different descriptor


STUB_SYMS = isa_diff.symbol_table("""
Symbol table '.symtab' contains 4 entries:
   Num:    Value          Size Type    Bind   Vis       Ndx Name
     1: 0000000000001a00  2208 FUNC    GLOBAL PROTECTED   7 _ZN8crucible3FooILi4EEEvPf
     2: 0000000000000900    64 OBJECT  GLOBAL PROTECTED   6 _ZN8crucible3FooILi4EEEvPf.kd
     3: 0000000000001a00     0 FUNC    GLOBAL PROTECTED   7 __devsplit_facts_p3
     4: 0000000000000940    64 OBJECT  GLOBAL DEFAULT     6 __devsplit_facts_p3.kd
""")


def test_fact_stubs_of_the_split_build_are_not_functions():
    # tools/devsplit.py adds empty stub kernels (__devsplit_facts_*): objdump may name the next kernel after one
    assert [s[2] for s in STUB_SYMS] == ["_ZN8crucible3FooILi4EEEvPf.kd", "_ZN8crucible3FooILi4EEEvPf"]
    text = """
0000000000001a00 <__devsplit_facts_p3>:
\ts_cbranch_scc1 3                                          // 000000001A00: BFA20003 <__devsplit_facts_p3+0x10>
\ts_endpgm                                                   // 000000001A04: BFB00000
"""
    units = isa_diff.parse_disassembly(text, STUB_SYMS)
    assert list(units) == ["_ZN8crucible3FooILi4EEEvPf"]
    assert "<_ZN8crucible3FooILi4EEEvPf+0x10>" in units["_ZN8crucible3FooILi4EEEvPf"]
    alone = "\n0000000000003000 <__devsplit_facts_p4>:\n\ts_endpgm // 000000003000: BFB00000\n"
    assert isa_diff.parse_disassembly(alone, STUB_SYMS) == {}


def listing_lit(base, literal):
    """listing() as the ROCm 10.1 llvm-objdump (clang 24) writes it: a 32-bit literal operand prints as lit(...)."""
    hi = (literal >> 32) & 0xFFFFFFFF
    return f"""
{base:016x} <_ZN8crucible3FooILi4EEEvPf>:
\ts_getpc_b64 s[2:3]                                         // {base:012X}: BE824700
\ts_add_u32 s2, s2, {literal & 0xFFFFFFFF:#x}                // {base + 4:012X}: 8002FF02 {literal & 0xFFFFFFFF:08X}
\ts_addc_u32 s3, s3, lit({hi:#x})                            // {base + 12:012X}: 8203FF03 {hi:08X}
\ts_endpgm                                                   // {base + 20:012X}: BFB00000
"""


def test_pcrel_literal_in_the_clang24_lit_form_is_masked():
    # a backward target: the high word is 0xffffffff, which clang 24 prints as lit(0xffffffff)
    syms = isa_diff.symbol_table("""
Symbol table '.symtab' contains 2 entries:
   Num:    Value          Size Type    Bind   Vis       Ndx Name
     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT   UND
     1: 0000000000000080    64 FUNC    LOCAL  DEFAULT     4 helper
""")
    a = isa_diff.parse_disassembly(listing_lit(0x100, (0x80 - 0x104) % 2**64), syms)
    b = isa_diff.parse_disassembly(listing_lit(0x300, (0x80 - 0x304) % 2**64), syms)
    assert a == b
    assert "<pcrel hi> ; helper+0x0" in a["_ZN8crucible3FooILi4EEEvPf"]


def _tool(folder):
    folder.mkdir(parents=True)
    (folder / "llvm-objdump").write_text("")
    return folder


def test_llvm_folder_comes_from_rocm_path_first(tmp_path, monkeypatch):
    # A ROCm prefix that is not /opt/rocm (review M4): the state_epoch stamp of a full build must find its llvm tools.
    monkeypatch.delenv("LLVM_BIN", raising=False)
    monkeypatch.delenv("HIPCC", raising=False)
    monkeypatch.setattr(isa_diff, "LLVM_DIRS", (str(_tool(tmp_path / "fallback")),))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    want = _tool(tmp_path / "rocm" / "llvm" / "bin")
    assert isa_diff.find_llvm() == want
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm-lib"))
    want = _tool(tmp_path / "rocm-lib" / "lib" / "llvm" / "bin")
    assert isa_diff.find_llvm() == want
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "empty"))
    assert isa_diff.find_llvm() == tmp_path / "fallback"


def test_llvm_folder_comes_from_the_hipcc_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("LLVM_BIN", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setattr(isa_diff, "LLVM_DIRS", ())
    hipcc = tmp_path / "rocm" / "bin" / "hipcc"
    hipcc.parent.mkdir(parents=True)
    hipcc.write_text("#!/bin/sh\n")
    hipcc.chmod(0o755)
    monkeypatch.setenv("HIPCC", str(hipcc))
    want = _tool(tmp_path / "rocm" / "llvm" / "bin")
    assert isa_diff.find_llvm() == want


def test_makefile_gives_the_rocm_prefix_to_the_state_epoch_stamp():
    # make ROCM_PATH=... (a make word) does not go into the environment by itself: the stamp line passes it.
    lines = (Path(__file__).resolve().parents[2] / "Makefile").read_text().splitlines()
    stamp = [line for line in lines if "tools/state_epoch.py stamp" in line]
    assert stamp, "no state_epoch stamp line"
    for line in stamp:
        assert "ROCM_PATH='$(call shq,$(ROCM_PATH))'" in line and "HIPCC='$(call shq,$(HIPCC))'" in line, line


def test_same_mode_compares_multi_code_object_binaries_per_object(tmp_path, monkeypatch, capsys):
    """Modular release engines carry multiple gfx1151 code objects; same mode must compare every object without overwrite."""
    llvm = _tool(tmp_path / "llvm")
    bin_a = tmp_path / "a.bin"
    bin_b = tmp_path / "b.bin"
    bin_c = tmp_path / "c.bin"
    for p in (bin_a, bin_b, bin_c):
        p.write_bytes(b"ELF-HOST")

    # Binary layouts: (a) and (b) carry identical code objects in reversed bundle order; (c) changes one shared helper.
    layouts = {
        bin_a.resolve(): [
            ("bin.0.hipv4-amdgcn-amd-amdhsa--gfx1151", {"ka": "s_mov_b32 s0, 1\ns_endpgm", "helper": "s_nop 1\ns_endpgm"}, {"ka.kd": "h1"}),
            ("bin.1.hipv4-amdgcn-amd-amdhsa--gfx1151", {"kb": "s_mov_b32 s0, 2\ns_endpgm", "helper": "s_nop 2\ns_endpgm"}, {"kb.kd": "h2"}),
        ],
        bin_b.resolve(): [
            ("bin.0.hipv4-amdgcn-amd-amdhsa--gfx1151", {"kb": "s_mov_b32 s0, 2\ns_endpgm", "helper": "s_nop 2\ns_endpgm"}, {"kb.kd": "h2"}),
            ("bin.1.hipv4-amdgcn-amd-amdhsa--gfx1151", {"ka": "s_mov_b32 s0, 1\ns_endpgm", "helper": "s_nop 1\ns_endpgm"}, {"ka.kd": "h1"}),
        ],
        bin_c.resolve(): [
            ("bin.0.hipv4-amdgcn-amd-amdhsa--gfx1151", {"ka": "s_mov_b32 s0, 1\ns_endpgm", "helper": "s_nop 9\ns_endpgm"}, {"ka.kd": "h1"}),
            ("bin.1.hipv4-amdgcn-amd-amdhsa--gfx1151", {"kb": "s_mov_b32 s0, 2\ns_endpgm", "helper": "s_nop 2\ns_endpgm"}, {"kb.kd": "h2"}),
        ],
    }
    co_data = {}

    def fake_run(cmd, **kwargs):
        if Path(cmd[0]).name == "llvm-readelf" and "-h" in cmd:
            return type("R", (), {"stdout": "Machine: Advanced Micro Devices X86-64"})()
        if Path(cmd[0]).name == "llvm-objdump" and "--offloading" in cmd:
            link = Path(cmd[-1])
            target = link.resolve()
            for fname, units, kds in layouts[target]:
                out = link.parent / fname
                out.write_bytes(b"CO")
                co_data[out] = (units, kds)
            return type("R", (), {"stdout": ""})()
        raise AssertionError(f"unexpected subprocess: {cmd}")

    monkeypatch.setattr(isa_diff.subprocess, "run", fake_run)
    monkeypatch.setattr(isa_diff, "disassemble", lambda co, _llvm: ([], co_data[Path(co)][0]))
    monkeypatch.setattr(isa_diff, "kernel_descriptors", lambda co, _llvm, _syms: co_data[Path(co)][1])

    # Reversed code object order with identical code -> SAME ISA (rc=0)
    assert isa_diff.same_main([str(bin_a), str(bin_b), "--llvm", str(llvm)]) == 0
    assert "SAME ISA" in capsys.readouterr().out

    # Mutated duplicate helper inside object 0 -> ISA DIFFERS (rc=1) without silent overwrite by object 1
    assert isa_diff.same_main([str(bin_a), str(bin_c), "--llvm", str(llvm)]) == 1
    out = capsys.readouterr().out
    assert "ISA DIFFERS" in out and "helper" in out
