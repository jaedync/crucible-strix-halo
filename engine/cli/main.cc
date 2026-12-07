// The entry point of the CMake engine binaries (crucible, crucible-qwen4). The CLI itself is CrucibleCliMain in
// libcrucible_engine.a (engine/cli/gen_cli.h under ENGINE_LIBRARY, compiled by engine/ffi/engine_ffi.hip), so the
// Rust binary links the same engine without this file.
int CrucibleCliMain(int argc, char** argv);

int main(int argc, char** argv) { return CrucibleCliMain(argc, argv); }
