#include "../model/hy4flash/weights.h"

#include <iostream>

namespace hy = crucible::hy4flash;
namespace fs = std::filesystem;

int main(int argc, char** argv) try {
  if (argc < 2 || argc % 2) {
    std::cerr << "Usage: hy4flash_inspect PACK [--engram-dir BF16_DIR] [--mtp FILE]\n";
    return 2;
  }
  const fs::path root = argv[1];
  fs::path bf16, mtp;
  for (int i = 2; i < argc; i += 2) {
    const std::string arg = argv[i];
    if (arg == "--engram-dir" && bf16.empty()) bf16 = argv[i + 1];
    else if (arg == "--mtp" && mtp.empty()) mtp = argv[i + 1];
    else throw std::runtime_error("Unknown or duplicate option: " + arg);
  }
  const auto cfg = hy::ParseConfig(hy::ReadConfig((root / "config.json").string()));
  hy::Require(cfg.exl3, "EXL3 backbone");
  st::Checkpoint ck(root.string());
  if (mtp.empty() && !ck.Has("model.dfly_layers.final_norm.weight") && fs::exists(root / "mtp.safetensors"))
    mtp = root / "mtp.safetensors";
  st::Checkpoint external(mtp.has_parent_path() ? mtp.parent_path().string() : ".", st::Checkpoint::Unindexed{});
  if (!mtp.empty()) external.AddFile(mtp.filename().string());
  const auto bytes = hy::ValidateWeights(ck, cfg, mtp.empty() ? nullptr : &external);
  hy::EngramTable table(ck, cfg, root, bf16);
  for (size_t i = 0; i < 4; ++i) table.Lookup(i, {120000, hy::kPad, hy::kPad});
  std::cout << "Text: " << bytes.text << " Vision: " << bytes.vision << " Draft: " << bytes.draft
            << " Engram: " << (bf16.empty() ? "K4" : "BF16") << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
