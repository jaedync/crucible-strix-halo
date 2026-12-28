// SPDX-License-Identifier: Apache-2.0
// crucible-kld-qwen4: replays the frozen Qwen4 corpus through the production engine. Build with
// QWEN4_MODEL_TARGET=1. The adapter uses the serve prompt schedule (RunPrompt) and the one-row decode pass.
#define ENGINE_LIBRARY
#include "../../engine/engine.hip"
#include "kld_replay.h"

namespace {
namespace kld = crucible::kld;

// The engine reads request pixels from private files (multimodal.h OpenImageFile): absolute path, no link.
class PixelFiles {
 public:
  PixelFiles() {
    const char* base = std::getenv("TMPDIR");
    std::string path = (std::filesystem::absolute(base && *base ? base : "/tmp") / "kld-rgb-XXXXXX").string();
    kld::Require(::mkdtemp(path.data()) != nullptr, "cannot make the pixel folder");
    folder_ = path;
  }
  PixelFiles(const PixelFiles&) = delete;
  PixelFiles& operator=(const PixelFiles&) = delete;
  ~PixelFiles() {
    std::error_code error;
    std::filesystem::remove_all(folder_, error);
    if (error) std::fprintf(stderr, "crucible-kld-qwen4: cannot remove the pixel folder (%d)\n", error.value());
  }
  std::string Write(size_t index, const std::vector<uint8_t>& rgb) const {
    const auto path = folder_ / std::to_string(index);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
    out.close();
    kld::Require(bool(out), "cannot write a pixel file");
    return path.string();
  }

 private:
  std::filesystem::path folder_;
};

class Qwen4Replay {
 public:
  explicit Qwen4Replay(const kld::Options& o) : checkpoint_(o.checkpoint) {
    kld::Require(o.trunk.empty(), "Qwen4 has no trunk overlay");
    kld::Require(SetRuntimeMemoryDefaults(), "cannot set the HIP host allocation policy");
    ValidateNumericsSwitchesOrFatal();
    kld::Require(NumericsExact() == o.Exact(), "engine numerics differ from the role");
    const std::string fault = VisionTowerFault(checkpoint_);
    if (!fault.empty()) throw std::runtime_error(fault);
    // Same arguments as RealEngine (engine/ffi/engine_ffi.hip): prefill_rows -1 selects the bulk prompt path.
    // The constructor default 0 selects the 8-row path, which production prompts do not use.
    engine_ = std::make_unique<Engine>(checkpoint_, int(o.context), -1, MtpSlotRows(int(o.context), kDefaultMtpPrefix));
    engine_->EnableVision(checkpoint_);
    kld::Require(engine_->Context() == int(o.context), "the engine changed the context");
  }

  void Begin(const kld::Case& c) {
    engine_->ResetForJob();  // zeroes each KV, pool, recurrent and convolution span, and the n-gram history
    engine_->SetHeadScreenHint(HeadScreenHint::kExact);  // after the reset, which selects kTopK
    std::vector<ImageInput> images;
    for (size_t i = 0; i < c.images.size(); ++i) {
      const kld::Image& image = c.images[i];
      ImageInput input;
      input.offset = image.start;
      input.height = input.width = kld::kSide;
      input.digest = ImageDigest(input.height, input.width, image.rgb.data(), image.rgb.size());
      input.path = files_.Write(i, image.rgb);
      kld::Require(input.End() == image.end, "image span differs from the engine grid");
      images.push_back(std::move(input));
    }
    CheckImages(images, std::span<const int>(c.ids).first(c.prefix));
    // Also for a text case: BindImages clears the last tower output and M-RoPE table first.
    engine_->BindImages(engine_->ActiveSequence(), images, 0);
    if (c.axes.empty()) return;
    const std::vector<int> table = MropeTable(images, c.axes.size());
    for (size_t i = 0; i < c.axes.size(); ++i)
      for (size_t a = 0; a < 3; ++a)
        kld::Require(table[4 * i + a] == int(c.axes[i][a]), "engine positions differ from the frozen positions");
  }

  void Prompt(std::span<const int> ids, std::span<float> row) {
    int mtp_position = 0, logits_row = -1;
    RunPrompt(*engine_, ids, kMaxRows, false, std::string(), nullptr, nullptr, mtp_position,
              [](float*, const float*, size_t) {}, [](float*, const int*, int, int) {},
              [&](int at) { logits_row = at; });
    kld::Require(logits_row >= 0, "the prompt made no logits");
    Read(logits_row, row);
  }

  // The row schedule of a spec-0 decode step (engine/runtime/generation.h): one certain row. Forward returns its
  // argmax; the replay discards it.
  void Commit(int id, std::span<float> row) {
    (void)engine_->Forward(&id, 1, 0, 1);
    Read(0, row);
  }

  size_t Length() const { return engine_->Length(); }
  std::string Trunk() const { return "null"; }
  std::string Tower() const {
    return kld::TowerDigest(checkpoint_, [](const std::string& name) {
      return name.starts_with("model.visual.");
    }, "vision_k6.safetensors");  // the EXL3 tower that the engine runs (weight_validation.h)
  }
  std::string KvProfile() const {
    const int layout = engine_->QsaKvLayout();
    return std::string(engine_->QsaPoolBf16() ? "pool-bf16" : "pool-fp32") +
           (layout == 0 ? ".kv-fp16" : ".kv-layout" + std::to_string(layout));
  }

 private:
  void Read(int at, std::span<float> row) const {
    const std::vector<float> logits = engine_->CopyLogits(1, at);
    kld::Require(logits.size() == row.size(), "logit row has the wrong width");
    std::copy(logits.begin(), logits.end(), row.begin());
  }
  const std::string checkpoint_;
  PixelFiles files_;
  std::unique_ptr<Engine> engine_;
};
}  // namespace

int main(int argc, char** argv) {
  static const kld::Family family{"qwen4", uint32_t(kVocab), "tiktoken.model",
                                  [](const std::filesystem::path& path, uint32_t) { return kld::TiktokenBytes(path); }};
  static_assert(kVocab == 248320 && kld::kRows <= uint32_t(kMaxRows));
  return kld::DriverMain(argc, argv, family, [](const kld::Options& o) { return std::make_unique<Qwen4Replay>(o); });
}
