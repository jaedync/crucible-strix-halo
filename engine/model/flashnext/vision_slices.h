// Host coordination for the single device thread. A waiter must not block the thread that runs the next slice.
#pragma once

#include "multimodal.h"
#include "../../runtime/vision_token_cache.h"

namespace crucible {

struct FlashVisionPolicy {
  VisionTokenKey::Digest tenant;
  std::string control;
  size_t remaining = 0;
  VisionTokenKey key;
  VisionTokenPin pin;
};

inline std::vector<ImageInput> BindVisionInputs(std::vector<ImageInput> images, const VisionTokenKey::Digest& tenant,
                                                std::string_view control, size_t cached = 0) {
  ValidateVisionCacheControl(control);
  std::map<std::string, std::shared_ptr<FlashVisionPolicy>> groups;
  for (auto& image : images) {
    if (size_t(image.End()) <= cached) continue;
    auto& policy = groups[image.digest];
    if (!policy) {
      policy = std::make_shared<FlashVisionPolicy>();
      policy->tenant = tenant;
      policy->control = control;
    }
    ++policy->remaining;
    image.vision_policy = policy;
  }
  return images;
}

struct FlashVisionFlight {
  VisionTokenKey key;
  int next = 0;
  VisionTokenHandle ready;
  // Each slot owns its residual. A weak reference expires when ClearImages drops a cancelled binding.
  struct Residual { float* data; int next = 0; };
  std::vector<std::weak_ptr<Residual>> participants;
};

struct BoundVisionImage : ImageInput {
  BoundVisionImage(const ImageInput& image) : ImageInput(image) {}
  std::shared_ptr<FlashVisionFlight> flight;
  std::shared_ptr<FlashVisionFlight::Residual> residual;
};

class FlashVisionCache {
 public:
  explicit FlashVisionCache(std::string pack, size_t budget = VisionTokenCache::kDefaultBytes)
      : pack_(std::move(pack)), cache_(budget) {}

  // Keep the scheduler's slice count and synchronization points. Only the furthest slot launches kernels.
  template <class Run, class Copy, class Download, class Upload>
  void Step(BoundVisionImage& image, const uint8_t* rgb, float* x, int slice, int count, size_t elements,
            Run run, Copy copy, Download download, Upload upload) {
    if (slice < 0 || slice >= count) throw std::logic_error("invalid vision slice");
    if (image.vision_policy) ValidateVisionCacheControl(image.vision_policy->control);
    if (slice == 0 && !image.flight) Join(image, rgb, x, copy);
    if (!image.flight) throw std::logic_error("missing vision flight");
    auto& flight = *image.flight;
    const bool last = slice + 1 == count;
    if (flight.ready) {
      if (last) {
        if (flight.ready->Bf16().size() != elements) throw std::logic_error("invalid cached vision shape");
        upload(flight.ready->Bf16());
      }
    } else if (slice == flight.next) {
      if (last) {
        run();
        auto rows = std::make_shared<const VisionTokenRows>(download());
        if (rows->Bf16().size() != elements) throw std::logic_error("invalid encoded vision shape");
        if (!image.vision_policy || image.vision_policy->control != "bypass") cache_.Insert(flight.key, rows);
        flight.ready = std::move(rows);
      } else {
        AdvanceResiduals(image, run, copy);
      }
      ++flight.next;
    }
    if (last && !flight.ready) throw std::logic_error("unfinished vision merger");
    if (last) Finish(image);
  }

  template <class Run>
  VisionTokenHandle Encode(const ImageInput& image, const uint8_t* rgb, size_t elements, Run encode) {
    return cache_.GetOrEncode(Key(image, rgb), elements, encode,
                              image.vision_policy ? image.vision_policy->control : "auto");
  }

 private:
  VisionTokenKey Key(const ImageInput& image, const uint8_t* rgb) const {
    if (!rgb) throw std::invalid_argument("vision slice 0 needs the pixels");
    return VisionTokenKey::FromRgb(pack_, "flashnext:patch16-merge2-rgb-v1", image.height, image.width,
                                   {rgb, image.Bytes()}, image.vision_policy ? image.vision_policy->tenant
                                                                          : VisionTokenKey::Digest{});
  }

  // The kernels update a residual in place. After a partial copy failure, reuse any completed copy instead
  // of applying the same layer twice. If its owner closed, a remaining slot can still run the missing slice.
  static void AdvanceResiduals(BoundVisionImage& image, auto& run, auto& copy) {
    auto& flight = *image.flight;
    auto source = image.residual;
    for (const auto& weak : flight.participants) {
      if (auto slot = weak.lock(); slot && slot->next > flight.next) {
        source = slot;
        break;
      }
    }
    if (source->next == flight.next) {
      run();
      ++source->next;
    }
    for (const auto& weak : flight.participants) {
      if (auto slot = weak.lock(); slot && slot->next == flight.next) {
        copy(slot->data, source->data);
        ++slot->next;
      }
    }
  }

  template <class Copy>
  void Join(BoundVisionImage& image, const uint8_t* rgb, float* x, Copy copy) {
    const auto key = Key(image, rgb);
    const auto& policy = image.vision_policy;
    auto flight = std::make_shared<FlashVisionFlight>();
    flight->key = key;
    if (policy && policy->key == key) flight->ready = policy->pin.Take();
    if (!flight->ready && (!policy || policy->control == "auto")) flight->ready = cache_.Lookup(key);
    std::erase_if(active_, [](const auto& weak) { return weak.expired(); });
    if (!flight->ready && (!policy || policy->control != "bypass")) {
      for (const auto& weak : active_) {
        if (auto running = weak.lock(); running && running->key == key && !running->ready) {
          flight = running;
          break;
        }
      }
      if (!flight->next) active_.push_back(flight);
    }
    if (!flight->ready) {
      std::erase_if(flight->participants, [](const auto& weak) { return weak.expired(); });
      image.residual = std::make_shared<FlashVisionFlight::Residual>(x);
      if (!flight->participants.empty()) {
        const auto source = flight->participants.front().lock();
        copy(x, source->data);
        image.residual->next = source->next;
      }
      flight->participants.push_back(image.residual);
    }
    image.flight = std::move(flight);
  }

  void Finish(BoundVisionImage& image) {
    if (auto& policy = image.vision_policy; policy && policy->remaining) {
      policy->key = image.flight->key;
      if (--policy->remaining) policy->pin = cache_.Pin(image.flight->ready);
    }
    image.residual.reset();
    image.flight.reset();
  }

  std::string pack_;
  VisionTokenCache cache_;
  std::vector<std::weak_ptr<FlashVisionFlight>> active_;
};

}  // namespace crucible
