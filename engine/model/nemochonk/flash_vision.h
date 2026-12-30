// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flash_schema.h"
#include "vision_cache.h"
#include "../../runtime/vision_token_cache.h"

namespace crucible::nemochonk::flash {
// A session has one immutable tower. Hash verified pixels after staging, never
// the caller's file name, claimed digest, or position in the prompt.
class VisionCache {
 public:
  template<class Encoder, class Request>
  void Bind(Encoder& model, Request& slot, int end) {
    for (size_t i=0; i<slot.images.size(); ++i) {
      const auto& img=slot.images[i];
      auto& span=slot.encoded_images[i];
      if (img.offset>=end || img.End()<=slot.cursor || !span.embeds.empty()) continue;
      auto rgb=ConsumeStagedImage(slot.staged_images[i],img);
      auto rows=model.IsFlash() ? Encode(model,rgb,img.height,img.width,slot.request.tenant,slot.request.cache_control)
                                : model.EncodeVisionImage(rgb.data(),img.height,img.width);
      span={img.offset,img.End(),img.GridH(),img.GridW(),std::move(rows)};
    }
  }
  template<class Encoder>
  std::vector<float> Encode(Encoder& model, std::span<const uint8_t> rgb, int h, int w,
                            const VisionTokenKey::Digest& tenant, std::string_view control) {
    const ImageInput image{0,h,w,{},{}};
    if (!image.ValidGeometry() || image.Bytes()!=rgb.size())
      throw std::invalid_argument("invalid Flash image geometry");
    const auto key=VisionTokenKey::FromRgb(model.SpillIdentityKey(false),"pixtral-rgb-v1",h,w,rgb,tenant);
    const size_t elements=size_t(image.MergedTokens())*kDim;
    const auto rows=cache_.GetOrEncode(key,elements,[&] {
      return model.EncodeVisionImage(rgb.data(),h,w);
    },control);
    std::vector<float> result;
    result.reserve(elements);
    rows->AppendTo(result,0,elements);
    return result;
  }
 private:
  VisionTokenCache cache_;
};
}  // namespace crucible::nemochonk::flash
