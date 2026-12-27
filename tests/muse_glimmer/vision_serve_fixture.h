// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../engine/runtime/sha256.h"
#include "vision_fixture.h"

#include <fstream>
#include <stdexcept>

static std::string WriteImage(const std::string& dir, int seed) {
  const auto pixels = vision_fixture::Pixels(56, 84, seed);
  const std::string path = dir + "/" + std::to_string(seed) + ".rgb";
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
  file.close();
  if (!file) throw std::runtime_error("cannot write RGB fixture");
  uint8_t shape[] = {56, 0, 0, 0, 84, 0, 0, 0};
  crucible::Sha256 digest;
  digest.Update(shape, sizeof(shape));
  digest.Update(pixels.data(), pixels.size());
  return R"({"offset":1,"height":56,"width":84,"digest":")" + digest.HexDigest() +
         R"(","path":")" + path + R"("})";
}
