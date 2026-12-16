// Embed the measured selection so defaults do not depend on the working directory.
// Keep this identical to tests/data/draft/blocks65536.txt.
#pragma once
#include <array>

namespace crucible {
inline constexpr auto kDefaultDraftBlocks = [] {
  std::array<int, 512> blocks{};
  constexpr std::array<int, 209> tail{
    304,305,306,307,309,310,311,312,313,314,315,316,317,318,319,320,
    321,322,323,324,326,327,328,329,330,331,332,333,334,335,336,337,
    338,339,340,341,343,344,345,346,347,348,349,350,351,352,353,354,
    355,356,357,358,359,361,362,363,364,365,367,369,370,371,372,373,
    374,375,377,379,381,382,383,385,386,387,388,389,391,392,393,394,
    395,396,397,398,400,401,404,405,406,407,408,410,411,412,413,415,
    417,418,419,420,421,422,423,424,426,427,428,429,430,431,432,433,
    434,435,438,439,440,441,443,444,449,450,452,455,456,458,460,467,
    474,475,479,481,483,484,485,486,488,490,494,497,498,499,500,503,
    504,505,506,507,508,509,511,512,514,515,517,521,525,533,534,540,
    549,555,557,558,559,560,563,571,583,585,588,589,598,603,604,607,
    609,616,617,621,622,627,628,641,644,647,657,659,660,661,663,668,
    669,671,678,685,691,695,696,697,698,701,702,714,718,736,742,1515,1761
  };
  for (int i = 0; i < 303; ++i) blocks[i] = i;
  for (int i = 0; i < (int)tail.size(); ++i) blocks[303 + i] = tail[i];
  return blocks;
}();
static_assert(kDefaultDraftBlocks.back() == 1761);

// Serve default shortlist (514 blocks = 65,792 tokens): kDefaultDraftBlocks plus control blocks 1937..1938
// (<|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>, <tool_call>, </tool_call>).
// Target verification always runs over the full 248,320 vocabulary (100% lossless).
inline constexpr auto kServeDraftBlocks = [] {
  std::array<int, kDefaultDraftBlocks.size() + 2> blocks{};
  for (std::size_t i = 0; i < kDefaultDraftBlocks.size(); ++i) blocks[i] = kDefaultDraftBlocks[i];
  blocks[kDefaultDraftBlocks.size()] = 1937;
  blocks[kDefaultDraftBlocks.size() + 1] = 1938;
  return blocks;
}();
static_assert(kServeDraftBlocks.size() == 514 && kServeDraftBlocks.back() == 1938);

// 98K+control shortlist draft LM-head for Qwen4 DFlash2 (768 blocks = 98,304 tokens):
// blocks 0..765 cover tokens 0..98,047 (ASCII, code, math, English, punctuation, byte fallback)
// and blocks 1937..1938 cover Qwen4 control tokens 247,936..248,191 (<|endoftext|>, <|im_start|>,
// <|im_end|>, <tool_call>, </tool_call>, <think>, </think>, <|MASK|>). Target verification always
// runs over the full 248,320 vocabulary (100% lossless).
inline constexpr auto kDFlashDraftBlocks98k = [] {
  std::array<int, 768> blocks{};
  for (int i = 0; i < 766; ++i) blocks[std::size_t(i)] = i;
  blocks[766] = 1937;
  blocks[767] = 1938;
  return blocks;
}();
static_assert(kDFlashDraftBlocks98k.size() == 768 && kDFlashDraftBlocks98k.back() == 1938);
}  // namespace crucible
