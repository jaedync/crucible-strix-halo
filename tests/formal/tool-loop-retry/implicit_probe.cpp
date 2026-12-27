// CPU reproducer. Use the same call syntax as structured/nemochonk.rs:103-118,190-210.
#include "../../../engine/runtime/constraint_vocab.h"
#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
  using namespace crucible;
  if (argc != 2) return 2;
  constexpr int first = 1000, rows = first + 256, stop = 2, call = 9, args = 32;
  auto vocab = LoadTekkenConstraintVocab(argv[1], rows, stop, {call, args});
  const auto spec = R"({"type":"structural_tag","format":{
    "type":"token_dispatch","rules":[[9,{"type":"sequence","elements":[
      {"type":"const_string","value":"read"},{"type":"token","token":32},
      {"type":"json_schema","json_schema":{"type":"object"},"max_whitespace_cnt":16}]}]],
    "loop":false,"exclude_tokens":[32]}})";
  auto grammar = MakeConstraint(*vocab, {"structural_tag", spec, false, false, true}, 35, 34);
  assert(grammar->Accept(call));
  for (char c : std::string("read")) assert(grammar->Accept(first + c));
  std::vector<uint32_t> mask;
  grammar->FillMask(mask);
  for (int i = 0; i < rows; ++i) assert(MaskAllows(mask, i) == (i == args));
  // A negative infinity masks a token. The unfiltered draw has finite alternatives (sampling.h:390-392).
  sampling::Options opt;
  opt.temperature = 1;
  opt.top_k = 10;
  std::vector<float> row(rows, 0);
  assert(ChooseKeyed(*grammar, row, opt, 7, 5) == args && !grammar->DeadEnd());
  grammar->Rollback(1);
  row[args] = -std::numeric_limits<float>::infinity();
  assert(ChooseKeyed(*grammar, row, opt, 7, 5) == stop && grammar->DeadEnd());
  std::cout << kConstraintDeadEndMessage << std::endl;
}
