// Shared parts of the four replays: the steps that replay.py writes, and the comparison of each state.
// One line of the input is `trace TAB step TAB action TAB pick=value ... TAB state`. The replay builds the same state text
// from the real code.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace wire {

struct Step {
  std::string trace, action, state;
  int number = 0;
  std::map<std::string, std::string> picks;
  const std::string& Str(const std::string& name) const { return picks.at(name); }
  int Int(const std::string& name) const { return std::stoi(picks.at(name)); }
  bool Bool(const std::string& name) const { return picks.at(name) == "true"; }
  // "t2" is thread 1, "w1" is worker 0.
  int Index(const std::string& name) const { return picks.at(name).back() - '1'; }
};
using Trace = std::vector<Step>;

inline std::string where = "start";
[[noreturn]] inline void Fail(const std::string& what) {
  std::cerr << "MISMATCH " << where << ": " << what << std::endl;
  std::_Exit(42);
}
inline void At(const Step& step) { where = step.trace + " step " + std::to_string(step.number) + " " + step.action; }
inline void Compare(const Step& step, const std::string& code) {
  if (step.state != code) Fail("\n  model " + step.state + "\n  code  " + code);
}

inline std::vector<Trace> Read(std::istream& in) {
  std::vector<Trace> traces;
  for (std::string line; std::getline(in, line);) {
    std::istringstream fields(line);
    Step step;
    std::string number, picks;
    std::getline(fields, step.trace, '\t');
    std::getline(fields, number, '\t');
    std::getline(fields, step.action, '\t');
    std::getline(fields, picks, '\t');
    std::getline(fields, step.state);
    step.number = std::stoi(number);
    std::istringstream words(picks);
    for (std::string word; words >> word;) {
      const size_t equal = word.find('=');
      step.picks[word.substr(0, equal)] = word.substr(equal + 1);
    }
    if (step.number == 0) traces.emplace_back();
    traces.back().push_back(std::move(step));
  }
  if (traces.size() < 100) Fail("too few traces");
  return traces;
}

// Runs each trace and prints how often each action ran.
template <class Replay>
int Main(const std::string& model, Replay replay) {
  const auto traces = Read(std::cin);
  std::map<std::string, size_t> actions;
  size_t steps = 0;
  for (const Trace& trace : traces) {
    replay(trace);
    for (size_t i = 1; i < trace.size(); ++i, ++steps) ++actions[trace[i].action];
  }
  std::cout << model << ": " << traces.size() << " traces, " << steps << " steps, the code agrees at each step\n ";
  for (const auto& [action, count] : actions) std::cout << " " << action << "=" << count;
  std::cout << std::endl;
  return 0;
}

}  // namespace wire
