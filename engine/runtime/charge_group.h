// Group commit for a counter on disk: the callers that arrive while one update runs share the next one. An update of the
// write ledger syncs a file, so eight writer threads with one update each wait for eight syncs in a row.
// A caller comes back only after an update that holds its bytes, so a crash after the return does not lose them.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

namespace crucible {
template<class Result>
class ChargeGroup {
 public:
  // Adds `bytes` through `update(sum)`, which adds `sum` to the counter and returns the new state. One call of `update`
  // runs at a time, on the thread of a member of its group. A failure of `update` (an exception, or a result whose `ok`
  // is false) goes to that member; each other member then runs its own update, as without a group.
  template<class Update>
  Result Run(uint64_t bytes, Update&& update) {
    std::unique_lock lock(mutex_);
    if (!open_) open_ = std::make_shared<Group>();
    const std::shared_ptr<Group> mine = open_;
    mine->bytes = bytes > UINT64_MAX - mine->bytes ? UINT64_MAX : mine->bytes + bytes;
    changed_.wait(lock, [&] { return mine->state != State::Open ? mine->state != State::Running : !busy_; });
    if (mine->state == State::Done) return mine->result;
    if (mine->state == State::Failed) {
      lock.unlock();
      return update(bytes);
    }
    busy_ = true;
    open_.reset();
    mine->state = State::Running;
    const uint64_t sum = mine->bytes;
    lock.unlock();
    try {
      Result result = update(sum);
      bool ok = true;
      if constexpr (requires { result.ok; }) ok = result.ok;
      lock.lock();
      if (!ok) {
        Close(*mine, State::Failed);
        return result;
      }
      mine->result = std::move(result);
    } catch (...) {
      if (!lock.owns_lock()) lock.lock();
      Close(*mine, State::Failed);
      throw;
    }
    Close(*mine, State::Done);
    return mine->result;
  }

 private:
  enum class State { Open, Running, Done, Failed };
  struct Group {
    State state = State::Open;
    uint64_t bytes = 0;
    Result result{};
  };
  // Holds mutex_.
  void Close(Group& group, State state) {
    group.state = state;
    busy_ = false;
    changed_.notify_all();
  }
  std::mutex mutex_;
  std::condition_variable changed_;
  std::shared_ptr<Group> open_;  // the group that takes new members
  bool busy_ = false;            // an update of a group runs
};
}  // namespace crucible
