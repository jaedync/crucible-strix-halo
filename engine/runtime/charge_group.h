// Group commit for a counter on disk: the callers that arrive while one update runs share the next one. An update of the
// write ledger syncs a file, so eight writer threads with one update each wait for eight syncs in a row.
// A caller comes back only after an update that holds its bytes, so a crash after the return does not lose them.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>

namespace crucible {
template<class Result>
class ChargeGroup {
 public:
  // Adds `bytes` through `update(sum)`, which adds `sum` to the counter and returns the new state. One call of `update`
  // runs at a time, on the thread of a member of its group. A failure of `update` (an exception, or a result whose `ok`
  // is false) goes to that member; each other member then runs its own update, still one at a time.
  template<class Update>
  Result Run(uint64_t bytes, Update&& update) {
    std::unique_lock lock(mutex_);
    if (!open_) open_ = std::make_shared<Group>();
    const std::shared_ptr<Group> mine = open_;
    mine->bytes = bytes > UINT64_MAX - mine->bytes ? UINT64_MAX : mine->bytes + bytes;
    changed_.wait(lock, [&] { return mine->state != State::Open ? mine->state != State::Running : !busy_; });
    if (mine->state == State::Done) return mine->result;
    if (mine->state == State::Failed) {
      changed_.wait(lock, [&] { return !busy_; });
      const Turn turn(*this, lock);
      return update(bytes);
    }
    open_.reset();
    mine->state = State::Running;
    const uint64_t sum = mine->bytes;
    Turn turn(*this, lock, mine.get());
    Result result = update(sum);
    bool ok = true;
    if constexpr (requires { result.ok; }) ok = result.ok;
    if (!ok) return result;
    turn.Finish(std::move(result));
    return mine->result;
  }

 private:
  enum class State { Open, Running, Done, Failed };
  struct Group {
    State state = State::Open;
    uint64_t bytes = 0;
    Result result{};
  };
  // The right to run one update. It lets the mutex go for the update and takes it again at the end, also after an
  // exception. A group that did not finish by then has failed.
  class Turn {
   public:
    Turn(ChargeGroup& owner, std::unique_lock<std::mutex>& lock, Group* group = nullptr)
        : owner_(owner), lock_(lock), group_(group) {
      owner_.busy_ = true;
      lock_.unlock();
    }
    ~Turn() {
      if (!lock_.owns_lock()) lock_.lock();
      if (group_ && group_->state == State::Running) group_->state = State::Failed;
      owner_.busy_ = false;
      owner_.changed_.notify_all();
    }
    Turn(const Turn&) = delete;
    Turn& operator=(const Turn&) = delete;
    // The move cannot fail, so an update that worked always ends its group as done.
    void Finish(Result&& result) noexcept {
      static_assert(std::is_nothrow_move_assignable_v<Result>);
      lock_.lock();
      group_->result = std::move(result);
      group_->state = State::Done;
    }

   private:
    ChargeGroup& owner_;
    std::unique_lock<std::mutex>& lock_;
    Group* group_;
  };
  std::mutex mutex_;
  std::condition_variable changed_;
  std::shared_ptr<Group> open_;  // the group that takes new members
  bool busy_ = false;            // an update runs
};
}  // namespace crucible
