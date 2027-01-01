// One call of the code on its own thread. It stops at each place that the replay names, and goes on with a result that the
// replay chooses for the next system call.
#pragma once
#include "hooks.h"

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

namespace gate {

class Call : public hooks::Listener {
 public:
  // place: the name of the stop before a system call, or "" to pass.
  std::function<std::string(const hooks::Call&)> place = [](const hooks::Call&) { return std::string(); };
  // pass: the result of a call without a stop.
  std::function<hooks::Verdict(const hooks::Call&)> pass = [](const hooks::Call&) { return hooks::Verdict(); };
  std::function<void(const hooks::Call&, long)> after = [](const hooks::Call&, long) {};

  ~Call() override { Kill(); }

  void Start(std::function<void()> work) {
    thread_ = std::thread([this, work = std::move(work)] {
      hooks::listener = this;
      try {
        work();
      } catch (const std::exception& error) {
        error_ = error.what();
      }
      hooks::listener = nullptr;
      Arrive("");
    });
    AwaitStop();
  }
  bool Running() const { return thread_.joinable(); }
  const std::string& Place() const { return place_; }
  const std::string& Error() const { return error_; }

  // Goes on with this result for the system call of the place, to the next place or the end.
  void Go(int error = 0) {
    {
      const std::lock_guard lock(mutex_);
      verdict_ = {error};
      stopped_ = false;
    }
    changed_.notify_all();
    AwaitStop();
  }
  // Stops at a place that is not a system call.
  void StopAt(const std::string& name) { Arrive(name); }
  void Kill() {
    dead = true;
    while (Running()) Go();
  }

  hooks::Verdict Before(const hooks::Call& call) override {
    const std::string name = place(call);
    if (name.empty()) return pass(call);
    Arrive(name);
    return verdict_;
  }
  void After(const hooks::Call& call, long result) override { after(call, result); }

 private:
  void Arrive(const std::string& name) {
    std::unique_lock lock(mutex_);
    place_ = name;
    stopped_ = true;
    changed_.notify_all();
    if (!name.empty()) changed_.wait(lock, [&] { return !stopped_; });
  }
  void AwaitStop() {
    {
      std::unique_lock lock(mutex_);
      if (!changed_.wait_for(lock, std::chrono::seconds(60), [&] { return stopped_; })) wire::Fail("a call does not end");
      if (!place_.empty()) return;
    }
    thread_.join();
  }

  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::string place_, error_;
  hooks::Verdict verdict_;
  bool stopped_ = false;
};

}  // namespace gate
