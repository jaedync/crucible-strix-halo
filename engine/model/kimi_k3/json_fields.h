// Typed, fail-closed access to one JSON object of a model configuration.
#pragma once

#include "../../exl3/safetensors.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible::kimi_k3 {

struct JsonValue {
  enum class Kind { kNull, kBool, kNumber, kString, kArray, kObject };
  Kind kind = Kind::kNull;
  bool boolean = false;
  std::string text;               // a string, or a number as the file writes it
  std::vector<std::string> keys;  // of an object; items[i] belongs to keys[i]
  std::vector<JsonValue> items;
  // The keys of an object have no order, and ReadJsonValue refuses a key that is listed twice. An array has an order.
  friend bool operator==(const JsonValue& a, const JsonValue& b) {
    if (a.kind != b.kind || a.boolean != b.boolean || a.text != b.text || a.items.size() != b.items.size())
      return false;
    if (a.kind != Kind::kObject) return a.items == b.items;
    for (size_t i = 0; i < a.keys.size(); ++i) {
      const auto at = std::find(b.keys.begin(), b.keys.end(), a.keys[i]);
      if (at == b.keys.end() || !(a.items[i] == b.items[size_t(at - b.keys.begin())])) return false;
    }
    return true;
  }
};

namespace detail {

inline constexpr int kMaxJsonDepth = 32;

inline JsonValue ReadJsonValue(st::Scanner& scan, std::string_view text, int depth) {
  using Kind = JsonValue::Kind;
  if (depth > kMaxJsonDepth)
    throw std::runtime_error("JSON nesting exceeds " + std::to_string(kMaxJsonDepth) + " levels");
  JsonValue value;
  if (scan.Peek('{') || scan.Peek('[')) {
    const bool object = scan.Peek('{');
    const char close = object ? '}' : ']';
    value.kind = object ? Kind::kObject : Kind::kArray;
    scan.Expect(object ? '{' : '[');
    while (!scan.Peek(close)) {
      if (object) {
        std::string key = scan.Str();
        if (std::find(value.keys.begin(), value.keys.end(), key) != value.keys.end()) {
          throw std::runtime_error("JSON key " + key + " is listed twice");
        }
        value.keys.push_back(std::move(key));
        scan.Expect(':');
      }
      value.items.push_back(ReadJsonValue(scan, text, depth + 1));
      scan.Separator(close);
    }
    scan.Expect(close);
  } else if (scan.Peek('"')) {
    value.kind = Kind::kString;
    value.text = scan.Str();
  } else if (scan.Peek('t') || scan.Peek('f') || scan.Peek('n')) {
    value.kind = scan.Peek('n') ? Kind::kNull : Kind::kBool;
    value.boolean = scan.Peek('t');
    scan.Skip();
  } else {
    scan.Ws();
    const size_t start = scan.pos();
    scan.Real();
    value.kind = Kind::kNumber;
    value.text = text.substr(start, scan.pos() - start);
  }
  return value;
}

}  // namespace detail

inline JsonValue ParseJson(std::string_view text) {
  st::Scanner scan(text, "config.json", /*recover=*/true);
  JsonValue value = detail::ReadJsonValue(scan, text, 0);
  scan.Finish();
  return value;
}

// Reads the fields of one object and remembers the names that it was asked for. The names in one list are aliases of one
// field: each alias that is present must hold the same value. A null is the same as an absent field.
class JsonFields {
 public:
  using FieldNames = std::initializer_list<const char*>;
  using Kind = JsonValue::Kind;

  JsonFields(const JsonValue& object, std::string path) : object_(object), path_(std::move(path)) {
    if (object.kind != Kind::kObject) Refuse("", "is not an object");
  }

  const JsonValue* Find(FieldNames names) {
    const JsonValue* found = nullptr;
    std::string found_name;
    for (const char* name : names) {
      asked_.insert(name);
      const auto at = std::find(object_.keys.begin(), object_.keys.end(), name);
      if (at == object_.keys.end()) continue;
      const JsonValue& value = object_.items[size_t(at - object_.keys.begin())];
      if (value.kind == Kind::kNull) continue;
      if (found && !(*found == value)) Refuse(name, "is not equal to its alias " + found_name);
      found = &value;
      found_name = name;
    }
    return found;
  }
  const JsonValue& Require(FieldNames names) {
    const JsonValue* value = Find(names);
    if (!value) Refuse(*names.begin(), "is missing");
    return *value;
  }
  int Int(FieldNames names) { return ToInt(Require(names), *names.begin()); }
  float Real(FieldNames names) {
    const JsonValue& value = Require(names);
    float out = 0.0f;
    const char* end = value.text.data() + value.text.size();
    const auto parsed = value.kind == Kind::kNumber ? std::from_chars(value.text.data(), end, out)
                                                    : std::from_chars_result{nullptr, std::errc::invalid_argument};
    if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(out))
      Refuse(*names.begin(), "is not a finite FP32 number");
    return out;
  }
  bool Bool(FieldNames names) {
    const JsonValue& value = Require(names);
    if (value.kind != Kind::kBool) Refuse(*names.begin(), "is not true or false");
    return value.boolean;
  }
  std::vector<int> Ints(FieldNames names) {
    const JsonValue& value = Require(names);
    if (value.kind != Kind::kArray) Refuse(*names.begin(), "is not an array");
    std::vector<int> out;
    for (const JsonValue& item : value.items) out.push_back(ToInt(item, *names.begin()));
    return out;
  }
  void RequireText(const char* name, std::string_view want) {
    const JsonValue& value = Require({name});
    if (value.kind != Kind::kString || value.text != want) Refuse(name, "must be " + std::string(want));
  }
  void RequireTrue(const char* name) {
    if (!Bool({name})) Refuse(name, "must be true");
  }
  // A field that a checkpoint may omit has one supported value.
  void AllowOnlyInt(const char* name, int want) {
    if (Find({name}) && Int({name}) != want) Refuse(name, "must be " + std::to_string(want));
  }
  void Ignore(FieldNames names) { asked_.insert(names.begin(), names.end()); }

  std::vector<std::string> UnreadNames() const {
    std::vector<std::string> out;
    for (const std::string& key : object_.keys) {
      if (!asked_.contains(key)) out.push_back(path_.empty() ? key : path_ + "." + key);
    }
    return out;
  }
  void RefuseUnread() const {
    for (const std::string& name : UnreadNames())
      throw std::invalid_argument("kimi_k3 config: " + name + " is not a known field");
  }
  [[noreturn]] void Refuse(const std::string& name, const std::string& why) const {
    throw std::invalid_argument("kimi_k3 config: " + path_ + (path_.empty() || name.empty() ? "" : ".") + name + " " +
                                why);
  }

 private:
  int ToInt(const JsonValue& value, const char* name) const {
    int out = 0;
    const char* end = value.text.data() + value.text.size();
    const auto parsed = value.kind == Kind::kNumber ? std::from_chars(value.text.data(), end, out)
                                                    : std::from_chars_result{nullptr, std::errc::invalid_argument};
    if (parsed.ec != std::errc{} || parsed.ptr != end) Refuse(name, "is not a 32-bit integer");
    return out;
  }

  const JsonValue& object_;
  std::string path_;
  std::set<std::string> asked_;
};

}  // namespace crucible::kimi_k3
