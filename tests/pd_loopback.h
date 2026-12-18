// Ask the kernel for an ephemeral first port. The real listener must bind
// both consecutive ports: retry if a parallel process claimed either one.
#pragma once
#include "../engine/serve/pd_wire.h"
#include <memory>
#include <string_view>

template<class Service, class Config, class... Args>
std::unique_ptr<Service> ListenForTest(Config& receiver, Args&&... args) {
  namespace wire = crucible::pd::wire;
  for (int attempt = 0; attempt < 32; ++attempt) {
    sockaddr_in address = wire::detail::Address(receiver.bind[0], 0);
    socklen_t size = sizeof(address);
    int fd = wire::detail::Socket();
    bool ok = bind(fd, reinterpret_cast<sockaddr*>(&address), size) == 0 &&
              getsockname(fd, reinterpret_cast<sockaddr*>(&address), &size) == 0;
    close(fd);
    if (!ok) throw std::runtime_error("PD loopback test: no ephemeral port");
    receiver.port = ntohs(address.sin_port);
    if (receiver.port == 65535) continue;
    try {
      return std::make_unique<Service>(receiver, args...);
    } catch (const std::runtime_error& error) {
      if (std::string_view(error.what()) != "PD bind") throw;
    }
  }
  throw std::runtime_error("PD loopback test: no available port pair");
}
