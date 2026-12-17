#include "../../engine/ffi/crucible_plugin_v1.h"
#include <cassert>
#include <cstring>
#include <dlfcn.h>
#include <string>

int main(int argc, char** argv) {
  assert(argc == 2);
  void* lib = dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
  if (!lib) { std::fprintf(stderr,"%s\n",dlerror()); return 1; }
  auto get = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(lib,"crucible_plugin_v1"));
  assert(get && !dlsym(lib,"crucible_engine_load"));
  crucible_plugin_v1_t api{};
  assert(get(nullptr)==CRUCIBLE_E_INVALID_ARGUMENT);
  assert(get(&api)==CRUCIBLE_E_ABI);
  api.struct_size = sizeof(api);
  assert(get(&api)==CRUCIBLE_OK && api.abi_version == 1);
  assert(std::strcmp(api.family_name,"nemochonk")==0);
  assert(api.serve_start && api.serve_command && api.serve_stop);
  crucible_engine_t* engine = nullptr;
  crucible_load_cfg_t cfg{sizeof(cfg),"/nonexistent-nemochonk-checkpoint",1024,16,0,0};
  assert(api.engine_load(&cfg,&engine)!=CRUCIBLE_OK && !engine);
  char error[512]{};
  api.last_error(error,sizeof(error));
  assert(std::strstr(error,"NemoChonk"));
  assert(dlclose(lib)==0);
}
