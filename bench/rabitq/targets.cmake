# Standalone C ABI drivers. Compile the activation tap only into the two
# private driver TUs, never into the CLI, plugins or shared kernel objects.
add_library(rabitq_driver OBJECT EXCLUDE_FROM_ALL bench/rabitq/driver.cc)
target_compile_definitions(rabitq_driver PRIVATE RABITQ_BENCH=1)
target_compile_options(rabitq_driver PRIVATE -O3)
function(rabitq_driver_target family source)
  set(name "rabitq_${family}")
  add_hip_tu_in("${name}_core" "${source}" core "rabitq_objs" "${CRUCIBLE_MODEL_DEFS}" -DRABITQ_BENCH=1 -x hip)
  set(objects ${ARGN} "${core}" $<TARGET_OBJECTS:crucible_c_api> $<TARGET_OBJECTS:rabitq_driver>)
  set(bin "${CMAKE_BINARY_DIR}/bin/${name}")
  add_custom_command(OUTPUT "${bin}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH} ${objects}
            -Wl,--start-group "$<TARGET_FILE:crucible_host>" "$<TARGET_FILE:crucible_constraint>"
            "$<TARGET_FILE:crucible_xgr_core>" -Wl,--end-group ${CRUCIBLE_LINK_RPATH} -pthread -o "${bin}"
    DEPENDS ${objects} rabitq_driver crucible_c_api crucible_host crucible_constraint crucible_xgr_core
    COMMAND_EXPAND_LISTS VERBATIM)
  add_custom_target(${name} DEPENDS "${bin}")
endfunction()
rabitq_driver_target(exl3 engine/ffi/engine_ffi.hip ${CRUCIBLE_KERNEL_TU_OBJS})
rabitq_driver_target(nano engine/ffi/nemochonk_backend.cc ${NEMO_DFLASH2} $<TARGET_OBJECTS:nemochonk_entry>)
