# The host inspector and HIP library use the same vtable. Export only the v1 entry.
add_library(crucible_plugin_v1_hy4flash_obj OBJECT engine/ffi/plugin_v1.cc)
target_compile_definitions(crucible_plugin_v1_hy4flash_obj PRIVATE CRUCIBLE_PLUGIN_FAMILY="hy4flash")
target_compile_options(crucible_plugin_v1_hy4flash_obj PRIVATE -O2 -fPIC -fvisibility=hidden)
add_library(crucible_plugin_hy4flash_host SHARED
  $<TARGET_OBJECTS:crucible_plugin_v1_hy4flash_obj> $<TARGET_OBJECTS:crucible_c_api>
  engine/ffi/hy4flash_backend.cc)
target_compile_options(crucible_plugin_hy4flash_host PRIVATE -O2 -fPIC -fvisibility=hidden)
target_link_libraries(crucible_plugin_hy4flash_host PRIVATE crucible_host Threads::Threads)
target_link_options(crucible_plugin_hy4flash_host PRIVATE "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map")
set_target_properties(crucible_plugin_hy4flash_host PROPERTIES OUTPUT_NAME crucible_hy4flash_host
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib" LINK_DEPENDS "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map")

foreach(case IN ITEMS engram_prefetch paged_kv arena_plan plugin_abi)
  set(test test_hy4flash_${case})
  add_executable(${test} tests/hy4flash/${test}.cc)
  target_compile_options(${test} PRIVATE -UNDEBUG)
  target_link_libraries(${test} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  if(case STREQUAL "plugin_abi")
    add_dependencies(${test} crucible_plugin_hy4flash_host)
    add_test(NAME ${test} COMMAND ${test} "$<TARGET_FILE:crucible_plugin_hy4flash_host>" "${CMAKE_SOURCE_DIR}/tests/hy4flash")
  else()
    add_test(NAME ${test} COMMAND ${test})
  endif()
endforeach()

# TSan and ASan use separate build trees because their runtimes cannot coexist.
option(HY4FLASH_TSAN "Build the Hy4.1 Engram race test with ThreadSanitizer" OFF)
if(HY4FLASH_TSAN)
  target_compile_options(test_hy4flash_engram_prefetch PRIVATE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(test_hy4flash_engram_prefetch PRIVATE -fsanitize=thread)
endif()

set(HY4FLASH_HIP_DIR "hip_objs/hy4flash")
foreach(unit IN ITEMS dfly2 vision)
  string(TOUPPER "${unit}" upper)
  add_hip_tu_in(hy4flash_${unit}_kernels_tu_obj engine/model/hy4flash/hy4flash_${unit}_kernels_tu.hip
    HY4FLASH_${upper}_KERNELS_TU_OBJ "${HY4FLASH_HIP_DIR}" "" -ffp-contract=off -fvisibility=hidden)
endforeach()
add_hip_tu_in(hy4flash_ffi_obj engine/ffi/hy4flash_ffi.hip HY4FLASH_FFI_OBJ "${HY4FLASH_HIP_DIR}" ""
  -I${CMAKE_SOURCE_DIR} -ffp-contract=off -fvisibility=hidden)
set(HY4FLASH_W2_OBJS "${HY4FLASH_DFLY2_KERNELS_TU_OBJ}" "${HY4FLASH_VISION_KERNELS_TU_OBJ}" "${HY4FLASH_FFI_OBJ}")
add_custom_target(hy4flash_w2_objects DEPENDS ${HY4FLASH_W2_OBJS})

# These tests must also link in a checkout without the W1 target kernels.
add_hip_tu_in(hy4flash_test_linear_obj tests/hy4flash/linear_shim.hip HY4FLASH_TEST_LINEAR_OBJ
  "${HY4FLASH_HIP_DIR}" "" -UNDEBUG -ffp-contract=off)
function(hy4flash_gpu_test unit dependency)
  set(test test_hy4flash_${unit}_gpu)
  add_hip_tu_in(${test}_obj tests/hy4flash/${test}.hip obj "${HY4FLASH_HIP_DIR}" "" -UNDEBUG -ffp-contract=off)
  set(bin "${CMAKE_BINARY_DIR}/bin/${test}")
  add_custom_command(OUTPUT "${bin}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
      "${obj}" "${dependency}" "${HY4FLASH_TEST_LINEAR_OBJ}" ${ARGN} ${CRUCIBLE_LINK_RPATH} -pthread -o "${bin}"
    DEPENDS "${obj}" "${dependency}" "${HY4FLASH_TEST_LINEAR_OBJ}" ${ARGN}
    VERBATIM)
  add_custom_target(${test} DEPENDS "${bin}")
endfunction()
hy4flash_gpu_test(dfly2 "${HY4FLASH_DFLY2_KERNELS_TU_OBJ}")
hy4flash_gpu_test(vision "${HY4FLASH_VISION_KERNELS_TU_OBJ}")
hy4flash_gpu_test(unified_kv "${HY4FLASH_DFLY2_KERNELS_TU_OBJ}" "${HEAD_SCREEN_TU_OBJ}")
