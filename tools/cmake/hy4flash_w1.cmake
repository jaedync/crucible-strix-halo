# The production kernels and both parity tools share one non-RDC object.
add_hip_tu_in(hy4flash_kernels_tu_obj engine/model/hy4flash/hy4flash_kernels_tu.hip
              HY4FLASH_KERNELS_TU_OBJ "hip_objs/hy4flash" "" -ffp-contract=off -fvisibility=hidden)
add_executable(slice1_policy_test tests/hy4flash/slice1_policy_test.cc)
target_compile_options(slice1_policy_test PRIVATE -O2 -UNDEBUG -ffp-contract=off)
target_link_libraries(slice1_policy_test PRIVATE Threads::Threads)
add_test(NAME hy4flash_slice1_policy COMMAND slice1_policy_test)

foreach(test slice1_parity slice2_parity)
  add_hip_tu_in(${test}_obj tests/hy4flash/${test}.hip parity_obj
                "hip_objs/hy4flash" "" -UNDEBUG -ffp-contract=off)
  set(screen_obj "")
  if(test STREQUAL "slice1_parity")
    set(screen_obj "${HEAD_SCREEN_TU_OBJ}")
  endif()
  set(parity_bin "${CMAKE_BINARY_DIR}/bin/${test}")
  add_custom_command(OUTPUT "${parity_bin}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            "${parity_obj}" "${HY4FLASH_KERNELS_TU_OBJ}" ${screen_obj} ${CRUCIBLE_LINK_RPATH} -pthread -o "${parity_bin}"
    DEPENDS ${test}_obj "${parity_obj}" hy4flash_kernels_tu_obj "${HY4FLASH_KERNELS_TU_OBJ}" ${screen_obj}
    COMMAND_EXPAND_LISTS)
  add_custom_target(${test} DEPENDS "${parity_bin}")
endforeach()
