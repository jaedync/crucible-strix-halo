cmake_minimum_required(VERSION 3.22)
project(crucible LANGUAGES CXX ASM)

# Architecture 3 Phase 1: Modular multi-TU CMake + Ninja build for Crucible.
# Compiles pure host C++20 TUs with host clang++/g++ and extracted gfx1151
# kernel families as standalone .hip TUs with hipcc (zero devsplit.py, zero -fgpu-rdc).

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm installation root")
set(GPU_ARCH "gfx1151" CACHE STRING "Target AMDGPU offload architecture")
set(HIPCC "${ROCM_PATH}/bin/hipcc" CACHE FILEPATH "Path to hipcc driver")
set(CRUCIBLE_HIP_FLAGS "-O3" CACHE STRING "Optimization flags for HIP TUs")
option(QWEN4_MODEL_TARGET "Compile engine TUs with Qwen4-35B-A3B geometry and native FP8/BF16 kernels" OFF)
option(CRUCIBLE_EMBED_RPATH "Embed ROCM_PATH/lib as RUNPATH in linked modular binaries" ON)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
enable_testing()

# Strip build-host absolute paths from __FILE__ and debug info so release binaries carry no private worktree paths.
set(CRUCIBLE_PREFIX_MAP_FLAGS
  "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=."
  "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build"
  "-ffile-prefix-map=${ROCM_PATH}=/opt/rocm"
)
add_compile_options(${CRUCIBLE_PREFIX_MAP_FLAGS})

# ROCm 10.2's default rocm.cfg passes -frtlib-add-rpath; disable it when CRUCIBLE_EMBED_RPATH=OFF so
# portable release binaries carry zero build-host RUNPATH entries (m3c_link_gate.sh).
set(CRUCIBLE_LINK_RPATH "-fno-rtlib-add-rpath")
if(CRUCIBLE_EMBED_RPATH)
  set(CRUCIBLE_LINK_RPATH "-Wl,-rpath,${ROCM_PATH}/lib")
endif()

# ---------------------------------------------------------------------------
# 1. Pure host C++20 static library: crucible_host (zero HIP dependency)
# ---------------------------------------------------------------------------
add_library(crucible_host STATIC
  engine/runtime/addon_pipeline.cc
  engine/cli/version_tu.cc
)
target_compile_definitions(crucible_host PUBLIC MODULAR_BUILD=1)
target_compile_options(crucible_host PRIVATE -O2 -g -fPIC)
target_include_directories(crucible_host PUBLIC ${CMAKE_SOURCE_DIR}/engine)

# Pure C++20 host unit tests for AddonPipeline and serve addon wiring (zero HIP).
add_executable(addon_pipeline_test tests/addon_pipeline_test.cpp)
target_link_libraries(addon_pipeline_test PRIVATE crucible_host Threads::Threads)
target_compile_options(addon_pipeline_test PRIVATE -O2 -UNDEBUG)

add_executable(serve_addon_protocol_test tests/serve_addon_protocol_test.cpp)
target_link_libraries(serve_addon_protocol_test PRIVATE crucible_host Threads::Threads)
target_compile_options(serve_addon_protocol_test PRIVATE -O2 -UNDEBUG)

# BatchSession unit and invariant suite.
add_executable(batch_session_test tests/batch_session_test.cpp)
target_link_libraries(batch_session_test PRIVATE crucible_host Threads::Threads)
target_compile_options(batch_session_test PRIVATE -O2 -UNDEBUG)

# Append to a held slot against a cold prefill (needs the constraint library, as the session does).
add_executable(batch_append_test tests/batch_append_test.cpp)
target_link_libraries(batch_append_test PRIVATE crucible_host crucible_constraint Threads::Threads)
target_compile_options(batch_append_test PRIVATE -O2 -UNDEBUG)
add_test(NAME batch_append_test COMMAND batch_append_test)

# A sibling that forks its donor's prompt end against a cold run (OpenAI n > 1).
add_executable(batch_fork_test tests/batch_fork_test.cpp)
target_link_libraries(batch_fork_test PRIVATE crucible_host crucible_constraint Threads::Threads)
target_compile_options(batch_fork_test PRIVATE -O2 -UNDEBUG)
add_test(NAME batch_fork_test COMMAND batch_fork_test)

# Random event orders of the batched session against a reference model of each request.
add_executable(serve_protocol_fuzz_test tests/serve_protocol_fuzz_test.cpp)
target_link_libraries(serve_protocol_fuzz_test PRIVATE crucible_host crucible_constraint Threads::Threads)
target_compile_options(serve_protocol_fuzz_test PRIVATE -O2 -UNDEBUG)
add_test(NAME serve_protocol_fuzz_test COMMAND serve_protocol_fuzz_test)

add_executable(channel_stagger_test tests/channel_stagger_test.cpp)
target_compile_options(channel_stagger_test PRIVATE -O2 -UNDEBUG)
add_test(NAME channel_stagger_test COMMAND channel_stagger_test)

add_executable(prefill_checkpoints_test tests/prefill_checkpoints_test.cpp)
target_link_libraries(prefill_checkpoints_test PRIVATE crucible_host Threads::Threads)
target_compile_options(prefill_checkpoints_test PRIVATE -O2 -UNDEBUG)
add_test(NAME prefill_checkpoints_test COMMAND prefill_checkpoints_test)

add_executable(uma_ring_test tests/uma_ring_test.cpp)
target_link_libraries(uma_ring_test PRIVATE crucible_host Threads::Threads)
target_compile_options(uma_ring_test PRIVATE -O2 -UNDEBUG)

add_executable(qwen4_math_test tests/qwen4_math_test.cpp)
target_link_libraries(qwen4_math_test PRIVATE crucible_host Threads::Threads)
target_compile_options(qwen4_math_test PRIVATE -O2 -UNDEBUG)

add_executable(qwen4_loader_test tests/qwen4_loader_test.cpp)
target_link_libraries(qwen4_loader_test PRIVATE crucible_host Threads::Threads)
target_compile_definitions(qwen4_loader_test PRIVATE QWEN4_MODEL_TARGET=1)
target_compile_options(qwen4_loader_test PRIVATE -O2 -UNDEBUG)

add_executable(qwen4_dflash2_test tests/qwen4_dflash2_test.cpp)
target_link_libraries(qwen4_dflash2_test PRIVATE crucible_host Threads::Threads)
target_compile_definitions(qwen4_dflash2_test PRIVATE
  QWEN4_MODEL_TARGET=1
  CRUCIBLE_REPO_ROOT="${CMAKE_SOURCE_DIR}"
)
target_compile_options(qwen4_dflash2_test PRIVATE -O2 -UNDEBUG)

add_executable(qwen4_prefill_fast_test tests/qwen4_prefill_fast_test.cpp)
target_link_libraries(qwen4_prefill_fast_test PRIVATE crucible_host Threads::Threads)
target_compile_definitions(qwen4_prefill_fast_test PRIVATE QWEN4_MODEL_TARGET=1)
target_compile_options(qwen4_prefill_fast_test PRIVATE -O2 -UNDEBUG)
add_test(NAME qwen4_prefill_fast_test COMMAND qwen4_prefill_fast_test)

add_executable(qsa_union_merge_test tests/qsa_union_merge_test.cpp)
target_compile_options(qsa_union_merge_test PRIVATE -O2 -UNDEBUG)
add_test(NAME qsa_union_merge_test COMMAND qsa_union_merge_test)

add_executable(qsa_union_stage_test tests/qsa_union_stage_test.cpp)
target_link_libraries(qsa_union_stage_test PRIVATE crucible_host Threads::Threads)
target_compile_definitions(qsa_union_stage_test PRIVATE
  QWEN4_MODEL_TARGET=1
  CRUCIBLE_REPO_ROOT="${CMAKE_SOURCE_DIR}"
)
target_compile_options(qsa_union_stage_test PRIVATE -O2 -UNDEBUG)
add_test(NAME qsa_union_stage_test COMMAND qsa_union_stage_test)

add_executable(qwen4_moe_sg_stage_test tests/qwen4_moe_sg_stage_test.cpp)
target_link_libraries(qwen4_moe_sg_stage_test PRIVATE crucible_host Threads::Threads)
target_compile_definitions(qwen4_moe_sg_stage_test PRIVATE QWEN4_MODEL_TARGET=1)
target_compile_options(qwen4_moe_sg_stage_test PRIVATE -O2 -UNDEBUG)
add_test(NAME qwen4_moe_sg_stage_test COMMAND qwen4_moe_sg_stage_test)

add_executable(qwen4_2x_kernels_host_test tests/qwen4_2x_kernels_host_test.cpp)
target_link_libraries(qwen4_2x_kernels_host_test PRIVATE crucible_host Threads::Threads)
target_compile_definitions(qwen4_2x_kernels_host_test PRIVATE QWEN4_MODEL_TARGET=1)
target_compile_options(qwen4_2x_kernels_host_test PRIVATE -O2 -UNDEBUG)
add_test(NAME qwen4_2x_kernels_host_test COMMAND qwen4_2x_kernels_host_test)

add_executable(moe_alpha_norm_test tests/moe_alpha_norm_test.cpp)
target_link_libraries(moe_alpha_norm_test PRIVATE crucible_host Threads::Threads)
target_compile_definitions(moe_alpha_norm_test PRIVATE QWEN4_MODEL_TARGET=1)
target_compile_options(moe_alpha_norm_test PRIVATE -O2 -UNDEBUG)
add_test(NAME moe_alpha_norm_test COMMAND moe_alpha_norm_test)

foreach(phase_target IN ITEMS tool_phase_test qwen4_tool_phase_test)
  add_executable(${phase_target} tests/tool_phase_test.cpp)
  target_link_libraries(${phase_target} PRIVATE crucible_host Threads::Threads)
  target_compile_options(${phase_target} PRIVATE -O2 -UNDEBUG)
  add_test(NAME ${phase_target} COMMAND ${phase_target})
endforeach()
target_compile_definitions(qwen4_tool_phase_test PRIVATE QWEN4_MODEL_TARGET=1)

add_executable(confidence_test tests/confidence_test.cpp)
target_compile_options(confidence_test PRIVATE -O2 -UNDEBUG)
add_test(NAME confidence_test COMMAND confidence_test)

add_executable(head_screen_test tests/head_screen_test.cpp)
target_link_libraries(head_screen_test PRIVATE crucible_host Threads::Threads)
target_compile_options(head_screen_test PRIVATE -O2 -UNDEBUG)
add_test(NAME head_screen_test COMMAND head_screen_test)

add_executable(draft_overlap_test tests/draft_overlap_test.cpp)
target_compile_options(draft_overlap_test PRIVATE -O2 -UNDEBUG)
add_test(NAME draft_overlap_test COMMAND draft_overlap_test)

add_executable(draft_quant_host_test tests/draft_quant_host_test.cpp)
target_compile_options(draft_quant_host_test PRIVATE -O2 -UNDEBUG)
add_test(NAME draft_quant_host_test COMMAND draft_quant_host_test)

# Inkling 2 Mini pure-host C++20 unit tests (pack reader, 3-arena planner, DSpark MTP oracle, plugin ABI).
add_executable(full_attention_paged_test tests/full_attention_paged_test.cpp)
target_link_libraries(full_attention_paged_test PRIVATE crucible_host Threads::Threads)
target_compile_options(full_attention_paged_test PRIVATE -UNDEBUG)
add_test(NAME full_attention_paged_test COMMAND full_attention_paged_test)

add_executable(inkling2_pack_reader_test tests/inkling2/test_inkling2_pack_reader.cc)
target_link_libraries(inkling2_pack_reader_test PRIVATE crucible_host Threads::Threads)
target_compile_options(inkling2_pack_reader_test PRIVATE -O2 -UNDEBUG)
add_test(NAME inkling2_pack_reader_test COMMAND inkling2_pack_reader_test)

add_executable(inkling2_arena_plan_test tests/inkling2/test_inkling2_arena_plan.cc)
target_link_libraries(inkling2_arena_plan_test PRIVATE crucible_host Threads::Threads)
target_compile_options(inkling2_arena_plan_test PRIVATE -O2 -UNDEBUG)
add_test(NAME inkling2_arena_plan_test COMMAND inkling2_arena_plan_test)

add_executable(inkling2_mtp_test tests/inkling2/test_inkling2_mtp.cc)
target_include_directories(inkling2_mtp_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(inkling2_mtp_test PRIVATE crucible_host Threads::Threads)
target_compile_options(inkling2_mtp_test PRIVATE -O2 -UNDEBUG)
add_test(NAME inkling2_mtp_test COMMAND inkling2_mtp_test)

add_executable(inkling2_spec_verify_test tests/inkling2/test_inkling2_spec_verify.cc)
target_include_directories(inkling2_spec_verify_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(inkling2_spec_verify_test PRIVATE crucible_host Threads::Threads)
target_compile_options(inkling2_spec_verify_test PRIVATE -O2 -UNDEBUG)
add_test(NAME inkling2_spec_verify_test COMMAND inkling2_spec_verify_test)

add_executable(inkling2_dflash_test tests/inkling2/test_inkling2_dflash.cc)
target_include_directories(inkling2_dflash_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(inkling2_dflash_test PRIVATE crucible_host Threads::Threads)
target_compile_options(inkling2_dflash_test PRIVATE -O2 -UNDEBUG)
add_test(NAME inkling2_dflash_test COMMAND inkling2_dflash_test)

add_executable(inkling2_prefix_cache_test tests/inkling2/test_inkling2_prefix_cache.cc)
target_link_libraries(inkling2_prefix_cache_test PRIVATE crucible_host Threads::Threads)
target_compile_options(inkling2_prefix_cache_test PRIVATE -O2 -UNDEBUG)
add_test(NAME inkling2_prefix_cache_test COMMAND inkling2_prefix_cache_test)

add_executable(inkling2_prefix_cache_idle_test tests/inkling2/test_inkling2_prefix_cache_idle.cc)
target_link_libraries(inkling2_prefix_cache_idle_test PRIVATE crucible_host Threads::Threads)
target_compile_options(inkling2_prefix_cache_idle_test PRIVATE -O2 -UNDEBUG)
add_test(NAME inkling2_prefix_cache_idle_test COMMAND inkling2_prefix_cache_idle_test)

add_executable(inkling2_graph_cache_test tests/inkling2/test_inkling2_graph_cache.cc)
target_include_directories(inkling2_graph_cache_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_compile_options(inkling2_graph_cache_test PRIVATE -O2 -UNDEBUG)
add_test(NAME inkling2_graph_cache_test COMMAND inkling2_graph_cache_test)

add_executable(inkling2_gated_ablation_test tests/inkling2_gated_ablation_test.cpp)
target_include_directories(inkling2_gated_ablation_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(inkling2_gated_ablation_test PRIVATE crucible_host Threads::Threads)
target_compile_options(inkling2_gated_ablation_test PRIVATE -O2 -UNDEBUG)
add_test(NAME inkling2_gated_ablation_test COMMAND inkling2_gated_ablation_test)

# Meta Muse-Glimmer-1.5-30B pure-host C++20 unit tests (geometry, pack reader, EXL3/dense CPU ref, DFlash2).
add_executable(muse_glimmer_cpu_test tests/muse_glimmer/test_muse_glimmer_cpu.cc)
target_include_directories(muse_glimmer_cpu_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(muse_glimmer_cpu_test PRIVATE crucible_host Threads::Threads)
target_compile_options(muse_glimmer_cpu_test PRIVATE -O2 -UNDEBUG)
add_test(NAME muse_glimmer_cpu_test COMMAND muse_glimmer_cpu_test)

# GLM-5.3-Flash (glm5_next) pure-host C++20 unit tests (config/arena planner, CPU text ref, vision ref).
add_executable(glm5next_config_arena_test tests/glm5next/test_glm5next_config_arena.cc)
target_include_directories(glm5next_config_arena_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(glm5next_config_arena_test PRIVATE crucible_host Threads::Threads)
target_compile_options(glm5next_config_arena_test PRIVATE -O2 -UNDEBUG)
add_test(NAME glm5next_config_arena_test COMMAND glm5next_config_arena_test)

add_executable(glm5next_slot_checkpoints_test tests/glm5next/test_glm5next_slot_checkpoints.cc)
target_link_libraries(glm5next_slot_checkpoints_test PRIVATE crucible_host Threads::Threads)
target_compile_options(glm5next_slot_checkpoints_test PRIVATE -O2 -UNDEBUG)
add_test(NAME glm5next_slot_checkpoints_test COMMAND glm5next_slot_checkpoints_test)

add_executable(glm5next_sampled_drafts_test tests/glm5next/test_glm5next_sampled_drafts.cc)
target_link_libraries(glm5next_sampled_drafts_test PRIVATE crucible_host Threads::Threads)
target_compile_options(glm5next_sampled_drafts_test PRIVATE -O2 -UNDEBUG)
add_test(NAME glm5next_sampled_drafts_test COMMAND glm5next_sampled_drafts_test)

add_executable(glm5next_math_ref_test tests/glm5next/test_glm5next_math_ref.cc)
target_include_directories(glm5next_math_ref_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(glm5next_math_ref_test PRIVATE crucible_host Threads::Threads)
target_compile_options(glm5next_math_ref_test PRIVATE -O2 -UNDEBUG)
add_test(NAME glm5next_math_ref_test COMMAND glm5next_math_ref_test)

add_executable(glm5next_vision_ref_test tests/glm5next/test_glm5next_vision_ref.cc)
target_include_directories(glm5next_vision_ref_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(glm5next_vision_ref_test PRIVATE crucible_host Threads::Threads)
target_compile_options(glm5next_vision_ref_test PRIVATE -O2 -UNDEBUG)
add_test(NAME glm5next_vision_ref_test COMMAND glm5next_vision_ref_test)

add_executable(glm5next_vision_cache_test tests/glm5next/test_glm5next_vision_cache.cc)
target_include_directories(glm5next_vision_cache_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(glm5next_vision_cache_test PRIVATE crucible_host Threads::Threads)
target_compile_options(glm5next_vision_cache_test PRIVATE -O2 -UNDEBUG)
add_test(NAME glm5next_vision_cache_test COMMAND glm5next_vision_cache_test)

add_executable(glm5next_pack_reader_test tests/glm5next/test_glm5next_pack_reader.cc)
target_include_directories(glm5next_pack_reader_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(glm5next_pack_reader_test PRIVATE crucible_host Threads::Threads)
target_compile_options(glm5next_pack_reader_test PRIVATE -O2 -UNDEBUG)
add_test(NAME glm5next_pack_reader_test COMMAND glm5next_pack_reader_test)

add_executable(glm5next_stream_loader_test tests/glm5next/test_glm5next_stream_loader.cc)
target_include_directories(glm5next_stream_loader_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(glm5next_stream_loader_test PRIVATE crucible_host Threads::Threads)
target_compile_options(glm5next_stream_loader_test PRIVATE -O2 -UNDEBUG)
add_test(NAME glm5next_stream_loader_test COMMAND glm5next_stream_loader_test)

add_executable(glm5next_unified_kv_test tests/glm5next/test_glm5next_unified_kv.cc)
target_include_directories(glm5next_unified_kv_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(glm5next_unified_kv_test PRIVATE crucible_host Threads::Threads)
target_compile_options(glm5next_unified_kv_test PRIVATE -O2 -UNDEBUG)
add_test(NAME glm5next_unified_kv_test COMMAND glm5next_unified_kv_test)

# Kimi K3 and K3.1 host tests: descriptor and inventory, byte planner, reference operations and tiny forward parity.
add_executable(kimi_k3_descriptor_test tests/kimi_k3/test_kimi_k3_descriptor.cc)
target_include_directories(kimi_k3_descriptor_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(kimi_k3_descriptor_test PRIVATE crucible_host Threads::Threads)
target_compile_options(kimi_k3_descriptor_test PRIVATE -O2 -UNDEBUG)
add_test(NAME kimi_k3_descriptor_test COMMAND kimi_k3_descriptor_test)

add_executable(kimi_k3_byte_plan_test tests/kimi_k3/test_kimi_k3_byte_plan.cc)
target_include_directories(kimi_k3_byte_plan_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(kimi_k3_byte_plan_test PRIVATE crucible_host Threads::Threads)
target_compile_options(kimi_k3_byte_plan_test PRIVATE -O2 -UNDEBUG)
add_test(NAME kimi_k3_byte_plan_test COMMAND kimi_k3_byte_plan_test)

add_executable(kimi_k3_ref_ops_test tests/kimi_k3/test_kimi_k3_ref_ops.cc)
target_include_directories(kimi_k3_ref_ops_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(kimi_k3_ref_ops_test PRIVATE crucible_host Threads::Threads)
target_compile_options(kimi_k3_ref_ops_test PRIVATE -O2 -UNDEBUG)
add_test(NAME kimi_k3_ref_ops_test COMMAND kimi_k3_ref_ops_test)

add_executable(kimi_k3_forward_test tests/kimi_k3/test_kimi_k3_forward.cc)
target_include_directories(kimi_k3_forward_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(kimi_k3_forward_test PRIVATE crucible_host Threads::Threads)
target_compile_options(kimi_k3_forward_test PRIVATE -O2 -UNDEBUG)
add_test(NAME kimi_k3_forward_test COMMAND kimi_k3_forward_test)

# DeepSeek-V4.1-Flash (deepseek_v41) pure-host C++20 unit tests and synthetic parity driver.
add_executable(deepseekv41_config_arena_test tests/deepseekv41/test_deepseekv41_config_arena.cc)
target_include_directories(deepseekv41_config_arena_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_config_arena_test PRIVATE crucible_host Threads::Threads)
target_compile_options(deepseekv41_config_arena_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_config_arena_test COMMAND deepseekv41_config_arena_test)

add_executable(deepseekv41_math_engram_test tests/deepseekv41/test_deepseekv41_math_engram.cc)
target_include_directories(deepseekv41_math_engram_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_math_engram_test PRIVATE crucible_host Threads::Threads)
target_compile_options(deepseekv41_math_engram_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_math_engram_test COMMAND deepseekv41_math_engram_test)

add_executable(deepseekv41_stream_loader_test tests/deepseekv41/test_deepseekv41_stream_loader.cc)
target_include_directories(deepseekv41_stream_loader_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_stream_loader_test PRIVATE crucible_host Threads::Threads)
target_compile_options(deepseekv41_stream_loader_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_stream_loader_test COMMAND deepseekv41_stream_loader_test)

add_executable(deepseekv41_expert_store_test tests/deepseekv41/test_deepseekv41_expert_store.cc)
target_include_directories(deepseekv41_expert_store_test PRIVATE
  "${CMAKE_SOURCE_DIR}/tests/deepseekv41/fake_hip"
  "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_expert_store_test PRIVATE crucible_host Threads::Threads)
target_compile_options(deepseekv41_expert_store_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_expert_store_test COMMAND deepseekv41_expert_store_test)

add_executable(deepseekv41_dspark_test tests/deepseekv41/test_deepseekv41_dspark.cc)
target_include_directories(deepseekv41_dspark_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_dspark_test PRIVATE crucible_host crucible_constraint Threads::Threads)
target_compile_options(deepseekv41_dspark_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_dspark_test COMMAND deepseekv41_dspark_test)

add_executable(deepseekv41_draft_overlay_test tests/deepseekv41/test_deepseekv41_draft_overlay.cc)
target_include_directories(deepseekv41_draft_overlay_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_draft_overlay_test PRIVATE crucible_host crucible_constraint Threads::Threads)
target_compile_options(deepseekv41_draft_overlay_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_draft_overlay_test COMMAND deepseekv41_draft_overlay_test)

add_executable(deepseekv41_batched_test tests/deepseekv41/test_deepseekv41_batched.cc)
target_include_directories(deepseekv41_batched_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_batched_test PRIVATE crucible_host crucible_constraint Threads::Threads)
target_compile_options(deepseekv41_batched_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_batched_test COMMAND deepseekv41_batched_test)

add_executable(deepseekv41_prefix_cache_test tests/deepseekv41/test_deepseekv41_prefix_cache.cc)
target_include_directories(deepseekv41_prefix_cache_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_prefix_cache_test PRIVATE crucible_host crucible_constraint Threads::Threads)
target_compile_options(deepseekv41_prefix_cache_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_prefix_cache_test COMMAND deepseekv41_prefix_cache_test)

add_executable(deepseekv41_vision_test tests/deepseekv41/vision_test.cpp)
target_include_directories(deepseekv41_vision_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_vision_test PRIVATE crucible_host crucible_constraint Threads::Threads)
target_compile_options(deepseekv41_vision_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_vision_test COMMAND deepseekv41_vision_test)

# v0.45.2 aliased workspace layout and live-range disjointness proof (arena_plan.h).
add_executable(deepseekv41_arena_aliasing_test tests/deepseekv41/test_deepseekv41_arena_aliasing.cc)
target_include_directories(deepseekv41_arena_aliasing_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_compile_options(deepseekv41_arena_aliasing_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_arena_aliasing_test COMMAND deepseekv41_arena_aliasing_test)

# v0.45.2 prefill dispatch rules (prefill_policy.h).
add_executable(deepseekv41_prefill_policy_test tests/deepseekv41/test_deepseekv41_prefill_policy.cc)
target_include_directories(deepseekv41_prefill_policy_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_compile_options(deepseekv41_prefill_policy_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_prefill_policy_test COMMAND deepseekv41_prefill_policy_test)

# v0.45.2 fused HC bitwise-order proof (hc_fused_math.h).
add_executable(deepseekv41_hc_fused_host_test tests/deepseekv41/test_deepseekv41_hc_fused_host.cc)
target_include_directories(deepseekv41_hc_fused_host_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_compile_options(deepseekv41_hc_fused_host_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_hc_fused_host_test COMMAND deepseekv41_hc_fused_host_test)

# v0.45.2 WMMA router error bound and top-6 parity emulation (router_wmma.h).
add_executable(deepseekv41_router_wmma_host_test tests/deepseekv41/test_deepseekv41_router_wmma_host.cc)
target_include_directories(deepseekv41_router_wmma_host_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_router_wmma_host_test PRIVATE Threads::Threads)
target_compile_options(deepseekv41_router_wmma_host_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_router_wmma_host_test COMMAND deepseekv41_router_wmma_host_test)

# v0.45.2 Wht128 iu4 Lightning Indexer packing, budget, fallback, and recall checks (indexer_iu4.h).
add_executable(deepseekv41_indexer_iu4_host_test tests/deepseekv41/test_deepseekv41_indexer_iu4_host.cc)
target_include_directories(deepseekv41_indexer_iu4_host_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_compile_options(deepseekv41_indexer_iu4_host_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_indexer_iu4_host_test COMMAND deepseekv41_indexer_iu4_host_test)

# Phase 3D unified dynamic paged KV pool, segment controller, spill, LIFO pause, and telemetry (deepseekv41_paged_kv.h).
add_executable(deepseekv41_unified_kv_test tests/deepseekv41/test_deepseekv41_unified_kv.cc)
target_include_directories(deepseekv41_unified_kv_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_unified_kv_test PRIVATE crucible_host crucible_constraint Threads::Threads)
target_compile_options(deepseekv41_unified_kv_test PRIVATE -O2 -UNDEBUG)
add_test(NAME deepseekv41_unified_kv_test COMMAND deepseekv41_unified_kv_test)

add_executable(deepseekv41_parity_driver tests/deepseekv41/deepseekv41_parity_driver.cc)
target_include_directories(deepseekv41_parity_driver PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_parity_driver PRIVATE crucible_host Threads::Threads)
target_compile_options(deepseekv41_parity_driver PRIVATE -O2 -UNDEBUG)

# ---------------------------------------------------------------------------
# 2. Pure host C++20 static library: crucible_constraint (vendored xgrammar)
# ---------------------------------------------------------------------------
set(XGR_DIR "${CMAKE_SOURCE_DIR}/third_party/xgrammar")
file(GLOB XGR_ALL_SRCS CONFIGURE_DEPENDS
  "${XGR_DIR}/cpp/*.cc"
  "${XGR_DIR}/cpp/support/*.cc"
  "${XGR_DIR}/cpp/converter_ext/*.cc"
)
# The patches of one source apply in the order of the arguments.
function(patch_xgrammar source)
  set(rel "third_party/xgrammar/cpp/${source}")
  set(input "${CMAKE_SOURCE_DIR}/${rel}")
  list(TRANSFORM ARGN PREPEND "${CMAKE_SOURCE_DIR}/third_party/patches/xgrammar/" OUTPUT_VARIABLE diffs)
  set(output "${CMAKE_BINARY_DIR}/patched/${rel}")
  add_custom_command(
    OUTPUT "${output}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_SOURCE_DIR}/tools/vendor_patch.py"
            "${input}" ${diffs} "${output}" --path "${rel}"
    DEPENDS "${input}" ${diffs} "${CMAKE_SOURCE_DIR}/tools/vendor_patch.py"
    COMMENT "Patching vendored xgrammar ${source}"
    VERBATIM
  )
  set_source_files_properties("${output}" PROPERTIES
    COMPILE_OPTIONS "-fmacro-prefix-map=${CMAKE_BINARY_DIR}/patched/="
  )
  list(REMOVE_ITEM XGR_ALL_SRCS "${input}")
  list(APPEND XGR_ALL_SRCS "${output}")
  set(XGR_ALL_SRCS "${XGR_ALL_SRCS}" PARENT_SCOPE)
endfunction()
patch_xgrammar(json_schema_converter.cc 0001-bounded-string-control-characters.patch
  0010-optional-property-separator.patch)
patch_xgrammar(grammar_matcher.cc 0002-single-leaf-replay.patch 0007-accepted-mask-in-output.patch
  0008-configuration-mask-cache.patch)
patch_xgrammar(grammar_functor.cc 0003-xml-bounded-repeat-functor.patch)
patch_xgrammar(compiled_grammar.cc 0004-xml-bounded-repeat-bitsets.patch)
patch_xgrammar(grammar_parser.cc 0005-repeat-bound-overflow.patch)
patch_xgrammar(grammar_compiler.cc 0006-compile-dfa-and-parser-reuse.patch)
patch_xgrammar(tokenizer_info.cc 0009-trie-subtree-prefix.patch)
patch_xgrammar(structural_tag.cc 0011-shared-tag-prefix.patch)
patch_xgrammar(grammar_printer.cc 0012-ebnf-hex-escapes.patch)

add_library(crucible_xgr_core STATIC ${XGR_ALL_SRCS})
set_target_properties(crucible_xgr_core PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_definitions(crucible_xgr_core PRIVATE
  XGRAMMAR_ENABLE_CPPTRACE=0
  XGRAMMAR_LOG_CUSTOMIZE=1
)
target_compile_options(crucible_xgr_core PRIVATE -O2 -fPIC)
target_include_directories(crucible_xgr_core PRIVATE
  "${XGR_DIR}/include"
  "${XGR_DIR}/cpp"
)
target_include_directories(crucible_xgr_core SYSTEM PRIVATE
  "${XGR_DIR}/3rdparty/picojson"
  "${XGR_DIR}/3rdparty/dlpack/include"
)

add_library(crucible_constraint_xgr OBJECT engine/runtime/constraint_xgr.cc)
target_compile_definitions(crucible_constraint_xgr PRIVATE
  XGRAMMAR_ENABLE_CPPTRACE=0
  XGRAMMAR_LOG_CUSTOMIZE=1
)
target_compile_options(crucible_constraint_xgr PRIVATE -O2 -g -fPIC)
target_include_directories(crucible_constraint_xgr PRIVATE "${XGR_DIR}/include")
target_include_directories(crucible_constraint_xgr SYSTEM PRIVATE
  "${XGR_DIR}/cpp"
  "${XGR_DIR}/3rdparty/picojson"
  "${XGR_DIR}/3rdparty/dlpack/include"
)

add_executable(crucible-grammar-helper
  engine/runtime/constraint_helper_main.cc
  $<TARGET_OBJECTS:crucible_constraint_xgr>
)
target_link_libraries(crucible-grammar-helper PRIVATE crucible_xgr_core Threads::Threads)
target_compile_options(crucible-grammar-helper PRIVATE -O2)

set(HELPER_IMAGE_OBJ "${CMAKE_BINARY_DIR}/constraint_helper_image_data.o")
add_custom_command(
  OUTPUT "${HELPER_IMAGE_OBJ}"
  COMMAND "${CMAKE_CXX_COMPILER}" -c
          "-DGRAMMAR_HELPER_PATH=\"$<TARGET_FILE:crucible-grammar-helper>\""
          "${CMAKE_SOURCE_DIR}/engine/runtime/constraint_helper_image.S"
          -o "${HELPER_IMAGE_OBJ}"
  DEPENDS crucible-grammar-helper "${CMAKE_SOURCE_DIR}/engine/runtime/constraint_helper_image.S"
  COMMENT "Embedding crucible-grammar-helper image"
  VERBATIM
)

add_library(crucible_constraint STATIC
  engine/runtime/constraint_helper_image.cc
  $<TARGET_OBJECTS:crucible_constraint_xgr>
  "${HELPER_IMAGE_OBJ}"
)
target_compile_options(crucible_constraint PRIVATE -O2 -fPIC)
target_link_libraries(crucible_constraint PUBLIC crucible_xgr_core Threads::Threads)

# ---------------------------------------------------------------------------
# 3. Modular HIP kernel TUs (zero -fgpu-rdc, zero devsplit.py)
# ---------------------------------------------------------------------------
separate_arguments(HIP_EXTRA_FLAGS UNIX_COMMAND "${CRUCIBLE_HIP_FLAGS}")
set(CRUCIBLE_MODEL_DEFS "")
option(NEMOCHONK_WIDE_PREFILL "Enable 8192-row NemoChonk prompt passes (about 1 GiB extra GPU memory)" OFF)
option(NEMOCHONK_PREFILL_16K "Enable 16384-row NemoChonk prompt passes (default ON; +3072 MiB workspace vs 4096 rows)" ON)
if(NEMOCHONK_PREFILL_16K)
  add_compile_definitions(NEMOCHONK_PREFILL_16K=1)
  list(APPEND CRUCIBLE_MODEL_DEFS -DNEMOCHONK_PREFILL_16K=1)
endif()
if(NEMOCHONK_WIDE_PREFILL)
  add_compile_definitions(NEMOCHONK_WIDE_PREFILL=1)
  list(APPEND CRUCIBLE_MODEL_DEFS -DNEMOCHONK_WIDE_PREFILL=1)
endif()
if(QWEN4_MODEL_TARGET)
  list(APPEND CRUCIBLE_MODEL_DEFS -DQWEN4_MODEL_TARGET=1)
endif()

function(add_hip_tu_in TARGET_NAME SRC_REL OUT_OBJ_VAR OBJ_SUBDIR MODEL_DEFS)
  set(SRC_ABS "${CMAKE_SOURCE_DIR}/${SRC_REL}")
  get_filename_component(STEM "${SRC_REL}" NAME_WE)
  set(OBJ_DIR "${CMAKE_BINARY_DIR}/${OBJ_SUBDIR}")
  set(OBJ_PATH "${OBJ_DIR}/${STEM}.hip.o")
  set(DEP_PATH "${OBJ_DIR}/${STEM}.hip.o.d")

  add_custom_command(
    OUTPUT "${OBJ_PATH}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${OBJ_DIR}"
    COMMAND "${HIPCC}" ${HIP_EXTRA_FLAGS} -fPIC ${CRUCIBLE_PREFIX_MAP_FLAGS} ${MODEL_DEFS} -std=c++20
            --offload-arch=${GPU_ARCH}
            --rocm-path=${ROCM_PATH}
            -I${ROCM_PATH}/include
            -DMODULAR_BUILD=1
            -MMD -MP -MF "${DEP_PATH}"
            ${ARGN} -c "${SRC_ABS}" -o "${OBJ_PATH}"
    DEPFILE "${DEP_PATH}"
    DEPENDS "${SRC_ABS}"
    COMMENT "HIP (${GPU_ARCH}, no-rdc) ${SRC_REL}"
  )
  add_custom_target(${TARGET_NAME} DEPENDS "${OBJ_PATH}")
  set(${OUT_OBJ_VAR} "${OBJ_PATH}" PARENT_SCOPE)
endfunction()

function(add_hip_tu TARGET_NAME SRC_REL OUT_OBJ_VAR)
  add_hip_tu_in(${TARGET_NAME} "${SRC_REL}" _hip_obj "hip_objs" "${CRUCIBLE_MODEL_DEFS}" ${ARGN})
  set(${OUT_OBJ_VAR} "${_hip_obj}" PARENT_SCOPE)
endfunction()

# Hy4.1 Flash Phase 1: opt-in CPU inspector and synthetic parity, independent of the server ABI.
add_executable(hy4flash_inspect EXCLUDE_FROM_ALL engine/cli/hy4flash_inspect.cc)
target_compile_options(hy4flash_inspect PRIVATE -O2)
target_link_libraries(hy4flash_inspect PRIVATE Threads::Threads)
foreach(case schema weights forward)
  add_executable(hy4flash_${case}_test tests/hy4flash/${case}_test.cc)
  target_compile_options(hy4flash_${case}_test PRIVATE -O2 -UNDEBUG)
  target_link_libraries(hy4flash_${case}_test PRIVATE Threads::Threads)
endforeach()
add_test(NAME hy4flash_schema COMMAND hy4flash_schema_test
  "${CMAKE_SOURCE_DIR}/tests/hy4flash/config.json" "${CMAKE_BINARY_DIR}/hy4flash_schema_tmp")
add_executable(pr0_contracts_test tests/hy4flash/pr0_contracts_test.cc)
target_link_libraries(pr0_contracts_test PRIVATE Threads::Threads)
target_compile_options(pr0_contracts_test PRIVATE -O2 -UNDEBUG)
add_test(NAME hy4flash_pr0_contracts_test COMMAND pr0_contracts_test "${CMAKE_SOURCE_DIR}/tests/hy4flash/config.json")
add_test(NAME hy4flash_weights COMMAND hy4flash_weights_test)
add_test(NAME hy4flash_forward COMMAND hy4flash_forward_test)
set_tests_properties(hy4flash_forward PROPERTIES ENVIRONMENT "CRUCIBLE_EXACT=1")
add_hip_tu_in(hy4flash_parity_obj tests/hy4flash/parity.hip HY4FLASH_PARITY_OBJ
              "hip_objs/hy4flash" "" -UNDEBUG -ffp-contract=off)
set(HY4FLASH_PARITY_BIN "${CMAKE_BINARY_DIR}/bin/hy4flash_parity")
add_custom_command(OUTPUT "${HY4FLASH_PARITY_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
    "${HY4FLASH_PARITY_OBJ}" ${CRUCIBLE_LINK_RPATH} -o "${HY4FLASH_PARITY_BIN}"
  DEPENDS hy4flash_parity_obj "${HY4FLASH_PARITY_OBJ}"
  COMMAND_EXPAND_LISTS)
add_custom_target(hy4flash_parity DEPENDS "${HY4FLASH_PARITY_BIN}")

# Extracted real kernel families (38 standalone .hip TUs, zero -fgpu-rdc, zero devsplit.py).
# Ordered heaviest-first so Ninja schedules long HIP compiles at t=0 in parallel with host/xgrammar TUs.
set(CRUCIBLE_CORE_KERNEL_TU_SPECS
  "decode_moe_wide_r8_b:engine/layers/decode_moe_wide_r8_b_tu.hip:DECODE_MOE_WIDE_R8_B_OBJ"
  "decode_moe_wide_r8_a:engine/layers/decode_moe_wide_r8_a_tu.hip:DECODE_MOE_WIDE_R8_A_OBJ"
  "decode_moe_wide_r7_b:engine/layers/decode_moe_wide_r7_b_tu.hip:DECODE_MOE_WIDE_R7_B_OBJ"
  "decode_moe_wide_r7_a:engine/layers/decode_moe_wide_r7_a_tu.hip:DECODE_MOE_WIDE_R7_A_OBJ"
  "decode_moe_wide_r6_b:engine/layers/decode_moe_wide_r6_b_tu.hip:DECODE_MOE_WIDE_R6_B_OBJ"
  "decode_moe_wide_r6_a:engine/layers/decode_moe_wide_r6_a_tu.hip:DECODE_MOE_WIDE_R6_A_OBJ"
  "decode_moe_wide_r5_b:engine/layers/decode_moe_wide_r5_b_tu.hip:DECODE_MOE_WIDE_R5_B_OBJ"
  "decode_moe_wide_r5_a:engine/layers/decode_moe_wide_r5_a_tu.hip:DECODE_MOE_WIDE_R5_A_OBJ"
  "decode_moe_wide_r34_b:engine/layers/decode_moe_wide_r34_b_tu.hip:DECODE_MOE_WIDE_R34_B_OBJ"
  "decode_moe_wide_r34_a:engine/layers/decode_moe_wide_r34_a_tu.hip:DECODE_MOE_WIDE_R34_A_OBJ"
  "decode_moe_wide_r12:engine/layers/decode_moe_wide_r12_tu.hip:DECODE_MOE_WIDE_R12_OBJ"
  "decode_moe_k3_hi:engine/layers/decode_moe_k3_hi_tu.hip:DECODE_MOE_K3_HI_OBJ"
  "decode_moe_k3_lo:engine/layers/decode_moe_k3_lo_tu.hip:DECODE_MOE_K3_LO_OBJ"
  "decode_moe_k4:engine/layers/decode_moe_k4_tu.hip:DECODE_MOE_K4_OBJ"
  "decode_moe_narrow:engine/layers/decode_moe_narrow_tu.hip:DECODE_MOE_NARROW_OBJ"
  "decode_gemv_policy_hi:engine/exl3/decode_gemv_policy_hi_tu.hip:DECODE_GEMV_POLICY_HI_OBJ"
  "decode_gemv_policy:engine/exl3/decode_gemv_policy_tu.hip:DECODE_GEMV_POLICY_OBJ"
  "decode_gemv_base:engine/exl3/decode_gemv_base_tu.hip:DECODE_GEMV_BASE_OBJ"
  "decode_gemv_ring:engine/exl3/decode_gemv_ring_tu.hip:DECODE_GEMV_RING_OBJ"
  "moe_tile_pair_hi:engine/layers/moe_tile_pair_hi_tu.hip:MOE_TILE_PAIR_HI_OBJ"
  "moe_tile_pair_k75:engine/layers/moe_tile_pair_k75_tu.hip:MOE_TILE_PAIR_K75_OBJ"
  "moe_tile_pair_lo:engine/layers/moe_tile_pair_lo_tu.hip:MOE_TILE_PAIR_LO_OBJ"
  "moe_tile_kernels:engine/layers/moe_tile_kernels_tu.hip:MOE_TILE_TU_OBJ"
  "prefill_moe_fx:engine/layers/prefill_moe_fx_tu.hip:PREFILL_MOE_FX_OBJ"
  "prefill_moe_pair:engine/layers/prefill_moe_pair_tu.hip:PREFILL_MOE_PAIR_OBJ"
  "prefill_moe_gemm_f32:engine/layers/prefill_moe_gemm_f32_tu.hip:PREFILL_MOE_GEMM_F32_OBJ"
  "prefill_moe_gemm_f16:engine/layers/prefill_moe_gemm_f16_tu.hip:PREFILL_MOE_GEMM_F16_OBJ"
  "prefill_linear:engine/exl3/prefill_linear_tu.hip:PREFILL_LINEAR_OBJ"
  "prefill_gdn_epi:engine/layers/prefill_gdn_epi_tu.hip:PREFILL_GDN_EPI_OBJ"
  "decode_moe_sg_k8:engine/layers/decode_moe_sg_k8_tu.hip:DECODE_MOE_SG_K8_OBJ"
  "decode_moe_sg_k7:engine/layers/decode_moe_sg_k7_tu.hip:DECODE_MOE_SG_K7_OBJ"
  "decode_moe_sg:engine/layers/decode_moe_sg_tu.hip:DECODE_MOE_SG_OBJ"
  "hc_kernels:engine/layers/hc_kernels_tu.hip:HC_TU_OBJ"
  "qsa_kernels:engine/layers/qsa_kernels_tu.hip:QSA_TU_OBJ"
  "gdn_kernels:engine/layers/gdn_kernels_tu.hip:GDN_TU_OBJ"
  "exl3_kernels:engine/exl3/exl3_kernels_tu.hip:EXL3_TU_OBJ"
  "head_screen:engine/exl3/head_screen_tu.hip:HEAD_SCREEN_TU_OBJ"
  "layers_kernels:engine/layers/layers_kernels_tu.hip:LAYERS_TU_OBJ"
)

set(CRUCIBLE_KERNEL_TU_OBJS "")
foreach(_spec IN LISTS CRUCIBLE_CORE_KERNEL_TU_SPECS)
  string(REPLACE ":" ";" _parts "${_spec}")
  list(GET _parts 0 _stem)
  list(GET _parts 1 _src)
  list(GET _parts 2 _var)
  add_hip_tu("crucible_${_stem}" "${_src}" "${_var}")
  list(APPEND CRUCIBLE_KERNEL_TU_OBJS "${${_var}}")
endforeach()
# The engine core: engine/engine.hip with the C ABI backend (Pillar 2), the CLI entry renamed to CrucibleCliMain.
add_hip_tu(crucible_engine_ffi engine/ffi/engine_ffi.hip ENGINE_CORE_OBJ)

# The extended ablation kernels (Qwen4 Heretic sidecars, format crucible.ablate.2): Qwen4 only.
if(QWEN4_MODEL_TARGET)
  add_hip_tu(crucible_ablation_ext engine/layers/ablation_ext_tu.hip ABLATION_EXT_OBJ)
  list(APPEND CRUCIBLE_KERNEL_TU_OBJS "${ABLATION_EXT_OBJ}")
endif()

# ---------------------------------------------------------------------------
# 4. libcrucible_engine.a (Pillar 2): the engine core, every kernel TU and the C ABI layer (engine/ffi/crucible_c_api.h).
#    The engine binaries and the Rust binaries link it whole (--whole-archive), with crucible_host, crucible_constraint
#    and crucible_xgr_core. No RPATH.
# ---------------------------------------------------------------------------
add_library(crucible_c_api OBJECT engine/ffi/crucible_c_api.cc)
target_compile_options(crucible_c_api PRIVATE -O2 -g -fPIC)
set_source_files_properties(${ENGINE_CORE_OBJ} ${CRUCIBLE_KERNEL_TU_OBJS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(crucible_engine STATIC $<TARGET_OBJECTS:crucible_c_api> ${ENGINE_CORE_OBJ} ${CRUCIBLE_KERNEL_TU_OBJS})
set_target_properties(crucible_engine PROPERTIES LINKER_LANGUAGE CXX)
add_dependencies(crucible_engine crucible_engine_ffi)

add_library(crucible_cli_main OBJECT engine/cli/main.cc)
target_compile_options(crucible_cli_main PRIVATE -O2)

# This GPU test uses the public screen entry points and needs no model files.
if(QWEN4_MODEL_TARGET)
  add_hip_tu(deepconf_gpu_test_obj tests/runtime/deepconf_gpu_test.hip DEEPCONF_GPU_OBJ)
  set(DEEPCONF_GPU_BIN "${CMAKE_BINARY_DIR}/bin/deepconf_gpu_test")
  add_custom_command(OUTPUT "${DEEPCONF_GPU_BIN}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            "${DEEPCONF_GPU_OBJ}" -Wl,--start-group "${HEAD_SCREEN_TU_OBJ}" -Wl,--end-group
            ${CRUCIBLE_LINK_RPATH} -pthread -o "${DEEPCONF_GPU_BIN}"
    DEPENDS "${DEEPCONF_GPU_OBJ}" "${HEAD_SCREEN_TU_OBJ}"
    COMMAND_EXPAND_LISTS)
  add_custom_target(deepconf_gpu_test DEPENDS "${DEEPCONF_GPU_BIN}")
endif()

# Fast modular link verification executable (links extracted HIP TUs + pure host libs).
set(SMOKE_HOST_OBJ "${CMAKE_BINARY_DIR}/modular_link_smoke.o")
add_custom_command(
  OUTPUT "${SMOKE_HOST_OBJ}"
  COMMAND "${CMAKE_CXX_COMPILER}" -std=c++20 -O2 -UNDEBUG -DMODULAR_BUILD=1
          ${CRUCIBLE_PREFIX_MAP_FLAGS}
          -I${ROCM_PATH}/include -D__HIP_PLATFORM_AMD__
          -c "${CMAKE_SOURCE_DIR}/tests/modular_link_smoke.cc" -o "${SMOKE_HOST_OBJ}"
  DEPENDS "${CMAKE_SOURCE_DIR}/tests/modular_link_smoke.cc" crucible_host
  COMMENT "CXX tests/modular_link_smoke.cc"
)

set(MODULAR_SMOKE_BIN "${CMAKE_BINARY_DIR}/bin/crucible_modular_smoke")
add_custom_command(
  OUTPUT "${MODULAR_SMOKE_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${SMOKE_HOST_OBJ}" ${CRUCIBLE_KERNEL_TU_OBJS}
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${MODULAR_SMOKE_BIN}"
  DEPENDS "${SMOKE_HOST_OBJ}" ${CRUCIBLE_KERNEL_TU_OBJS}
          crucible_host crucible_constraint crucible_xgr_core
  COMMENT "LINK bin/crucible_modular_smoke (modular multi-TU)"
)
add_custom_target(crucible_modular_smoke ALL DEPENDS "${MODULAR_SMOKE_BIN}")

# Full modular Flash-Next or Qwen4 engine binary (links engine.hip + extracted kernel TUs + host libs).
if(QWEN4_MODEL_TARGET)
  set(CRUCIBLE_BIN "${CMAKE_BINARY_DIR}/bin/crucible-qwen4")
else()
  set(CRUCIBLE_BIN "${CMAKE_BINARY_DIR}/bin/crucible")
endif()
add_custom_command(
  OUTPUT "${CRUCIBLE_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          $<TARGET_OBJECTS:crucible_cli_main>
          # One linker word: hipcc then passes the archive to the host linker and does not unbundle it.
          "-Wl,--whole-archive,$<TARGET_FILE:crucible_engine>,--no-whole-archive"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${CRUCIBLE_BIN}"
  DEPENDS crucible_cli_main crucible_engine crucible_host crucible_constraint crucible_xgr_core
          $<TARGET_OBJECTS:crucible_cli_main> $<TARGET_FILE:crucible_engine>
  COMMENT "LINK ${CRUCIBLE_BIN} (libcrucible_engine.a, zero devsplit, zero -fgpu-rdc)"
  COMMAND_EXPAND_LISTS
)
if(QWEN4_MODEL_TARGET)
  add_custom_target(crucible_qwen4 DEPENDS "${CRUCIBLE_BIN}")
else()
  add_custom_target(crucible DEPENDS "${CRUCIBLE_BIN}")
endif()

# ---------------------------------------------------------------------------
# 5. Per-family dynamic engine plugin (Pillar 2 M3): libcrucible_qwen4.so / libcrucible_flashnext.so.
#    Compiles plugin_v1.cc with -fvisibility=hidden and links with plugin_v1.map so crucible_plugin_v1
#    is the sole exported global symbol. Loaded on demand by the unified `crucible` Rust binary via dlopen.
# ---------------------------------------------------------------------------
if(QWEN4_MODEL_TARGET)
  set(CRUCIBLE_PLUGIN_FAMILY_NAME "qwen4")
  set(CRUCIBLE_PLUGIN_SO "${CMAKE_BINARY_DIR}/lib/libcrucible_qwen4.so")
else()
  set(CRUCIBLE_PLUGIN_FAMILY_NAME "flashnext")
  set(CRUCIBLE_PLUGIN_SO "${CMAKE_BINARY_DIR}/lib/libcrucible_flashnext.so")
endif()

add_library(crucible_plugin_v1_obj OBJECT engine/ffi/plugin_v1.cc)
target_compile_options(crucible_plugin_v1_obj PRIVATE -O2 -g -fPIC -fvisibility=hidden)
target_compile_definitions(crucible_plugin_v1_obj PRIVATE
  CRUCIBLE_PLUGIN_FAMILY="${CRUCIBLE_PLUGIN_FAMILY_NAME}"
)

add_custom_command(
  OUTPUT "${CRUCIBLE_PLUGIN_SO}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
  COMMAND "${HIPCC}" -shared -fPIC --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          $<TARGET_OBJECTS:crucible_plugin_v1_obj>
          "-Wl,--whole-archive,$<TARGET_FILE:crucible_engine>,--no-whole-archive"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>"
          -Wl,--end-group
          "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${CRUCIBLE_PLUGIN_SO}"
  DEPENDS crucible_plugin_v1_obj crucible_engine crucible_host crucible_constraint crucible_xgr_core
          "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          $<TARGET_OBJECTS:crucible_plugin_v1_obj> $<TARGET_FILE:crucible_engine>
  COMMENT "LINK ${CRUCIBLE_PLUGIN_SO} (crucible_plugin_v1)"
  COMMAND_EXPAND_LISTS
)
add_custom_target(crucible_plugin DEPENDS "${CRUCIBLE_PLUGIN_SO}")

# Opt-in Qwen4 plugin target in the default (QWEN4_MODEL_TARGET=OFF) build graph so tools/build_release_plugins.sh
# builds all eight release plugins in one Ninja invocation while compiling xgrammar, crucible_host, and crucible_c_api once.
if(NOT QWEN4_MODEL_TARGET)
  set(CRUCIBLE_QWEN4_MODEL_DEFS ${CRUCIBLE_MODEL_DEFS} -DQWEN4_MODEL_TARGET=1)
  set(CRUCIBLE_QWEN4_KERNEL_TU_OBJS "")
  foreach(_spec IN LISTS CRUCIBLE_CORE_KERNEL_TU_SPECS)
    string(REPLACE ":" ";" _parts "${_spec}")
    list(GET _parts 0 _stem)
    list(GET _parts 1 _src)
    add_hip_tu_in("crucible_qwen4_${_stem}" "${_src}" _qwen4_obj "hip_objs_qwen4" "${CRUCIBLE_QWEN4_MODEL_DEFS}")
    list(APPEND CRUCIBLE_QWEN4_KERNEL_TU_OBJS "${_qwen4_obj}")
  endforeach()
  add_hip_tu_in(crucible_qwen4_ablation_ext engine/layers/ablation_ext_tu.hip QWEN4_ABLATION_EXT_OBJ "hip_objs_qwen4" "${CRUCIBLE_QWEN4_MODEL_DEFS}")
  list(APPEND CRUCIBLE_QWEN4_KERNEL_TU_OBJS "${QWEN4_ABLATION_EXT_OBJ}")
  add_hip_tu_in(crucible_qwen4_engine_ffi engine/ffi/engine_ffi.hip QWEN4_ENGINE_CORE_OBJ "hip_objs_qwen4" "${CRUCIBLE_QWEN4_MODEL_DEFS}")

  set_source_files_properties(${QWEN4_ENGINE_CORE_OBJ} ${CRUCIBLE_QWEN4_KERNEL_TU_OBJS}
    PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
  add_library(crucible_engine_qwen4 STATIC EXCLUDE_FROM_ALL
    $<TARGET_OBJECTS:crucible_c_api> ${QWEN4_ENGINE_CORE_OBJ} ${CRUCIBLE_QWEN4_KERNEL_TU_OBJS})
  set_target_properties(crucible_engine_qwen4 PROPERTIES LINKER_LANGUAGE CXX)
  add_dependencies(crucible_engine_qwen4 crucible_qwen4_engine_ffi)

  add_library(crucible_plugin_v1_qwen4_obj OBJECT EXCLUDE_FROM_ALL engine/ffi/plugin_v1.cc)
  target_compile_options(crucible_plugin_v1_qwen4_obj PRIVATE -O2 -g -fPIC -fvisibility=hidden)
  target_compile_definitions(crucible_plugin_v1_qwen4_obj PRIVATE CRUCIBLE_PLUGIN_FAMILY="qwen4")

  set(CRUCIBLE_PLUGIN_QWEN4_SO "${CMAKE_BINARY_DIR}/lib/libcrucible_qwen4.so")
  add_custom_command(
    OUTPUT "${CRUCIBLE_PLUGIN_QWEN4_SO}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
    COMMAND "${HIPCC}" -shared -fPIC --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            $<TARGET_OBJECTS:crucible_plugin_v1_qwen4_obj>
            "-Wl,--whole-archive,$<TARGET_FILE:crucible_engine_qwen4>,--no-whole-archive"
            -Wl,--start-group
            "$<TARGET_FILE:crucible_host>"
            "$<TARGET_FILE:crucible_constraint>"
            "$<TARGET_FILE:crucible_xgr_core>"
            -Wl,--end-group
            "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
            ${CRUCIBLE_LINK_RPATH} -pthread
            -o "${CRUCIBLE_PLUGIN_QWEN4_SO}"
    DEPENDS crucible_plugin_v1_qwen4_obj crucible_engine_qwen4 crucible_host crucible_constraint crucible_xgr_core
            "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
            $<TARGET_OBJECTS:crucible_plugin_v1_qwen4_obj> $<TARGET_FILE:crucible_engine_qwen4>
    COMMENT "LINK ${CRUCIBLE_PLUGIN_QWEN4_SO} (crucible_plugin_v1)"
    COMMAND_EXPAND_LISTS
  )
  add_custom_target(crucible_plugin_qwen4 DEPENDS "${CRUCIBLE_PLUGIN_QWEN4_SO}")

  # Offline reference drivers use custom targets without ALL. They are separate from the plugins.
  add_hip_tu_in(crucible_kld_qwen4_obj tests/qualification/kld_qwen4.hip KLD_QWEN4_OBJ "hip_objs_qwen4" "${CRUCIBLE_QWEN4_MODEL_DEFS}")
  set(KLD_QWEN4 "${CMAKE_BINARY_DIR}/bin/crucible-kld-qwen4")
  add_custom_command(OUTPUT "${KLD_QWEN4}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            "${KLD_QWEN4_OBJ}" ${CRUCIBLE_QWEN4_KERNEL_TU_OBJS}
            -Wl,--start-group
            "$<TARGET_FILE:crucible_host>"
            "$<TARGET_FILE:crucible_constraint>"
            "$<TARGET_FILE:crucible_xgr_core>"
            -Wl,--end-group
            ${CRUCIBLE_LINK_RPATH} -pthread -o "${KLD_QWEN4}"
    DEPENDS "${KLD_QWEN4_OBJ}" ${CRUCIBLE_QWEN4_KERNEL_TU_OBJS}
            crucible_host crucible_constraint crucible_xgr_core
    COMMENT "LINK bin/crucible-kld-qwen4"
    COMMAND_EXPAND_LISTS)
  add_custom_target(crucible_kld_qwen4 DEPENDS "${KLD_QWEN4}")
  set_property(TARGET crucible_kld_qwen4 PROPERTY EXCLUDE_FROM_ALL TRUE)
endif()

# ---------------------------------------------------------------------------
# 6. Inkling 2 Mini per-family dynamic engine plugin (Pillar 3 Phase 3A):
#    - crucible_plugin_inkling2: lib/libcrucible_inkling2.so (HIP gfx1151, independent of engine.hip)
#    - crucible_plugin_inkling2_host: lib/libcrucible_inkling2_host.so (pure host C++20 for CPU CI dlopen tests)
# ---------------------------------------------------------------------------
add_library(crucible_plugin_v1_inkling2_obj OBJECT engine/ffi/plugin_v1.cc)
target_compile_options(crucible_plugin_v1_inkling2_obj PRIVATE -O2 -g -fPIC -fvisibility=hidden)
target_compile_definitions(crucible_plugin_v1_inkling2_obj PRIVATE
  CRUCIBLE_PLUGIN_FAMILY="inkling2"
)

add_library(crucible_plugin_inkling2_host SHARED
  $<TARGET_OBJECTS:crucible_plugin_v1_inkling2_obj>
  $<TARGET_OBJECTS:crucible_c_api>
  engine/ffi/inkling2_backend.cc
)
target_compile_options(crucible_plugin_inkling2_host PRIVATE -O2 -g -fPIC -fvisibility=hidden)
target_link_libraries(crucible_plugin_inkling2_host PRIVATE crucible_host Threads::Threads)
target_link_options(crucible_plugin_inkling2_host PRIVATE
  "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
)
set_target_properties(crucible_plugin_inkling2_host PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  OUTPUT_NAME "crucible_inkling2_host"
  LINK_DEPENDS "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
)

add_executable(inkling2_plugin_abi_test tests/inkling2/test_inkling2_plugin_abi.cc)
target_include_directories(inkling2_plugin_abi_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(inkling2_plugin_abi_test PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME inkling2_plugin_abi_test
         COMMAND inkling2_plugin_abi_test "$<TARGET_FILE:crucible_plugin_inkling2_host>")

add_hip_tu(crucible_inkling2_kernels engine/model/inkling2/gpu_kernels_tu.hip INKLING2_KERNELS_OBJ)
add_hip_tu(crucible_inkling2_ffi     engine/ffi/inkling2_ffi.hip             INKLING2_FFI_OBJ)

set(CRUCIBLE_PLUGIN_INKLING2_SO "${CMAKE_BINARY_DIR}/lib/libcrucible_inkling2.so")
add_custom_command(
  OUTPUT "${CRUCIBLE_PLUGIN_INKLING2_SO}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
  COMMAND "${HIPCC}" -shared -fPIC --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          $<TARGET_OBJECTS:crucible_plugin_v1_inkling2_obj>
          $<TARGET_OBJECTS:crucible_c_api>
          "${INKLING2_FFI_OBJ}"
          "${INKLING2_KERNELS_OBJ}"
          "${HEAD_SCREEN_TU_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${CRUCIBLE_PLUGIN_INKLING2_SO}"
  DEPENDS crucible_plugin_v1_inkling2_obj crucible_c_api crucible_inkling2_ffi crucible_inkling2_kernels crucible_host
          "${INKLING2_FFI_OBJ}" "${INKLING2_KERNELS_OBJ}" crucible_head_screen "${HEAD_SCREEN_TU_OBJ}"
          "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          $<TARGET_OBJECTS:crucible_plugin_v1_inkling2_obj> $<TARGET_OBJECTS:crucible_c_api>
  COMMENT "LINK ${CRUCIBLE_PLUGIN_INKLING2_SO} (crucible_plugin_v1 family=inkling2)"
  COMMAND_EXPAND_LISTS
)
add_custom_target(crucible_plugin_inkling2 DEPENDS "${CRUCIBLE_PLUGIN_INKLING2_SO}")

add_hip_tu(test_inkling2_prefix_cache_gpu_obj tests/inkling2/test_inkling2_prefix_cache_gpu.hip
           TEST_INKLING2_PREFIX_CACHE_GPU_OBJ)
set(TEST_INKLING2_PREFIX_CACHE_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_inkling2_prefix_cache_gpu")
add_custom_command(
  OUTPUT "${TEST_INKLING2_PREFIX_CACHE_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_INKLING2_PREFIX_CACHE_GPU_OBJ}"
          "${INKLING2_KERNELS_OBJ}"
          "${HEAD_SCREEN_TU_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${TEST_INKLING2_PREFIX_CACHE_GPU_BIN}"
  DEPENDS test_inkling2_prefix_cache_gpu_obj crucible_inkling2_kernels crucible_head_screen crucible_host
          "${TEST_INKLING2_PREFIX_CACHE_GPU_OBJ}" "${INKLING2_KERNELS_OBJ}" "${HEAD_SCREEN_TU_OBJ}"
  COMMENT "LINK ${TEST_INKLING2_PREFIX_CACHE_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_inkling2_prefix_cache_gpu DEPENDS "${TEST_INKLING2_PREFIX_CACHE_GPU_BIN}")

# ---------------------------------------------------------------------------
# 6B. Meta Muse-Glimmer-1.5-30B per-family dynamic engine plugin (Issue #266):
#     - crucible_plugin_muse_glimmer: lib/libcrucible_muse_glimmer.so (HIP gfx1151, independent of engine.hip)
#     - crucible_plugin_muse_glimmer_host: lib/libcrucible_muse_glimmer_host.so (pure host C++20 for CPU dlopen tests)
# ---------------------------------------------------------------------------
add_library(crucible_plugin_v1_muse_glimmer_obj OBJECT engine/ffi/plugin_v1.cc)
target_compile_options(crucible_plugin_v1_muse_glimmer_obj PRIVATE -O2 -g -fPIC -fvisibility=hidden)
target_compile_definitions(crucible_plugin_v1_muse_glimmer_obj PRIVATE
  CRUCIBLE_PLUGIN_FAMILY="muse_glimmer"
)

add_library(crucible_plugin_muse_glimmer_host SHARED
  $<TARGET_OBJECTS:crucible_plugin_v1_muse_glimmer_obj>
  $<TARGET_OBJECTS:crucible_c_api>
  engine/ffi/muse_glimmer_backend.cc
)
target_compile_options(crucible_plugin_muse_glimmer_host PRIVATE -O2 -g -fPIC -fvisibility=hidden)
target_link_libraries(crucible_plugin_muse_glimmer_host PRIVATE crucible_host Threads::Threads)
target_link_options(crucible_plugin_muse_glimmer_host PRIVATE
  "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
)
set_target_properties(crucible_plugin_muse_glimmer_host PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  OUTPUT_NAME "crucible_muse_glimmer_host"
  LINK_DEPENDS "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
)

add_executable(muse_glimmer_plugin_abi_test tests/muse_glimmer/test_muse_glimmer_plugin_abi.cc)
target_include_directories(muse_glimmer_plugin_abi_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(muse_glimmer_plugin_abi_test PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME muse_glimmer_plugin_abi_test
         COMMAND muse_glimmer_plugin_abi_test "$<TARGET_FILE:crucible_plugin_muse_glimmer_host>")

add_hip_tu(crucible_muse_glimmer_kernels engine/model/muse_glimmer/muse_glimmer_kernels_tu.hip MUSE_GLIMMER_KERNELS_OBJ)
add_hip_tu(crucible_muse_glimmer_ffi     engine/ffi/muse_glimmer_ffi.hip              MUSE_GLIMMER_FFI_OBJ)

set(CRUCIBLE_PLUGIN_MUSE_GLIMMER_SO "${CMAKE_BINARY_DIR}/lib/libcrucible_muse_glimmer.so")
add_custom_command(
  OUTPUT "${CRUCIBLE_PLUGIN_MUSE_GLIMMER_SO}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
  COMMAND "${HIPCC}" -shared -fPIC --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          $<TARGET_OBJECTS:crucible_plugin_v1_muse_glimmer_obj>
          $<TARGET_OBJECTS:crucible_c_api>
          "${MUSE_GLIMMER_FFI_OBJ}"
          "${MUSE_GLIMMER_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${CRUCIBLE_PLUGIN_MUSE_GLIMMER_SO}"
  DEPENDS crucible_plugin_v1_muse_glimmer_obj crucible_c_api crucible_muse_glimmer_ffi crucible_muse_glimmer_kernels crucible_host
          "${MUSE_GLIMMER_FFI_OBJ}" "${MUSE_GLIMMER_KERNELS_OBJ}"
          "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          $<TARGET_OBJECTS:crucible_plugin_v1_muse_glimmer_obj> $<TARGET_OBJECTS:crucible_c_api>
  COMMENT "LINK ${CRUCIBLE_PLUGIN_MUSE_GLIMMER_SO} (crucible_plugin_v1 family=muse_glimmer)"
  COMMAND_EXPAND_LISTS
)
add_custom_target(crucible_plugin_muse_glimmer DEPENDS "${CRUCIBLE_PLUGIN_MUSE_GLIMMER_SO}")

add_hip_tu(test_muse_glimmer_gpu_parity_obj tests/muse_glimmer/test_muse_glimmer_gpu_parity.hip TEST_MUSE_GLIMMER_GPU_PARITY_OBJ)
set(TEST_MUSE_GLIMMER_GPU_PARITY_BIN "${CMAKE_BINARY_DIR}/bin/test_muse_glimmer_gpu_parity")
add_custom_command(
  OUTPUT "${TEST_MUSE_GLIMMER_GPU_PARITY_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_MUSE_GLIMMER_GPU_PARITY_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_MUSE_GLIMMER_GPU_PARITY_BIN}"
  DEPENDS test_muse_glimmer_gpu_parity_obj crucible_host "${TEST_MUSE_GLIMMER_GPU_PARITY_OBJ}"
  COMMENT "LINK ${TEST_MUSE_GLIMMER_GPU_PARITY_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_muse_glimmer_gpu_parity DEPENDS "${TEST_MUSE_GLIMMER_GPU_PARITY_BIN}")

# ---------------------------------------------------------------------------
# 7. GLM-5.3-Flash (glm5_next) per-family dynamic engine plugin (Phase 1A/1B):
#    - crucible_plugin_glm5next: lib/libcrucible_glm5next.so (HIP gfx1151, independent of engine.hip)
#    - crucible_plugin_glm5next_host: lib/libcrucible_glm5next_host.so (pure host C++20 for CPU CI dlopen tests)
# ---------------------------------------------------------------------------
add_library(crucible_plugin_v1_glm5next_obj OBJECT engine/ffi/plugin_v1.cc)
target_compile_options(crucible_plugin_v1_glm5next_obj PRIVATE -O2 -g -fPIC -fvisibility=hidden)
target_compile_definitions(crucible_plugin_v1_glm5next_obj PRIVATE
  CRUCIBLE_PLUGIN_FAMILY="glm5next"
)

add_library(crucible_plugin_glm5next_host SHARED
  $<TARGET_OBJECTS:crucible_plugin_v1_glm5next_obj>
  $<TARGET_OBJECTS:crucible_c_api>
  engine/ffi/glm5next_backend.cc
)
target_compile_options(crucible_plugin_glm5next_host PRIVATE -O2 -g -fPIC -fvisibility=hidden)
target_link_libraries(crucible_plugin_glm5next_host PRIVATE crucible_host Threads::Threads)
target_link_options(crucible_plugin_glm5next_host PRIVATE
  "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
)
set_target_properties(crucible_plugin_glm5next_host PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  OUTPUT_NAME "crucible_glm5next_host"
  LINK_DEPENDS "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
)

add_executable(glm5next_plugin_abi_test tests/glm5next/test_glm5next_plugin_abi.cc)
target_include_directories(glm5next_plugin_abi_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(glm5next_plugin_abi_test PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME glm5next_plugin_abi_test
         COMMAND glm5next_plugin_abi_test "$<TARGET_FILE:crucible_plugin_glm5next_host>")

add_hip_tu(crucible_glm5next_kernels engine/model/glm5next/glm5next_kernels_tu.hip GLM5NEXT_KERNELS_OBJ)
add_hip_tu(crucible_glm5next_ffi     engine/ffi/glm5next_ffi.hip              GLM5NEXT_FFI_OBJ)

set(CRUCIBLE_PLUGIN_GLM5NEXT_SO "${CMAKE_BINARY_DIR}/lib/libcrucible_glm5next.so")
add_custom_command(
  OUTPUT "${CRUCIBLE_PLUGIN_GLM5NEXT_SO}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
  COMMAND "${HIPCC}" -shared -fPIC --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          $<TARGET_OBJECTS:crucible_plugin_v1_glm5next_obj>
          $<TARGET_OBJECTS:crucible_c_api>
          "${GLM5NEXT_FFI_OBJ}"
          "${GLM5NEXT_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${CRUCIBLE_PLUGIN_GLM5NEXT_SO}"
  DEPENDS crucible_plugin_v1_glm5next_obj crucible_c_api crucible_glm5next_ffi crucible_glm5next_kernels crucible_host
          "${GLM5NEXT_FFI_OBJ}" "${GLM5NEXT_KERNELS_OBJ}"
          "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          $<TARGET_OBJECTS:crucible_plugin_v1_glm5next_obj> $<TARGET_OBJECTS:crucible_c_api>
  COMMENT "LINK ${CRUCIBLE_PLUGIN_GLM5NEXT_SO} (crucible_plugin_v1 family=glm5next)"
  COMMAND_EXPAND_LISTS
)
add_custom_target(crucible_plugin_glm5next DEPENDS "${CRUCIBLE_PLUGIN_GLM5NEXT_SO}")

# Prefix reuse after a routed thought and after a speculative turn end, on the real GLM session (built offline, run on
# the GPU host).
foreach(name routed_thought spec_checkpoint)
  set(test "test_glm5next_${name}_gpu")
  set(bin "${CMAKE_BINARY_DIR}/bin/${test}")
  add_hip_tu(${test}_obj tests/glm5next/${test}.hip obj)
  add_custom_command(
    OUTPUT "${bin}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            "${obj}"
            "${GLM5NEXT_FFI_OBJ}"
            "${GLM5NEXT_KERNELS_OBJ}"
            -Wl,--start-group
            "$<TARGET_FILE:crucible_host>"
            -Wl,--end-group
            ${CRUCIBLE_LINK_RPATH} -pthread
            -o "${bin}"
    DEPENDS ${test}_obj crucible_glm5next_ffi crucible_glm5next_kernels crucible_host
            "${obj}" "${GLM5NEXT_FFI_OBJ}" "${GLM5NEXT_KERNELS_OBJ}"
    COMMENT "LINK ${bin}"
    COMMAND_EXPAND_LISTS
  )
  add_custom_target(${test} DEPENDS "${bin}")
endforeach()

add_hip_tu(test_glm5next_vision_cache_gpu_obj tests/glm5next/test_glm5next_vision_cache_gpu.hip TEST_GLM5NEXT_VISION_CACHE_GPU_OBJ)
set(TEST_GLM5NEXT_VISION_CACHE_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_glm5next_vision_cache_gpu")
add_custom_command(
  OUTPUT "${TEST_GLM5NEXT_VISION_CACHE_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_GLM5NEXT_VISION_CACHE_GPU_OBJ}"
          "${GLM5NEXT_FFI_OBJ}"
          "${GLM5NEXT_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${TEST_GLM5NEXT_VISION_CACHE_GPU_BIN}"
  DEPENDS test_glm5next_vision_cache_gpu_obj crucible_glm5next_ffi crucible_glm5next_kernels crucible_host
          "${TEST_GLM5NEXT_VISION_CACHE_GPU_OBJ}" "${GLM5NEXT_FFI_OBJ}" "${GLM5NEXT_KERNELS_OBJ}"
  COMMENT "LINK ${TEST_GLM5NEXT_VISION_CACHE_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_glm5next_vision_cache_gpu DEPENDS "${TEST_GLM5NEXT_VISION_CACHE_GPU_BIN}")

# Multi-row decode kernels: bit parity with one weight read per row (built offline, run on the GPU host).
add_hip_tu(test_glm5next_decode_rows_gpu_obj tests/glm5next/test_glm5next_decode_rows_gpu.hip TEST_GLM5NEXT_DECODE_ROWS_GPU_OBJ)
set(TEST_GLM5NEXT_DECODE_ROWS_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_glm5next_decode_rows_gpu")
add_custom_command(
  OUTPUT "${TEST_GLM5NEXT_DECODE_ROWS_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_GLM5NEXT_DECODE_ROWS_GPU_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${TEST_GLM5NEXT_DECODE_ROWS_GPU_BIN}"
  DEPENDS test_glm5next_decode_rows_gpu_obj crucible_host "${TEST_GLM5NEXT_DECODE_ROWS_GPU_OBJ}"
  COMMENT "LINK ${TEST_GLM5NEXT_DECODE_ROWS_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_glm5next_decode_rows_gpu DEPENDS "${TEST_GLM5NEXT_DECODE_ROWS_GPU_BIN}")

# Decode projections with F16 weights: bit parity with one output per workgroup (built offline, run on the GPU host).
add_hip_tu(test_glm5next_f16_tiles_gpu_obj tests/glm5next/test_glm5next_f16_tiles_gpu.hip TEST_GLM5NEXT_F16_TILES_GPU_OBJ)
set(TEST_GLM5NEXT_F16_TILES_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_glm5next_f16_tiles_gpu")
add_custom_command(
  OUTPUT "${TEST_GLM5NEXT_F16_TILES_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_GLM5NEXT_F16_TILES_GPU_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${TEST_GLM5NEXT_F16_TILES_GPU_BIN}"
  DEPENDS test_glm5next_f16_tiles_gpu_obj crucible_host "${TEST_GLM5NEXT_F16_TILES_GPU_OBJ}"
  COMMENT "LINK ${TEST_GLM5NEXT_F16_TILES_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_glm5next_f16_tiles_gpu DEPENDS "${TEST_GLM5NEXT_F16_TILES_GPU_BIN}")

# Kernel parity against the CPU reference, and the synthetic model run of the release qualification, which loads the
# plugin from its first argument (built offline, run on the GPU host).
foreach(test test_glm5next_gpu_parity test_glm5next_e2e_synthetic)
  set(bin "${CMAKE_BINARY_DIR}/bin/${test}")
  add_hip_tu(${test}_obj tests/glm5next/${test}.hip obj)
  add_custom_command(
    OUTPUT "${bin}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            "${obj}"
            -Wl,--start-group
            "$<TARGET_FILE:crucible_host>"
            -Wl,--end-group
            ${CRUCIBLE_LINK_RPATH} -pthread -ldl
            -o "${bin}"
    DEPENDS ${test}_obj crucible_host "${obj}"
    COMMENT "LINK ${bin}"
    COMMAND_EXPAND_LISTS
  )
  add_custom_target(${test} DEPENDS "${bin}")
endforeach()

# ---------------------------------------------------------------------------
# 8. DeepSeek-V4.1-Flash (deepseek_v41) per-family dynamic engine plugin:
#    - crucible_plugin_deepseekv41: lib/libcrucible_deepseekv41.so (HIP gfx1151, independent of engine.hip)
#    - crucible_plugin_deepseekv41_host: lib/libcrucible_deepseekv41_host.so (pure host C++20 for CPU CI dlopen tests)
# ---------------------------------------------------------------------------
add_library(crucible_plugin_v1_deepseekv41_obj OBJECT engine/ffi/plugin_v1.cc)
target_compile_options(crucible_plugin_v1_deepseekv41_obj PRIVATE -O2 -g -fPIC -fvisibility=hidden)
target_compile_definitions(crucible_plugin_v1_deepseekv41_obj PRIVATE
  CRUCIBLE_PLUGIN_FAMILY="deepseekv41"
)

add_library(crucible_plugin_deepseekv41_host SHARED
  $<TARGET_OBJECTS:crucible_plugin_v1_deepseekv41_obj>
  $<TARGET_OBJECTS:crucible_c_api>
  engine/ffi/deepseekv41_backend.cc
)
target_compile_options(crucible_plugin_deepseekv41_host PRIVATE -O2 -g -fPIC -fvisibility=hidden)
target_link_libraries(crucible_plugin_deepseekv41_host PRIVATE crucible_host crucible_constraint Threads::Threads)
target_link_options(crucible_plugin_deepseekv41_host PRIVATE
  "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
)
set_target_properties(crucible_plugin_deepseekv41_host PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  OUTPUT_NAME "crucible_deepseekv41_host"
  LINK_DEPENDS "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
)

add_executable(deepseekv41_plugin_abi_test tests/deepseekv41/test_deepseekv41_plugin_abi.cc)
target_include_directories(deepseekv41_plugin_abi_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(deepseekv41_plugin_abi_test PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME deepseekv41_plugin_abi_test
         COMMAND deepseekv41_plugin_abi_test "$<TARGET_FILE:crucible_plugin_deepseekv41_host>")

add_hip_tu(crucible_deepseekv41_kernels        engine/model/deepseekv41/deepseekv41_kernels_tu.hip        DEEPSEEKV41_KERNELS_OBJ)
add_hip_tu(crucible_deepseekv41_vision_kernels engine/model/deepseekv41/deepseekv41_vision_kernels_tu.hip DEEPSEEKV41_VISION_KERNELS_OBJ)
add_hip_tu(crucible_deepseekv41_ffi            engine/ffi/deepseekv41_ffi.hip                             DEEPSEEKV41_FFI_OBJ)

set(CRUCIBLE_PLUGIN_DEEPSEEKV41_SO "${CMAKE_BINARY_DIR}/lib/libcrucible_deepseekv41.so")
add_custom_command(
  OUTPUT "${CRUCIBLE_PLUGIN_DEEPSEEKV41_SO}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
  COMMAND "${HIPCC}" -shared -fPIC --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          $<TARGET_OBJECTS:crucible_plugin_v1_deepseekv41_obj>
          $<TARGET_OBJECTS:crucible_c_api>
          "${DEEPSEEKV41_FFI_OBJ}"
          "${DEEPSEEKV41_KERNELS_OBJ}"
          "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>"
          -Wl,--end-group
          "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${CRUCIBLE_PLUGIN_DEEPSEEKV41_SO}"
  DEPENDS crucible_plugin_v1_deepseekv41_obj crucible_c_api crucible_deepseekv41_ffi
          crucible_deepseekv41_kernels crucible_deepseekv41_vision_kernels crucible_host
          crucible_constraint crucible_xgr_core
          "${DEEPSEEKV41_FFI_OBJ}" "${DEEPSEEKV41_KERNELS_OBJ}" "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
          "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          $<TARGET_OBJECTS:crucible_plugin_v1_deepseekv41_obj> $<TARGET_OBJECTS:crucible_c_api>
  COMMENT "LINK ${CRUCIBLE_PLUGIN_DEEPSEEKV41_SO} (crucible_plugin_v1 family=deepseekv41)"
  COMMAND_EXPAND_LISTS
)
add_custom_target(crucible_plugin_deepseekv41 DEPENDS "${CRUCIBLE_PLUGIN_DEEPSEEKV41_SO}")

add_hip_tu(test_deepseekv41_vision_gpu_obj tests/deepseekv41/test_deepseekv41_vision_gpu.hip TEST_DSV41_VISION_GPU_OBJ)
set(TEST_DEEPSEEKV41_VISION_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_vision_gpu")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_VISION_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_VISION_GPU_OBJ}"
          "${DEEPSEEKV41_KERNELS_OBJ}"
          "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${TEST_DEEPSEEKV41_VISION_GPU_BIN}"
  DEPENDS test_deepseekv41_vision_gpu_obj crucible_deepseekv41_kernels crucible_deepseekv41_vision_kernels crucible_host
          "${TEST_DSV41_VISION_GPU_OBJ}" "${DEEPSEEKV41_KERNELS_OBJ}" "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_VISION_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_vision_gpu DEPENDS "${TEST_DEEPSEEKV41_VISION_GPU_BIN}")

add_hip_tu(test_deepseekv41_e2e_synthetic_obj tests/deepseekv41/test_deepseekv41_e2e_synthetic.hip TEST_DSV41_E2E_SYNTH_OBJ)
set(TEST_DEEPSEEKV41_E2E_SYNTH_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_e2e_synthetic")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_E2E_SYNTH_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_E2E_SYNTH_OBJ}"
          "${DEEPSEEKV41_KERNELS_OBJ}"
          "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_DEEPSEEKV41_E2E_SYNTH_BIN}"
  DEPENDS test_deepseekv41_e2e_synthetic_obj crucible_deepseekv41_kernels crucible_deepseekv41_vision_kernels crucible_host
          "${TEST_DSV41_E2E_SYNTH_OBJ}" "${DEEPSEEKV41_KERNELS_OBJ}" "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_E2E_SYNTH_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_e2e_synthetic DEPENDS "${TEST_DEEPSEEKV41_E2E_SYNTH_BIN}")

add_hip_tu(test_deepseekv41_unified_kv_gpu_obj tests/deepseekv41/test_deepseekv41_unified_kv_gpu.hip TEST_DSV41_UNIFIED_KV_GPU_OBJ)
set(TEST_DEEPSEEKV41_UNIFIED_KV_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_unified_kv_gpu")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_UNIFIED_KV_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_UNIFIED_KV_GPU_OBJ}"
          "${DEEPSEEKV41_FFI_OBJ}"
          "${DEEPSEEKV41_KERNELS_OBJ}"
          "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_DEEPSEEKV41_UNIFIED_KV_GPU_BIN}"
  DEPENDS test_deepseekv41_unified_kv_gpu_obj crucible_deepseekv41_ffi crucible_deepseekv41_kernels
          crucible_deepseekv41_vision_kernels crucible_host crucible_constraint crucible_xgr_core
          "${TEST_DSV41_UNIFIED_KV_GPU_OBJ}" "${DEEPSEEKV41_FFI_OBJ}" "${DEEPSEEKV41_KERNELS_OBJ}"
          "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_UNIFIED_KV_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_unified_kv_gpu DEPENDS "${TEST_DEEPSEEKV41_UNIFIED_KV_GPU_BIN}")

add_hip_tu(test_deepseekv41_paged_kernels_gpu_obj tests/deepseekv41/test_deepseekv41_paged_kernels_gpu.hip TEST_DSV41_PAGED_KERNELS_GPU_OBJ)
set(TEST_DEEPSEEKV41_PAGED_KERNELS_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_paged_kernels_gpu")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_PAGED_KERNELS_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_PAGED_KERNELS_GPU_OBJ}"
          "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_DEEPSEEKV41_PAGED_KERNELS_GPU_BIN}"
  DEPENDS test_deepseekv41_paged_kernels_gpu_obj crucible_deepseekv41_vision_kernels crucible_host
          "${TEST_DSV41_PAGED_KERNELS_GPU_OBJ}" "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_PAGED_KERNELS_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_paged_kernels_gpu DEPENDS "${TEST_DEEPSEEKV41_PAGED_KERNELS_GPU_BIN}")

add_hip_tu(test_deepseekv41_batched_gpu_obj tests/deepseekv41/test_deepseekv41_batched_gpu.hip TEST_DSV41_BATCHED_GPU_OBJ)
set(TEST_DEEPSEEKV41_BATCHED_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_batched_gpu")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_BATCHED_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_BATCHED_GPU_OBJ}"
          "${DEEPSEEKV41_KERNELS_OBJ}"
          "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_DEEPSEEKV41_BATCHED_GPU_BIN}"
  DEPENDS test_deepseekv41_batched_gpu_obj crucible_deepseekv41_kernels crucible_deepseekv41_vision_kernels crucible_host
          "${TEST_DSV41_BATCHED_GPU_OBJ}" "${DEEPSEEKV41_KERNELS_OBJ}" "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_BATCHED_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_batched_gpu DEPENDS "${TEST_DEEPSEEKV41_BATCHED_GPU_BIN}")

# NemoChonk uses the same forward and session code in the CPU oracle and the HIP plugin.
add_library(nemochonk_entry OBJECT engine/ffi/plugin_v1.cc engine/ffi/nemochonk_serve.cc)
target_compile_options(nemochonk_entry PRIVATE -O2 -fPIC -fvisibility=hidden)
target_compile_definitions(nemochonk_entry PRIVATE CRUCIBLE_PLUGIN_FAMILY="nemochonk")
set(NEMO_MAP "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map")
add_library(crucible_plugin_nemochonk_host SHARED engine/ffi/nemochonk_backend.cc
  $<TARGET_OBJECTS:nemochonk_entry> $<TARGET_OBJECTS:crucible_c_api>)
target_compile_options(crucible_plugin_nemochonk_host PRIVATE -O2 -fvisibility=hidden)
target_link_libraries(crucible_plugin_nemochonk_host PRIVATE crucible_host crucible_constraint Threads::Threads)
target_link_options(crucible_plugin_nemochonk_host PRIVATE "-Wl,--version-script=${NEMO_MAP}")
set_target_properties(crucible_plugin_nemochonk_host PROPERTIES OUTPUT_NAME crucible_nemochonk_host
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib" LINK_DEPENDS "${NEMO_MAP}")

add_hip_tu(nemochonk_backend engine/ffi/nemochonk_backend.cc NEMO_FORWARD -x hip)
add_hip_tu(nemochonk_dflash2 engine/model/nemochonk/dflash2_kernels.hip NEMO_DFLASH2)
set(NEMO_OBJECTS "")
set(NEMO_GPU_TESTS "")
foreach(op IN ITEMS linear gdp dsa flash_linear flash_mixers ops parity g64 kld batch_decode routed_grouped_moe sparse_w2 tree vision huffman native_prefill native_wide native_scan native_attend native_experts native_select native_gather native_tile lora)
  set(obj "")
  if(op STREQUAL "flash_mixers")
    set(obj ${NEMO_OBJECTS})
    add_hip_tu(nemochonk_${op}_check tests/nemochonk/test_${op}.hip test_obj)
  elseif(op STREQUAL "parity")
    set(obj ${NEMO_OBJECTS} "${NEMO_DFLASH2}")
    add_hip_tu(nemochonk_parity_check tests/nemochonk/parity.cc test_obj -x hip)
  elseif(op STREQUAL "g64" OR op STREQUAL "batch_decode" OR op STREQUAL "routed_grouped_moe" OR op STREQUAL "sparse_w2")
    add_hip_tu(nemochonk_${op}_check tests/nemochonk/kernel_${op}.hip test_obj)
  elseif(op STREQUAL "lora")
    add_hip_tu(nemochonk_${op}_check tests/nemochonk/test_${op}_gpu.hip test_obj)
  else()
    if(op STREQUAL "tree" OR op STREQUAL "kld")
      set(obj "${NEMO_DFLASH2}")
    endif()
    add_hip_tu(nemochonk_${op}_check tests/nemochonk/test_${op}.hip test_obj)
  endif()
  if(op MATCHES "^(linear|gdp|dsa)$")
    add_hip_tu(nemochonk_${op} engine/model/nemochonk/${op}.hip obj)
    list(APPEND NEMO_OBJECTS "${obj}")
  endif()
  set(check "${CMAKE_BINARY_DIR}/bin/nemochonk_${op}_gpu")
  add_custom_command(OUTPUT "${check}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            "${test_obj}" ${obj} ${CRUCIBLE_LINK_RPATH} -o "${check}"
    DEPENDS "${test_obj}" ${obj} VERBATIM)
  list(APPEND NEMO_GPU_TESTS "${check}")
endforeach()
add_custom_target(nemochonk_gpu_tests DEPENDS ${NEMO_GPU_TESTS})
# Keep the long gate opt-in, separate from the short GPU suite.
add_hip_tu(nemochonk_kld_long_check tests/nemochonk/test_kld_long.hip NEMO_KLD_LONG_OBJ)
set(NEMO_KLD_LONG "${CMAKE_BINARY_DIR}/bin/nemochonk_kld_long_gpu")
add_custom_command(OUTPUT "${NEMO_KLD_LONG}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${NEMO_KLD_LONG_OBJ}" "${NEMO_DFLASH2}" ${CRUCIBLE_LINK_RPATH} -o "${NEMO_KLD_LONG}"
  DEPENDS "${NEMO_KLD_LONG_OBJ}" "${NEMO_DFLASH2}" VERBATIM)
add_custom_target(nemochonk_kld_long_gpu DEPENDS "${NEMO_KLD_LONG}")
# Offline reference driver. Only build it on request.
add_hip_tu(crucible_kld_nemochonk_obj tests/qualification/kld_nemochonk.hip KLD_NEMOCHONK_OBJ)
set(KLD_NEMOCHONK "${CMAKE_BINARY_DIR}/bin/crucible-kld-nemochonk")
add_custom_command(OUTPUT "${KLD_NEMOCHONK}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${KLD_NEMOCHONK_OBJ}" "${NEMO_DFLASH2}" ${CRUCIBLE_LINK_RPATH} -pthread -o "${KLD_NEMOCHONK}"
  DEPENDS "${KLD_NEMOCHONK_OBJ}" "${NEMO_DFLASH2}" VERBATIM)
add_custom_target(crucible_kld_nemochonk DEPENDS "${KLD_NEMOCHONK}")
set_property(TARGET crucible_kld_nemochonk PROPERTY EXCLUDE_FROM_ALL TRUE)
add_executable(nemochonk_kld_long_test tests/nemochonk/test_kld_long.cc)
target_compile_options(nemochonk_kld_long_test PRIVATE -UNDEBUG)
add_test(NAME nemochonk_kld_long_test COMMAND nemochonk_kld_long_test)
add_custom_target(nemochonk_huffman_gpu DEPENDS "${CMAKE_BINARY_DIR}/bin/nemochonk_huffman_gpu")
add_custom_target(nemochonk_native_prefill_gpu DEPENDS "${CMAKE_BINARY_DIR}/bin/nemochonk_native_prefill_gpu")
add_custom_target(nemochonk_native_wide_gpu DEPENDS "${CMAKE_BINARY_DIR}/bin/nemochonk_native_wide_gpu")
add_custom_target(nemochonk_native_scan_gpu DEPENDS "${CMAKE_BINARY_DIR}/bin/nemochonk_native_scan_gpu")
add_custom_target(nemochonk_native_attend_gpu DEPENDS "${CMAKE_BINARY_DIR}/bin/nemochonk_native_attend_gpu")
add_custom_target(nemochonk_native_experts_gpu DEPENDS "${CMAKE_BINARY_DIR}/bin/nemochonk_native_experts_gpu")
add_custom_target(nemochonk_native_select_gpu DEPENDS "${CMAKE_BINARY_DIR}/bin/nemochonk_native_select_gpu")
add_custom_target(nemochonk_native_gather_gpu DEPENDS "${CMAKE_BINARY_DIR}/bin/nemochonk_native_gather_gpu")
add_custom_target(nemochonk_lora_gpu DEPENDS "${CMAKE_BINARY_DIR}/bin/nemochonk_lora_gpu")
add_executable(nemochonk_huffman_test tests/nemochonk/kernel_huffman_test.cc)
target_compile_options(nemochonk_huffman_test PRIVATE -O2)
add_test(NAME nemochonk_huffman_test COMMAND nemochonk_huffman_test)

# Offline EXL3 full-k54 trunk calibration tools (opt-in targets; engine has no rocBLAS dependency).
add_executable(nemochonk_trunk_pack EXCLUDE_FROM_ALL tools/nemochonk_trunk_pack.cc)
target_compile_options(nemochonk_trunk_pack PRIVATE -O2)
set_target_properties(nemochonk_trunk_pack PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
foreach(tool IN ITEMS capture encode)
  set(name "nemochonk_trunk_${tool}")
  add_hip_tu(${name}_obj tools/${name}.hip trunk_obj)
  set(bin "${CMAKE_BINARY_DIR}/bin/${name}")
  add_custom_command(OUTPUT "${bin}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            "${trunk_obj}" ${CRUCIBLE_LINK_RPATH} -L${ROCM_PATH}/lib -lrocsolver -lrocblas -pthread -o "${bin}"
    DEPENDS "${trunk_obj}" VERBATIM)
  add_custom_target(${name} DEPENDS "${bin}")
endforeach()
# Flash uses the linear, GDP and DSA objects above. Nano also needs the fused and DFlash2 objects.
list(APPEND NEMO_OBJECTS "${NEMO_FORWARD}" "${NEMO_DFLASH2}")
add_hip_tu(nemochonk_dflash2_check tests/nemochonk/test_dflash2_gpu.hip NEMO_DFLASH2_TEST_OBJ)
set(NEMO_DFLASH2_GPU "${CMAKE_BINARY_DIR}/bin/nemochonk_dflash2_gpu")
add_custom_command(OUTPUT "${NEMO_DFLASH2_GPU}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${NEMO_DFLASH2_TEST_OBJ}" "${NEMO_DFLASH2}" ${CRUCIBLE_LINK_RPATH} -o "${NEMO_DFLASH2_GPU}"
  DEPENDS "${NEMO_DFLASH2_TEST_OBJ}" "${NEMO_DFLASH2}" VERBATIM)
add_custom_target(nemochonk_dflash2_gpu DEPENDS "${NEMO_DFLASH2_GPU}")
set(NEMO_SO "${CMAKE_BINARY_DIR}/lib/libcrucible_nemochonk.so")
add_custom_command(OUTPUT "${NEMO_SO}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
  COMMAND "${HIPCC}" -shared -fPIC --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          $<TARGET_OBJECTS:nemochonk_entry> $<TARGET_OBJECTS:crucible_c_api> ${NEMO_OBJECTS}
          -Wl,--start-group "$<TARGET_FILE:crucible_host>" "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>" -Wl,--end-group "-Wl,--version-script=${NEMO_MAP}" -Wl,-z,defs
          ${CRUCIBLE_LINK_RPATH} -pthread -o "${NEMO_SO}"
  DEPENDS nemochonk_entry crucible_c_api crucible_host crucible_constraint crucible_xgr_core "${NEMO_MAP}" ${NEMO_OBJECTS}
          $<TARGET_OBJECTS:nemochonk_entry> $<TARGET_OBJECTS:crucible_c_api>
  COMMAND_EXPAND_LISTS VERBATIM)
add_custom_target(crucible_plugin_nemochonk DEPENDS "${NEMO_SO}")

# Exercise private APIs without adding exports to the shared object.
foreach(unit IN ITEMS rollback cache lookup unified_kv router_bias_live)
  add_library(nemochonk_${unit}_driver OBJECT EXCLUDE_FROM_ALL tests/nemochonk/test_${unit}.cc)
  target_compile_options(nemochonk_${unit}_driver PRIVATE -O3)
  set(NEMO_CHECK "${CMAKE_BINARY_DIR}/bin/nemochonk_${unit}_gpu")
  add_custom_command(OUTPUT "${NEMO_CHECK}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
    COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
            $<TARGET_OBJECTS:nemochonk_${unit}_driver> $<TARGET_OBJECTS:nemochonk_entry>
            $<TARGET_OBJECTS:crucible_c_api> ${NEMO_OBJECTS}
            -Wl,--start-group "$<TARGET_FILE:crucible_host>" "$<TARGET_FILE:crucible_constraint>"
            "$<TARGET_FILE:crucible_xgr_core>" -Wl,--end-group
            ${CRUCIBLE_LINK_RPATH} -pthread -o "${NEMO_CHECK}"
    DEPENDS nemochonk_${unit}_driver nemochonk_entry crucible_c_api crucible_host crucible_constraint crucible_xgr_core ${NEMO_OBJECTS}
            $<TARGET_OBJECTS:nemochonk_${unit}_driver> $<TARGET_OBJECTS:nemochonk_entry>
            $<TARGET_OBJECTS:crucible_c_api>
    COMMAND_EXPAND_LISTS VERBATIM)
  add_custom_target(nemochonk_${unit}_gpu DEPENDS "${NEMO_CHECK}")
endforeach()

foreach(unit IN ITEMS flash_loader flash_ops flash_forward flash_state loader ops session plugin linear gdp dsa serve ablation router_bias routed_grouped_moe trunk dflash2 prompt_pass workspace_layout lora)
  set(check nemochonk_${unit}_test)
  add_executable(${check} tests/nemochonk/test_${unit}.cc)
  target_compile_options(${check} PRIVATE -UNDEBUG)
  target_include_directories(${check} PRIVATE "${CMAKE_SOURCE_DIR}")
  target_link_libraries(${check} PRIVATE crucible_host crucible_constraint Threads::Threads ${CMAKE_DL_LIBS})
  if(unit STREQUAL "plugin")
    add_dependencies(${check} crucible_plugin_nemochonk_host)
    add_test(NAME ${check} COMMAND ${check} $<TARGET_FILE:crucible_plugin_nemochonk_host>)
  else()
    if(unit STREQUAL "serve")
      target_sources(${check} PRIVATE engine/ffi/nemochonk_serve.cc)
    endif()
    add_test(NAME ${check} COMMAND ${check})
  endif()
endforeach()

add_executable(nemochonk_lookup_test tests/nemochonk/test_lookup.cc)
target_compile_definitions(nemochonk_lookup_test PRIVATE NEMO_LOOKUP_HOST_TEST)
add_test(NAME nemochonk_lookup_test COMMAND nemochonk_lookup_test)

add_test(NAME nemochonk_lookup_stats_test COMMAND nemochonk_session_test --lookup-stats)
set_tests_properties(nemochonk_lookup_stats_test PROPERTIES ENVIRONMENT "CRUCIBLE_SPEC_STATS=1"
  PASS_REGULAR_EXPRESSION "lookup_probes=1 lookup_steps=1 lookup_proposed=5 lookup_accepted=5")

add_executable(nemochonk_parity_test tests/nemochonk/parity.cc)
target_compile_options(nemochonk_parity_test PRIVATE -O1)
add_test(NAME nemochonk_parity_test COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_SOURCE_DIR}/tests/nemochonk/test_nemochonk_parity.py" --driver $<TARGET_FILE:nemochonk_parity_test>)
set_tests_properties(nemochonk_parity_test PROPERTIES SKIP_RETURN_CODE 77)

add_test(NAME nemochonk_lora_oracle_test COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_SOURCE_DIR}/tests/nemochonk/test_nemochonk_lora_oracle.py")
set_tests_properties(nemochonk_lora_oracle_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(kv_page_pool_test tests/kv_page_pool_test.cpp)
target_compile_options(kv_page_pool_test PRIVATE -UNDEBUG)
target_include_directories(kv_page_pool_test PRIVATE "${CMAKE_SOURCE_DIR}")
add_test(NAME kv_page_pool_test COMMAND kv_page_pool_test)

add_executable(kv_eviction_property_test tests/kv_eviction_property_test.cpp)
target_compile_options(kv_eviction_property_test PRIVATE -UNDEBUG)
target_include_directories(kv_eviction_property_test PRIVATE "${CMAKE_SOURCE_DIR}")
add_test(NAME kv_eviction_property_test COMMAND kv_eviction_property_test)

add_executable(kv_transition_test tests/kv_transition_test.cpp)
target_compile_options(kv_transition_test PRIVATE -UNDEBUG)
target_include_directories(kv_transition_test PRIVATE "${CMAKE_SOURCE_DIR}")
add_test(NAME kv_transition_test COMMAND kv_transition_test)

add_executable(pass_wait_test tests/runtime/pass_wait_test.cc)
target_compile_options(pass_wait_test PRIVATE -UNDEBUG)
target_include_directories(pass_wait_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(pass_wait_test PRIVATE Threads::Threads)
add_test(NAME pass_wait_test COMMAND pass_wait_test)

add_executable(paged_kv_coordinator_test tests/paged_kv_coordinator_test.cpp)
target_compile_options(paged_kv_coordinator_test PRIVATE -UNDEBUG)
target_include_directories(paged_kv_coordinator_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(paged_kv_coordinator_test PRIVATE Threads::Threads)
add_test(NAME paged_kv_coordinator_test COMMAND paged_kv_coordinator_test)

add_executable(plugin_batch_serve_test tests/plugin_batch_serve_test.cpp)
target_compile_options(plugin_batch_serve_test PRIVATE -UNDEBUG)
target_include_directories(plugin_batch_serve_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(plugin_batch_serve_test PRIVATE Threads::Threads)
add_test(NAME plugin_batch_serve_test COMMAND plugin_batch_serve_test)

add_executable(kv_spill_thermal_test tests/kv_spill_thermal_test.cpp)
target_compile_options(kv_spill_thermal_test PRIVATE -UNDEBUG)
target_link_libraries(kv_spill_thermal_test PRIVATE crucible_host Threads::Threads)
add_test(NAME kv_spill_thermal_test COMMAND kv_spill_thermal_test)

foreach(test_name fixed_read_test runtime_memory_policy_test)
  add_executable(${test_name} tests/${test_name}.cpp)
  target_compile_options(${test_name} PRIVATE -UNDEBUG)
  target_link_libraries(${test_name} PRIVATE Threads::Threads)
  add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

add_executable(kv_spill_store_test tests/kv_spill_store_test.cpp)
target_compile_options(kv_spill_store_test PRIVATE -UNDEBUG)
target_link_libraries(kv_spill_store_test PRIVATE Threads::Threads)
add_test(NAME kv_spill_store_test COMMAND kv_spill_store_test)
add_executable(kv_read_ahead_test tests/kv_read_ahead_test.cpp)
target_compile_options(kv_read_ahead_test PRIVATE -UNDEBUG)
target_link_libraries(kv_read_ahead_test PRIVATE Threads::Threads)
add_test(NAME kv_read_ahead_test COMMAND kv_read_ahead_test)

add_executable(state_siblings_test tests/state_siblings_test.cpp)
target_compile_options(state_siblings_test PRIVATE -UNDEBUG)
target_link_libraries(state_siblings_test PRIVATE Threads::Threads)
add_test(NAME state_siblings_test COMMAND state_siblings_test)

# CPU peer for the opt-in Rust scheduler test real_pool_rotation_and_spill.
add_executable(paged_rotation_engine EXCLUDE_FROM_ALL tests/paged_rotation_engine.cpp)
target_compile_options(paged_rotation_engine PRIVATE -UNDEBUG)
target_include_directories(paged_rotation_engine PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(paged_rotation_engine PRIVATE crucible_host Threads::Threads)
target_compile_definitions(paged_rotation_engine PRIVATE QWEN4_MODEL_TARGET=1)

add_executable(qwen4_unified_kv_test tests/qwen4_unified_kv_test.cpp)
target_compile_options(qwen4_unified_kv_test PRIVATE -O2 -UNDEBUG)
target_include_directories(qwen4_unified_kv_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(qwen4_unified_kv_test PRIVATE crucible_host Threads::Threads)
target_compile_definitions(qwen4_unified_kv_test PRIVATE QWEN4_MODEL_TARGET=1)
add_test(NAME qwen4_unified_kv_test COMMAND qwen4_unified_kv_test)

add_executable(qwen4_kv_lifecycle_test tests/qwen4_kv_lifecycle_test.cpp)
target_compile_options(qwen4_kv_lifecycle_test PRIVATE -O2 -UNDEBUG)
target_include_directories(qwen4_kv_lifecycle_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(qwen4_kv_lifecycle_test PRIVATE Threads::Threads)
target_compile_definitions(qwen4_kv_lifecycle_test PRIVATE QWEN4_MODEL_TARGET=1)
add_test(NAME qwen4_kv_lifecycle_test COMMAND qwen4_kv_lifecycle_test)

# ---------------------------------------------------------------------------
# 9. Crucible v0.45.2 Wave32 BF16 Huffman-in-LDS & gfx1151 Silicon Suite
# ---------------------------------------------------------------------------
add_executable(huffman_bf16_codec_test tests/huffman_bf16_codec_test.cpp)
target_include_directories(huffman_bf16_codec_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(huffman_bf16_codec_test PRIVATE Threads::Threads)
add_test(NAME huffman_bf16_codec_test COMMAND huffman_bf16_codec_test)

add_executable(stride_mall_v0452_test tests/stride_mall_v0452_test.cpp)
target_include_directories(stride_mall_v0452_test PRIVATE "${CMAKE_SOURCE_DIR}")
add_test(NAME stride_mall_v0452_test COMMAND stride_mall_v0452_test)

add_executable(peft_lora_test tests/peft_lora_test.cpp)
target_compile_options(peft_lora_test PRIVATE -O2 -UNDEBUG)
target_include_directories(peft_lora_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(peft_lora_test PRIVATE Threads::Threads)
add_test(NAME peft_lora_test COMMAND peft_lora_test)

add_executable(peft_lora_engine_integration_test tests/peft_lora_engine_integration_test.cpp)
target_compile_options(peft_lora_engine_integration_test PRIVATE -O2 -UNDEBUG)
target_include_directories(peft_lora_engine_integration_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(peft_lora_engine_integration_test PRIVATE Threads::Threads)
add_test(NAME peft_lora_engine_integration_test COMMAND peft_lora_engine_integration_test)

add_hip_tu(peft_lora_gpu_test_obj tests/peft_lora_gpu_test.hip PEFT_LORA_GPU_TEST_OBJ)
set(PEFT_LORA_GPU_TEST_BIN "${CMAKE_BINARY_DIR}/bin/peft_lora_gpu_test")
add_custom_command(
  OUTPUT "${PEFT_LORA_GPU_TEST_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${PEFT_LORA_GPU_TEST_OBJ}"
          "${LAYERS_TU_OBJ}"
          "${PREFILL_MOE_GEMM_F32_OBJ}"
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${PEFT_LORA_GPU_TEST_BIN}"
  DEPENDS peft_lora_gpu_test_obj crucible_layers_kernels crucible_prefill_moe_gemm_f32
          "${PEFT_LORA_GPU_TEST_OBJ}" "${LAYERS_TU_OBJ}" "${PREFILL_MOE_GEMM_F32_OBJ}"
  COMMENT "LINK ${PEFT_LORA_GPU_TEST_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(peft_lora_gpu_test DEPENDS "${PEFT_LORA_GPU_TEST_BIN}")

# TorchSpec v2 PR 3: C++20 TSV2/TSI2 tap segment writer host test and optional ROCm tap dumpers.
add_executable(tap_segment_writer_test tests/tap_segment_writer_test.cpp)
target_compile_options(tap_segment_writer_test PRIVATE -O2 -UNDEBUG)
target_include_directories(tap_segment_writer_test PRIVATE "${CMAKE_SOURCE_DIR}")
target_link_libraries(tap_segment_writer_test PRIVATE Threads::Threads)
add_test(NAME tap_segment_writer_test COMMAND tap_segment_writer_test)

set(QWEN4_TAP_DUMP_OBJ "${CMAKE_BINARY_DIR}/hip_objs/qwen4_tap_dump.hip.o")
set(QWEN4_TAP_DUMP_DEP "${CMAKE_BINARY_DIR}/hip_objs/qwen4_tap_dump.hip.o.d")
add_custom_command(
  OUTPUT "${QWEN4_TAP_DUMP_OBJ}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/hip_objs"
  COMMAND "${HIPCC}" -DQWEN4_MODEL_TARGET=1 ${HIP_EXTRA_FLAGS} -fPIC ${CRUCIBLE_PREFIX_MAP_FLAGS} -std=c++20
          --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH} -I${ROCM_PATH}/include
          -MMD -MP -MF "${QWEN4_TAP_DUMP_DEP}"
          -c "${CMAKE_SOURCE_DIR}/bench/qwen4_tap_dump.hip" -o "${QWEN4_TAP_DUMP_OBJ}"
  DEPFILE "${QWEN4_TAP_DUMP_DEP}"
  DEPENDS "${CMAKE_SOURCE_DIR}/bench/qwen4_tap_dump.hip" "${CMAKE_SOURCE_DIR}/bench/tap_dump_common.h"
          "${CMAKE_SOURCE_DIR}/engine/runtime/tap_segment_writer.h"
          "${CMAKE_SOURCE_DIR}/engine/engine.hip" "${CMAKE_SOURCE_DIR}/engine/runtime/prefill_engine.inc"
  COMMENT "HIP (${GPU_ARCH}) bench/qwen4_tap_dump.hip"
)
add_custom_target(qwen4_tap_dump_obj DEPENDS "${QWEN4_TAP_DUMP_OBJ}")
set_property(TARGET qwen4_tap_dump_obj PROPERTY EXCLUDE_FROM_ALL TRUE)

set(QWEN4_TAP_DUMP_BIN "${CMAKE_BINARY_DIR}/bin/qwen4_tap_dump")
add_custom_command(
  OUTPUT "${QWEN4_TAP_DUMP_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${QWEN4_TAP_DUMP_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${QWEN4_TAP_DUMP_BIN}"
  DEPENDS qwen4_tap_dump_obj "${QWEN4_TAP_DUMP_OBJ}" crucible_host crucible_constraint crucible_xgr_core
  COMMENT "LINK ${QWEN4_TAP_DUMP_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(qwen4_tap_dump DEPENDS "${QWEN4_TAP_DUMP_BIN}")
set_property(TARGET qwen4_tap_dump PROPERTY EXCLUDE_FROM_ALL TRUE)

add_hip_tu(dsv41_tap_dump_obj bench/dsv41_tap_dump.hip DSV41_TAP_DUMP_OBJ)
set(DSV41_TAP_DUMP_BIN "${CMAKE_BINARY_DIR}/bin/dsv41_tap_dump")
add_custom_command(
  OUTPUT "${DSV41_TAP_DUMP_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${DSV41_TAP_DUMP_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${DSV41_TAP_DUMP_BIN}"
  DEPENDS dsv41_tap_dump_obj crucible_host "${DSV41_TAP_DUMP_OBJ}"
  COMMENT "LINK ${DSV41_TAP_DUMP_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(dsv41_tap_dump DEPENDS "${DSV41_TAP_DUMP_BIN}")
set_property(TARGET dsv41_tap_dump PROPERTY EXCLUDE_FROM_ALL TRUE)

add_hip_tu(test_huffman_silicon_v0452_gpu_obj tests/test_huffman_silicon_v0452_gpu.hip TEST_HUFFMAN_SILICON_V0452_OBJ)
set(TEST_HUFFMAN_SILICON_V0452_BIN "${CMAKE_BINARY_DIR}/bin/test_huffman_silicon_v0452_gpu")
add_custom_command(
  OUTPUT "${TEST_HUFFMAN_SILICON_V0452_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_HUFFMAN_SILICON_V0452_OBJ}"
          ${CRUCIBLE_LINK_RPATH} -pthread
          -o "${TEST_HUFFMAN_SILICON_V0452_BIN}"
  DEPENDS test_huffman_silicon_v0452_gpu_obj "${TEST_HUFFMAN_SILICON_V0452_OBJ}"
  COMMENT "LINK ${TEST_HUFFMAN_SILICON_V0452_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_huffman_silicon_v0452_gpu DEPENDS "${TEST_HUFFMAN_SILICON_V0452_BIN}")

# v0.45.2 prefill sprint GPU parity binary (built offline, run on the GPU host in default and CRUCIBLE_EXACT=1).
add_hip_tu(test_deepseekv41_prefill_v0452_gpu_obj tests/deepseekv41/test_deepseekv41_prefill_v0452_gpu.hip TEST_DSV41_PREFILL_V0452_GPU_OBJ)
set(TEST_DEEPSEEKV41_PREFILL_V0452_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_prefill_v0452_gpu")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_PREFILL_V0452_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_PREFILL_V0452_GPU_OBJ}"
          "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_DEEPSEEKV41_PREFILL_V0452_GPU_BIN}"
  DEPENDS test_deepseekv41_prefill_v0452_gpu_obj crucible_deepseekv41_vision_kernels crucible_host
          "${TEST_DSV41_PREFILL_V0452_GPU_OBJ}" "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_PREFILL_V0452_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_prefill_v0452_gpu DEPENDS "${TEST_DEEPSEEKV41_PREFILL_V0452_GPU_BIN}")

# Expert projections with a fixed row count: bit parity with the scalar oracle (built offline, run on the GPU host).
add_hip_tu(test_deepseekv41_verify_rows_gpu_obj tests/deepseekv41/test_deepseekv41_verify_rows_gpu.hip TEST_DSV41_VERIFY_ROWS_GPU_OBJ)
set(TEST_DEEPSEEKV41_VERIFY_ROWS_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_verify_rows_gpu")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_VERIFY_ROWS_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_VERIFY_ROWS_GPU_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_DEEPSEEKV41_VERIFY_ROWS_GPU_BIN}"
  DEPENDS test_deepseekv41_verify_rows_gpu_obj crucible_host
          "${TEST_DSV41_VERIFY_ROWS_GPU_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_VERIFY_ROWS_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_verify_rows_gpu DEPENDS "${TEST_DEEPSEEKV41_VERIFY_ROWS_GPU_BIN}")

# Fused decode projections: bit parity with the separate launches (built offline, run on the GPU host).
add_hip_tu(test_deepseekv41_decode_fused_gpu_obj tests/deepseekv41/test_deepseekv41_decode_fused_gpu.hip TEST_DSV41_DECODE_FUSED_GPU_OBJ)
set(TEST_DEEPSEEKV41_DECODE_FUSED_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_decode_fused_gpu")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_DECODE_FUSED_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_DECODE_FUSED_GPU_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_DEEPSEEKV41_DECODE_FUSED_GPU_BIN}"
  DEPENDS test_deepseekv41_decode_fused_gpu_obj crucible_host
          "${TEST_DSV41_DECODE_FUSED_GPU_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_DECODE_FUSED_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_decode_fused_gpu DEPENDS "${TEST_DEEPSEEKV41_DECODE_FUSED_GPU_BIN}")

# Dense FP16 prefill and hyper-connection input kernels: bit parity with the oracle (built offline, run on the GPU host).
add_hip_tu(test_deepseekv41_prefill_dense_gpu_obj tests/deepseekv41/test_deepseekv41_prefill_dense_gpu.hip TEST_DSV41_PREFILL_DENSE_GPU_OBJ)
set(TEST_DEEPSEEKV41_PREFILL_DENSE_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_prefill_dense_gpu")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_PREFILL_DENSE_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_PREFILL_DENSE_GPU_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_DEEPSEEKV41_PREFILL_DENSE_GPU_BIN}"
  DEPENDS test_deepseekv41_prefill_dense_gpu_obj crucible_host
          "${TEST_DSV41_PREFILL_DENSE_GPU_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_PREFILL_DENSE_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_prefill_dense_gpu DEPENDS "${TEST_DEEPSEEKV41_PREFILL_DENSE_GPU_BIN}")

# Wide decode kernels: accuracy, batch invariance and output bounds (built offline, run on the GPU host).
add_hip_tu(test_deepseekv41_wide_decode_gpu_obj tests/deepseekv41/test_deepseekv41_wide_decode_gpu.hip TEST_DSV41_WIDE_DECODE_GPU_OBJ)
set(TEST_DEEPSEEKV41_WIDE_DECODE_GPU_BIN "${CMAKE_BINARY_DIR}/bin/test_deepseekv41_wide_decode_gpu")
add_custom_command(
  OUTPUT "${TEST_DEEPSEEKV41_WIDE_DECODE_GPU_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${TEST_DSV41_WIDE_DECODE_GPU_OBJ}"
          "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
          -Wl,--start-group
          "$<TARGET_FILE:crucible_host>"
          -Wl,--end-group
          ${CRUCIBLE_LINK_RPATH} -ldl -pthread
          -o "${TEST_DEEPSEEKV41_WIDE_DECODE_GPU_BIN}"
  DEPENDS test_deepseekv41_wide_decode_gpu_obj crucible_deepseekv41_vision_kernels crucible_host
          "${TEST_DSV41_WIDE_DECODE_GPU_OBJ}" "${DEEPSEEKV41_VISION_KERNELS_OBJ}"
  COMMENT "LINK ${TEST_DEEPSEEKV41_WIDE_DECODE_GPU_BIN}"
  COMMAND_EXPAND_LISTS
)
add_custom_target(test_deepseekv41_wide_decode_gpu DEPENDS "${TEST_DEEPSEEKV41_WIDE_DECODE_GPU_BIN}")

include(tools/cmake/hy4flash_w1.cmake)
include(tools/cmake/hy4flash_w2.cmake)

# The host inspector and the GPU backend define the same two factories. Link
# the HIP implementation here and keep the host implementation in the CPU test.
set(CRUCIBLE_PLUGIN_HY4FLASH_SO "${CMAKE_BINARY_DIR}/lib/libcrucible_hy4flash.so")
set(HY4FLASH_PLUGIN_OBJS
    $<TARGET_OBJECTS:crucible_plugin_v1_hy4flash_obj> $<TARGET_OBJECTS:crucible_c_api>
    "${HY4FLASH_KERNELS_TU_OBJ}" ${HY4FLASH_W2_OBJS} "${HEAD_SCREEN_TU_OBJ}")
add_custom_command(
  OUTPUT "${CRUCIBLE_PLUGIN_HY4FLASH_SO}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
  COMMAND "${HIPCC}" -shared -fPIC --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          ${HY4FLASH_PLUGIN_OBJS}
          -Wl,--start-group "$<TARGET_FILE:crucible_host>" "$<TARGET_FILE:crucible_constraint>"
          "$<TARGET_FILE:crucible_xgr_core>" -Wl,--end-group
          "-Wl,--version-script=${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
          -Wl,--no-undefined -fno-rtlib-add-rpath -pthread -o "${CRUCIBLE_PLUGIN_HY4FLASH_SO}"
  DEPENDS crucible_plugin_v1_hy4flash_obj crucible_c_api hy4flash_kernels_tu_obj hy4flash_w2_objects
          crucible_head_screen crucible_host crucible_constraint crucible_xgr_core
          ${HY4FLASH_PLUGIN_OBJS} "${CMAKE_SOURCE_DIR}/engine/ffi/plugin_v1.map"
  COMMENT "LINK ${CRUCIBLE_PLUGIN_HY4FLASH_SO} (crucible_plugin_v1 family=hy4flash)"
  COMMAND_EXPAND_LISTS VERBATIM
)
add_custom_target(crucible_plugin_hy4flash DEPENDS "${CRUCIBLE_PLUGIN_HY4FLASH_SO}")

# Keep the plugin out of the test's link line so that only the public ABI is visible.
set(HY4FLASH_E2E_BIN "${CMAKE_BINARY_DIR}/bin/test_hy4flash_e2e_gpu")
add_hip_tu_in(test_hy4flash_e2e_gpu_obj tests/hy4flash/test_hy4flash_e2e_gpu.hip
              HY4FLASH_E2E_OBJ "${HY4FLASH_HIP_DIR}" "" -UNDEBUG -ffp-contract=off)
add_custom_command(OUTPUT "${HY4FLASH_E2E_BIN}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/bin"
  COMMAND "${HIPCC}" --offload-arch=${GPU_ARCH} --rocm-path=${ROCM_PATH}
          "${HY4FLASH_E2E_OBJ}" ${CRUCIBLE_LINK_RPATH} -ldl -pthread -o "${HY4FLASH_E2E_BIN}"
  DEPENDS test_hy4flash_e2e_gpu_obj "${HY4FLASH_E2E_OBJ}" VERBATIM)
add_custom_target(test_hy4flash_e2e_gpu DEPENDS "${HY4FLASH_E2E_BIN}" crucible_plugin_hy4flash)
