cmake_minimum_required(VERSION 3.25)
project(gemma4_native VERSION 1.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(WIN32)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
  set(G4_CXX_WARN_FLAGS /W3)
  set(G4_HIP_WARN_FLAGS)
else()
  set(G4_CXX_WARN_FLAGS -Wall -Wextra -Wpedantic)
  set(G4_HIP_WARN_FLAGS -Wall -Wextra)
endif()
option(G4_ENABLE_HIP "Build the native ROCm backend" ON)
option(G4_ENABLE_GFX1100_LOCAL_PV "Assemble embedded gfx1100 local PV/QK HSACOs when targeting gfx1100" ON)
option(G4_ENABLE_GEMMA4_26B "Build Gemma 4 26B-A4B MoE engine" ON)
option(G4_ENABLE_GEMMA4_31B "Build Gemma 4 31B Dense + MTP engine" ON)
option(G4_ENABLE_QWEN4_35B "Build Qwen4 35B-A3B MoE engine" ON)
option(G4_SANITIZE "Enable CPU address and undefined behavior sanitizers" OFF)
option(G4_BUILD_EXPERIMENTS "Build isolated post-freeze kernel experiments" OFF)
if(NOT G4_ENABLE_GEMMA4_26B AND NOT G4_ENABLE_GEMMA4_31B AND NOT G4_ENABLE_QWEN4_35B)
  message(FATAL_ERROR "At least one of G4_ENABLE_GEMMA4_26B, G4_ENABLE_GEMMA4_31B, or G4_ENABLE_QWEN4_35B must be ON")
endif()
message(STATUS "Configuring model engines: Gemma4-26B=${G4_ENABLE_GEMMA4_26B}, Gemma4-31B=${G4_ENABLE_GEMMA4_31B}, Qwen4-35B=${G4_ENABLE_QWEN4_35B}")
set(G4_MODEL "" CACHE FILEPATH "Optional local GGUF for integration tests")
set(G4_MODEL_31B "" CACHE FILEPATH "Optional local Gemma 4 31B GGUF for integration tests")
set(G4_MODEL_QWEN4 "" CACHE FILEPATH "Optional local Qwen4 35B-A3B GGUF for integration tests")
set(G4_LORA_QWEN4 "" CACHE FILEPATH "Optional local Qwen4 multilingual fix GGUF adapter for GPU tests")
set(G4_MTP_MODEL "" CACHE FILEPATH "Optional local Gemma 4 31B MTP GGUF for integration tests")
set(G4_MTP_MODEL_26B "" CACHE FILEPATH "Optional local Gemma 4 26B-A4B MTP GGUF for integration tests")
set(G4_GGML_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp checkout for optional upstream HIP operators")
set(G4_GGML_BUILD_DIR "" CACHE PATH "Built llama.cpp directory for optional upstream HIP operators")
include(CTest)
find_package(Threads REQUIRED)

if(G4_ENABLE_HIP)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

add_library(g4_core src/gguf.cpp src/lora.cpp src/scheduler.cpp src/memory.cpp src/model_registry.cpp src/gpu_select.cpp)
target_include_directories(g4_core PUBLIC include)
target_compile_options(g4_core PRIVATE ${G4_CXX_WARN_FLAGS})
if(G4_SANITIZE)
  target_compile_options(g4_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(g4_core PUBLIC -fsanitize=address,undefined)
endif()
add_executable(g4_inspect src/inspect_main.cpp)
target_link_libraries(g4_inspect PRIVATE g4_core)
if(G4_ENABLE_QWEN4_35B)
  target_sources(g4_core PRIVATE src/models/qwen4_35b/qwen4_35b_inspect.cpp)
  target_compile_definitions(g4_inspect PRIVATE G4_INSPECT_QWEN4=1)
endif()
add_library(g4_tokenizer src/tokenizer.cpp)
target_link_libraries(g4_tokenizer PUBLIC g4_core)
target_compile_options(g4_tokenizer PRIVATE ${G4_CXX_WARN_FLAGS})
add_library(g4_image src/image.cpp)
target_include_directories(g4_image PUBLIC include PRIVATE third_party/stb)
target_link_libraries(g4_image PRIVATE Threads::Threads)
target_compile_options(g4_image PRIVATE ${G4_CXX_WARN_FLAGS})
add_library(g4_chat src/json.cpp src/chat.cpp)
target_link_libraries(g4_chat PUBLIC g4_tokenizer g4_image)
target_compile_options(g4_chat PRIVATE ${G4_CXX_WARN_FLAGS})
if(G4_ENABLE_GEMMA4_26B OR G4_ENABLE_QWEN4_35B)
  add_library(g4_cpu_moe src/cpu_moe_q4.cpp)
  target_include_directories(g4_cpu_moe PUBLIC include)
  target_link_libraries(g4_cpu_moe PRIVATE Threads::Threads)
  target_compile_options(g4_cpu_moe PRIVATE ${G4_CXX_WARN_FLAGS})
endif()

if(BUILD_TESTING)
  foreach(test gguf gguf_split scheduler memory model_registry gpu_select)
    add_executable(${test}_test tests/${test}_test.cpp)
    target_link_libraries(${test}_test PRIVATE g4_core)
    add_test(NAME ${test} COMMAND ${test}_test)
  endforeach()
  add_executable(qwen4_tokenizer_chat_test tests/qwen4_tokenizer_chat_test.cpp)
  target_link_libraries(qwen4_tokenizer_chat_test PRIVATE g4_chat)
  if(G4_MODEL_QWEN4)
    add_test(NAME qwen4_tokenizer_chat COMMAND qwen4_tokenizer_chat_test "${G4_MODEL_QWEN4}")
  else()
    add_test(NAME qwen4_tokenizer_chat COMMAND qwen4_tokenizer_chat_test)
  endif()
  set_tests_properties(qwen4_tokenizer_chat PROPERTIES SKIP_RETURN_CODE 77)
  if(G4_ENABLE_GEMMA4_26B)
    add_executable(cpu_moe_test tests/cpu_moe_test.cpp)
    target_link_libraries(cpu_moe_test PRIVATE g4_cpu_moe)
    add_test(NAME cpu_moe COMMAND cpu_moe_test)
  endif()
  if(G4_MODEL)
    add_test(NAME local_gguf COMMAND gguf_test "${G4_MODEL}")
    add_test(NAME local_memory COMMAND memory_test "${G4_MODEL}")
    add_executable(tokenizer_test tests/tokenizer_test.cpp)
    target_link_libraries(tokenizer_test PRIVATE g4_tokenizer)
    add_test(NAME local_tokenizer COMMAND tokenizer_test "${G4_MODEL}")
  endif()
  set_tests_properties(memory PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(G4_ENABLE_HIP)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES gfx1100 CACHE STRING "HIP target architectures (e.g. gfx1100, gfx1201, or gfx1100;gfx1201)" FORCE)
  endif()
  message(STATUS "Configuring HIP target architectures: ${CMAKE_HIP_ARCHITECTURES}")
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  find_package(hip CONFIG REQUIRED)
  find_package(rocblas CONFIG REQUIRED)
  if(WIN32)
    set(_g4_win_rocm_root "${CMAKE_HIP_COMPILER_ROCM_ROOT}")
    if(NOT _g4_win_rocm_root AND DEFINED ENV{HIP_PATH})
      file(TO_CMAKE_PATH "$ENV{HIP_PATH}" _g4_win_rocm_root)
    elseif(NOT _g4_win_rocm_root AND DEFINED ENV{ROCM_PATH})
      file(TO_CMAKE_PATH "$ENV{ROCM_PATH}" _g4_win_rocm_root)
    endif()
    if(_g4_win_rocm_root AND NOT CMAKE_HIP_FLAGS MATCHES "--rocm-device-lib-path")
      foreach(_g4_bitcode_candidate
          "${_g4_win_rocm_root}/lib/llvm/amdgcn/bitcode"
          "${_g4_win_rocm_root}/amdgcn/bitcode"
          "${_g4_win_rocm_root}/llvm/amdgcn/bitcode")
        if(EXISTS "${_g4_bitcode_candidate}/ocml.bc")
          string(APPEND CMAKE_HIP_FLAGS " --rocm-device-lib-path=\"${_g4_bitcode_candidate}\"")
          break()
        endif()
      endforeach()
    endif()
    target_compile_definitions(g4_core PRIVATE G4_HAS_HIP=1)
    target_link_libraries(g4_core PRIVATE hip::host)
  endif()
  if(WIN32 AND NOT G4_HIPBLASLT)
    find_package(hipblaslt CONFIG QUIET)
    if(TARGET roc::hipblaslt)
      set(G4_HIPBLASLT roc::hipblaslt)
    endif()
  endif()
  if(NOT G4_HIPBLASLT)
    find_library(G4_HIPBLASLT NAMES hipblaslt libhipblaslt REQUIRED HINTS
      "${CMAKE_HIP_COMPILER_ROCM_ROOT}/lib"
      "${CMAKE_HIP_COMPILER_ROCM_ROOT}/lib64"
      "$ENV{ROCM_PATH}/lib"
      "$ENV{ROCM_HOME}/lib"
      "$ENV{HIP_PATH}/lib"
      "/opt/rocm/lib")
  endif()
  if(NOT WIN32)
    list(APPEND CMAKE_BUILD_RPATH "$ORIGIN" "${CMAKE_CURRENT_BINARY_DIR}")
    if(CMAKE_HIP_COMPILER_ROCM_ROOT)
      list(APPEND CMAKE_BUILD_RPATH "${CMAKE_HIP_COMPILER_ROCM_ROOT}/lib")
    endif()
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  add_library(g4_prefill_gpu src/prefill_kernels.hip)
  target_include_directories(g4_prefill_gpu PUBLIC include)
  target_link_libraries(g4_prefill_gpu PUBLIC hip::host)
  target_compile_options(g4_prefill_gpu PRIVATE ${G4_HIP_WARN_FLAGS})

  if(G4_ENABLE_GEMMA4_26B)
    add_library(g4_gpu src/kernels.hip src/fast_linear.hip)
    target_include_directories(g4_gpu PUBLIC include)
    target_link_libraries(g4_gpu PUBLIC hip::host)
    target_compile_options(g4_gpu PRIVATE ${G4_HIP_WARN_FLAGS})
    add_library(g4_batch_gpu src/batch_kernels.hip)
    target_include_directories(g4_batch_gpu PUBLIC include)
    target_link_libraries(g4_batch_gpu PUBLIC g4_gpu)
    target_compile_options(g4_batch_gpu PRIVATE ${G4_HIP_WARN_FLAGS})
    target_link_libraries(g4_prefill_gpu PUBLIC g4_batch_gpu)
    add_library(g4_blas src/blas.cpp src/dequant.hip src/blas_attention.cpp src/blas_attention.hip src/blas_local_attention.hip)
    # Only assemble and embed the gfx1100-specific local PV/QK HSACOs when gfx1100 is among
    # CMAKE_HIP_ARCHITECTURES. In multi-arch builds, runtime dispatch restricts execution to gfx1100.
    set(G4_TARGETS_GFX1100 OFF)
    foreach(_g4_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
      string(REGEX REPLACE ":.*$" "" _g4_arch_base "${_g4_arch}")
      if(_g4_arch_base STREQUAL "gfx1100")
        set(G4_TARGETS_GFX1100 ON)
      endif()
    endforeach()
    if(G4_TARGETS_GFX1100 AND G4_ENABLE_GFX1100_LOCAL_PV)
      get_filename_component(G4_LLVM_BIN "${CMAKE_HIP_COMPILER}" DIRECTORY)
      find_program(G4_AMDGPU_LINKER NAMES ld.lld ld.lld.exe HINTS
        "${G4_LLVM_BIN}"
        "${CMAKE_HIP_COMPILER_ROCM_ROOT}/llvm/bin"
        "${CMAKE_HIP_COMPILER_ROCM_ROOT}/lib/llvm/bin"
        "$ENV{HIP_PATH}/bin"
        "$ENV{HIP_PATH}/llvm/bin"
        "$ENV{HIP_PATH}/lib/llvm/bin"
        "$ENV{ROCM_PATH}/llvm/bin"
        "$ENV{ROCM_PATH}/lib/llvm/bin"
        "$ENV{ROCM_PATH}/bin"
        "/opt/rocm/llvm/bin"
        "/opt/rocm/lib/llvm/bin"
        REQUIRED)
      set(G4_LOCAL_PV_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/blas_local_pv")
      set(G4_LOCAL_PV_BUILD "${CMAKE_CURRENT_BINARY_DIR}/local_pv")
      add_custom_command(
        OUTPUT "${G4_LOCAL_PV_BUILD}/local_pv_image.hpp"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${G4_LOCAL_PV_BUILD}"
        COMMAND "${Python3_EXECUTABLE}" "${G4_LOCAL_PV_SOURCE}/specialize.py" "${G4_LOCAL_PV_BUILD}/pv.s"
        COMMAND "${CMAKE_HIP_COMPILER}" -target amdgcn-amd-amdhsa -mcpu=gfx1100
                -c "${G4_LOCAL_PV_BUILD}/pv.s" -o "${G4_LOCAL_PV_BUILD}/pv.o"
        COMMAND "${G4_AMDGPU_LINKER}" -shared "${G4_LOCAL_PV_BUILD}/pv.o" -o "${G4_LOCAL_PV_BUILD}/pv.hsaco"
        COMMAND "${Python3_EXECUTABLE}" "${G4_LOCAL_PV_SOURCE}/embed.py"
                "${G4_LOCAL_PV_BUILD}/pv.hsaco" "${G4_LOCAL_PV_BUILD}/local_pv_image.hpp"
        DEPENDS "${G4_LOCAL_PV_SOURCE}/kernel8_batched_gmem.s" "${G4_LOCAL_PV_SOURCE}/specialize.py" "${G4_LOCAL_PV_SOURCE}/embed.py"
        VERBATIM)
      add_custom_command(
        OUTPUT "${G4_LOCAL_PV_BUILD}/local_qk_image.hpp"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${G4_LOCAL_PV_BUILD}"
        COMMAND "${Python3_EXECUTABLE}" "${G4_LOCAL_PV_SOURCE}/specialize_qk.py" "${G4_LOCAL_PV_BUILD}/qk.s"
        COMMAND "${CMAKE_HIP_COMPILER}" -target amdgcn-amd-amdhsa -mcpu=gfx1100
                -c "${G4_LOCAL_PV_BUILD}/qk.s" -o "${G4_LOCAL_PV_BUILD}/qk.o"
        COMMAND "${G4_AMDGPU_LINKER}" -shared "${G4_LOCAL_PV_BUILD}/qk.o" -o "${G4_LOCAL_PV_BUILD}/qk.hsaco"
        COMMAND "${Python3_EXECUTABLE}" "${G4_LOCAL_PV_SOURCE}/embed.py"
                "${G4_LOCAL_PV_BUILD}/qk.hsaco" "${G4_LOCAL_PV_BUILD}/local_qk_image.hpp" local_qk_image
        DEPENDS "${G4_LOCAL_PV_SOURCE}/kernel8_batched_gmem.s" "${G4_LOCAL_PV_SOURCE}/specialize_qk.py" "${G4_LOCAL_PV_SOURCE}/embed.py"
        VERBATIM)
      target_sources(g4_blas PRIVATE "${G4_LOCAL_PV_BUILD}/local_pv_image.hpp" "${G4_LOCAL_PV_BUILD}/local_qk_image.hpp")
      target_include_directories(g4_blas PRIVATE "${G4_LOCAL_PV_BUILD}")
      target_compile_definitions(g4_blas PRIVATE G4_HAS_GFX1100_LOCAL_PV=1)
    endif()
    target_include_directories(g4_blas PUBLIC include)
    target_link_libraries(g4_blas PUBLIC hip::host roc::rocblas ${G4_HIPBLASLT})
    target_compile_options(g4_blas PRIVATE ${G4_HIP_WARN_FLAGS})
    add_executable(g4_blas_bench tools/blas_bench.cpp)
    target_link_libraries(g4_blas_bench PRIVATE g4_blas g4_gpu)
    add_executable(g4_kernel_bench tools/kernel_bench.hip)
    target_link_libraries(g4_kernel_bench PRIVATE g4_gpu)
  endif()

  set(G4_FAST_MISC_SOURCES src/fast_misc.hip src/decode_control.hip)
  if(G4_ENABLE_GEMMA4_26B)
    list(APPEND G4_FAST_MISC_SOURCES
      src/fast_attention.hip
      src/prefill_wmma.hip
      src/decode_qkv.hip
      src/decode_gqa.hip
      src/decode_wmma.hip
      src/kv_quant.hip)
  endif()
  add_library(g4_fast_misc ${G4_FAST_MISC_SOURCES})
  target_include_directories(g4_fast_misc PUBLIC include)
  target_link_libraries(g4_fast_misc PUBLIC hip::host)

  if(G4_ENABLE_QWEN4_35B)
    add_library(g4_quant STATIC
      src/quant/lut_tables.hip
      src/quant/dequant_fp16.hip
      src/quant/gemv_decode.hip
      src/quant/gemv_f16_dense.hip
      src/quant/gemv_f16_moe.hip
      src/quant/lora.hip
      src/quant/quant_blas.cpp)
    target_include_directories(g4_quant PUBLIC include)
    target_link_libraries(g4_quant PUBLIC hip::host ${G4_HIPBLASLT} g4_core)
    target_compile_options(g4_quant PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${G4_CXX_WARN_FLAGS}>
      $<$<COMPILE_LANGUAGE:HIP>:${G4_HIP_WARN_FLAGS}>)
  endif()

  set(G4_MODEL_SOURCES src/model.cpp)
  if(G4_ENABLE_GEMMA4_26B)
    list(APPEND G4_MODEL_SOURCES
      src/reference_fp16.hip
      src/models/gemma4_26b/gemma4_26b_verify_linear.hip
      src/models/gemma4_26b/gemma4_26b_verify_attn.hip
      src/models/gemma4_26b/gemma4_26b_mtp.cpp)
  endif()
  if(G4_ENABLE_GEMMA4_31B)
    list(APPEND G4_MODEL_SOURCES
      src/models/gemma4_31b/gemma4_31b_kernels.hip
      src/models/gemma4_31b/gemma4_31b_attn.hip
      src/models/gemma4_31b/gemma4_31b_wmma.hip
      src/models/gemma4_31b/gemma4_31b_blas.cpp
      src/models/gemma4_31b/gemma4_31b_model.cpp
      src/models/gemma4_31b/gemma4_31b_mtp.cpp)
  endif()
  if(G4_ENABLE_QWEN4_35B)
    list(APPEND G4_MODEL_SOURCES
      src/models/qwen4_35b/qwen4_35b_hc_ple.hip
      src/models/qwen4_35b/qwen4_35b_gdn.hip
      src/models/qwen4_35b/qwen4_35b_moe.hip
      src/models/qwen4_35b/qwen4_35b_attn.hip
      src/models/qwen4_35b/qwen4_35b_kv_transform.hip
      src/models/qwen4_35b/qwen4_35b_model.cpp
      src/models/qwen4_35b/qwen4_dflash2.hip
      src/models/qwen4_35b/qwen4_dflash2.cpp)
  endif()
  add_library(g4_model ${G4_MODEL_SOURCES})
  target_link_libraries(g4_model PUBLIC g4_core g4_prefill_gpu g4_fast_misc hip::host)
  if(G4_ENABLE_GEMMA4_26B)
    target_compile_definitions(g4_model PUBLIC G4_HAS_GEMMA4_26B=1)
    target_link_libraries(g4_model PUBLIC g4_gpu g4_batch_gpu g4_blas g4_cpu_moe)
  endif()
  if(G4_ENABLE_GEMMA4_31B)
    target_compile_definitions(g4_model PUBLIC G4_HAS_GEMMA4_31B=1)
    target_link_libraries(g4_model PUBLIC ${G4_HIPBLASLT})
  endif()
  if(G4_ENABLE_QWEN4_35B)
    target_compile_definitions(g4_model PUBLIC G4_HAS_QWEN4_35B=1)
    target_link_libraries(g4_model PUBLIC g4_quant g4_cpu_moe ${G4_HIPBLASLT} Threads::Threads)
  endif()
  if(G4_ENABLE_GEMMA4_26B AND G4_GGML_SOURCE_DIR AND G4_GGML_BUILD_DIR)
    execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY "${G4_GGML_SOURCE_DIR}"
      OUTPUT_VARIABLE G4_GGML_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE G4_GGML_REVISION_STATUS)
    if(NOT G4_GGML_REVISION_STATUS EQUAL 0 OR
       NOT G4_GGML_REVISION STREQUAL "054a1babf3f57074b0f63f415fc34bdf13435a64")
      message(FATAL_ERROR "The ggml prefill adapter requires the pinned upstream revision")
    endif()
    add_library(g4_ggml_prefill src/ggml_prefill.hip)
    target_include_directories(g4_ggml_prefill PRIVATE
      "${G4_GGML_SOURCE_DIR}/ggml/include" "${G4_GGML_SOURCE_DIR}/ggml/src")
    target_include_directories(g4_ggml_prefill PUBLIC include)
    target_compile_definitions(g4_ggml_prefill PRIVATE GGML_USE_HIP GGML_HIP_GRAPHS)
    target_link_libraries(g4_ggml_prefill PUBLIC hip::host
      "${G4_GGML_BUILD_DIR}/bin/libggml-hip.so" "${G4_GGML_BUILD_DIR}/bin/libggml-base.so")
    target_link_libraries(g4_model PUBLIC g4_ggml_prefill)
    target_compile_definitions(g4_model PRIVATE G4_HAS_GGML_PREFILL)
    if(BUILD_TESTING)
      add_executable(prefill_chunk_model_test tests/prefill_chunk_model_test.cpp)
      target_link_libraries(prefill_chunk_model_test PRIVATE g4_model g4_tokenizer)
      if(G4_MODEL)
        add_test(NAME local_prefill_chunk_contract COMMAND prefill_chunk_model_test "${G4_MODEL}")
      endif()
    endif()
  endif()
  add_library(g4_vision src/vision.cpp src/vision_kernels.hip)
  target_include_directories(g4_vision PUBLIC include)
  target_link_libraries(g4_vision PUBLIC g4_core hip::host roc::rocblas ${G4_HIPBLASLT})
  target_compile_options(g4_vision PRIVATE ${G4_HIP_WARN_FLAGS})
  target_compile_options(g4_model PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${G4_CXX_WARN_FLAGS}>
    $<$<COMPILE_LANGUAGE:HIP>:${G4_HIP_WARN_FLAGS}>)
  execute_process(COMMAND git rev-parse --verify HEAD WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE G4_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(NOT G4_COMMIT)
    set(G4_COMMIT "UNCOMMITTED")
  endif()
  add_library(failnot_engine SHARED
    src/infer_main.cpp
    src/server_main.cpp
    tools/engine_bench.cpp)
  target_include_directories(failnot_engine PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_compile_definitions(failnot_engine PRIVATE
    G4_ENGINE_BUILDING_DLL=1
    G4_ENGINE_COMMIT="${G4_COMMIT}")
  target_link_libraries(failnot_engine PRIVATE g4_model g4_chat g4_vision Threads::Threads)
  if(WIN32)
    target_link_libraries(failnot_engine PRIVATE ws2_32)
    set_target_properties(failnot_engine PROPERTIES PREFIX "")
  else()
    set_target_properties(failnot_engine PROPERTIES
      INSTALL_RPATH "$ORIGIN;$ORIGIN/rocm_sysdeps/lib")
    if((CMAKE_BUILD_WITH_INSTALL_RPATH OR CMAKE_EXE_LINKER_FLAGS MATCHES "--disable-new-dtags")
       AND NOT CMAKE_SHARED_LINKER_FLAGS MATCHES "--disable-new-dtags")
      target_link_options(failnot_engine PRIVATE "-Wl,--disable-new-dtags")
    endif()
  endif()
  add_executable(g4_infer src/launch_infer_main.cpp)
  target_include_directories(g4_infer PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(g4_infer PRIVATE failnot_engine)
  add_executable(failnot-server src/launch_server_main.cpp)
  target_include_directories(failnot-server PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(failnot-server PRIVATE failnot_engine)
  add_executable(g4_engine_bench tools/launch_engine_bench.cpp)
  target_include_directories(g4_engine_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(g4_engine_bench PRIVATE failnot_engine)
  add_executable(g4_sprint_probe tools/sprint_probe.cpp)
  target_link_libraries(g4_sprint_probe PRIVATE g4_model)
  add_executable(g4_precision_probe EXCLUDE_FROM_ALL tools/precision_failnot_probe.cpp)
  target_link_libraries(g4_precision_probe PRIVATE g4_model g4_tokenizer)
  if(G4_ENABLE_QWEN4_35B AND NOT WIN32)
    add_executable(precision_qwen4_probe tools/precision_qwen4_probe.cpp)
    target_include_directories(precision_qwen4_probe PRIVATE src/models/qwen4_35b)
    target_link_libraries(precision_qwen4_probe PRIVATE g4_model g4_tokenizer g4_chat Threads::Threads)
    target_compile_options(precision_qwen4_probe PRIVATE ${G4_CXX_WARN_FLAGS})
  endif()
  add_executable(g4_device_probe tools/device_probe.hip)
  target_include_directories(g4_device_probe PRIVATE include)
  target_link_libraries(g4_device_probe PRIVATE hip::host)
  if(G4_BUILD_EXPERIMENTS AND G4_ENABLE_GEMMA4_26B)
    add_library(g4_q4_i8x3 src/q4_i8x3.hip)
    target_include_directories(g4_q4_i8x3 PUBLIC include)
    target_link_libraries(g4_q4_i8x3 PUBLIC hip::host)
  endif()
  if(BUILD_TESTING)
    add_executable(chat_tool_test tests/chat_tool_test.cpp)
    target_link_libraries(chat_tool_test PRIVATE g4_chat g4_model)
    add_test(NAME chat_tool COMMAND chat_tool_test)
    add_executable(vision_test tests/vision_test.cpp)
    target_link_libraries(vision_test PRIVATE g4_vision g4_image Threads::Threads)
    add_test(NAME vision COMMAND vision_test)
    add_executable(mailbox_test tests/mailbox_test.hip)
    target_link_libraries(mailbox_test PRIVATE hip::host Threads::Threads)
    add_test(NAME mailbox COMMAND mailbox_test)
    add_executable(model_batch_test tests/model_batch_test.cpp)
    target_link_libraries(model_batch_test PRIVATE g4_model g4_tokenizer)
    add_executable(model_graph_test tests/model_graph_test.cpp)
    target_link_libraries(model_graph_test PRIVATE g4_model)
    if(G4_MODEL)
      add_test(NAME local_chat_tool COMMAND chat_tool_test "${G4_MODEL}")
      add_test(NAME local_server_prefix_cache COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/server_prefix_cache_test.py" "$<TARGET_FILE:failnot-server>" "${G4_MODEL}")
      add_test(NAME local_model_batch_contract COMMAND model_batch_test "${G4_MODEL}")
      add_test(NAME local_model_graph_contract COMMAND model_graph_test "${G4_MODEL}")
      add_test(NAME local_fp16_cache COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_cache_test.py" "$<TARGET_FILE:g4_infer>" "${G4_MODEL}")
    endif()

    if(G4_ENABLE_GEMMA4_26B)
      add_executable(blas_local_attention_test tests/blas_local_attention_test.hip)
      target_link_libraries(blas_local_attention_test PRIVATE g4_blas g4_fast_misc g4_prefill_gpu)
      add_test(NAME blas_local_attention COMMAND blas_local_attention_test --gpu-test)
      add_executable(blas_attention_test tests/blas_attention_test.hip)
      target_link_libraries(blas_attention_test PRIVATE g4_blas g4_fast_misc g4_prefill_gpu)
      add_test(NAME blas_attention_host COMMAND blas_attention_test --host-only)
      add_test(NAME blas_attention COMMAND blas_attention_test --gpu-test)
      add_executable(fast_linear_test tests/fast_linear_test.hip)
      target_link_libraries(fast_linear_test PRIVATE g4_batch_gpu g4_fast_misc)
      add_test(NAME fast_linear COMMAND fast_linear_test)
      add_executable(fast_misc_test tests/fast_misc_test.hip)
      target_link_libraries(fast_misc_test PRIVATE g4_fast_misc g4_batch_gpu)
      add_test(NAME fast_misc COMMAND fast_misc_test)
      add_executable(fast_attention_test tests/fast_attention_test.hip)
      target_link_libraries(fast_attention_test PRIVATE g4_fast_misc)
      add_test(NAME fast_attention COMMAND fast_attention_test)
      add_executable(decode_qkv_test tests/decode_qkv_test.hip)
      target_link_libraries(decode_qkv_test PRIVATE g4_fast_misc g4_batch_gpu)
      add_test(NAME decode_qkv_host COMMAND decode_qkv_test --host-only)
      add_executable(decode_wmma_test tests/decode_wmma_test.hip)
      target_link_libraries(decode_wmma_test PRIVATE g4_fast_misc g4_batch_gpu)
      add_test(NAME decode_wmma COMMAND decode_wmma_test --run-gpu)
      add_executable(decode_gqa_test tests/decode_gqa_test.hip)
      target_link_libraries(decode_gqa_test PRIVATE g4_fast_misc)
      add_test(NAME decode_gqa COMMAND decode_gqa_test --run-gpu)
      add_executable(kv_quant_test tests/kv_quant_test.hip)
      target_link_libraries(kv_quant_test PRIVATE g4_blas g4_fast_misc)
      add_test(NAME kv_quant COMMAND kv_quant_test)
      add_executable(paged_kv_test tests/paged_kv_test.hip)
      target_link_libraries(paged_kv_test PRIVATE g4_blas g4_fast_misc g4_model)
      add_test(NAME paged_kv COMMAND paged_kv_test)
      add_executable(mm_mask_test tests/mm_mask_test.hip)
      target_link_libraries(mm_mask_test PRIVATE g4_blas g4_prefill_gpu g4_fast_misc g4_model)
      add_test(NAME mm_mask COMMAND mm_mask_test)
      add_executable(elastic_vmm_test tests/elastic_vmm_test.cpp)
      target_link_libraries(elastic_vmm_test PRIVATE g4_model g4_tokenizer)
      if(G4_BUILD_EXPERIMENTS)
        add_library(g4_decode_attention_wmma src/decode_attention_wmma.hip)
        target_include_directories(g4_decode_attention_wmma PUBLIC include)
        target_link_libraries(g4_decode_attention_wmma PUBLIC g4_fast_misc hip::host)
      endif()
      add_executable(kernels_test tests/kernels_test.hip)
      target_link_libraries(kernels_test PRIVATE g4_gpu)
      add_test(NAME kernels COMMAND kernels_test)
      add_executable(batch_kernels_test tests/batch_kernels_test.hip)
      target_link_libraries(batch_kernels_test PRIVATE g4_batch_gpu)
      add_test(NAME batch_kernels COMMAND batch_kernels_test)
      add_executable(prefill_kernels_test tests/prefill_kernels_test.hip)
      target_link_libraries(prefill_kernels_test PRIVATE g4_prefill_gpu)
      add_test(NAME prefill_kernels COMMAND prefill_kernels_test)
      add_executable(prefill_wmma_test tests/prefill_wmma_test.hip)
      target_link_libraries(prefill_wmma_test PRIVATE g4_fast_misc g4_gpu)
      add_test(NAME prefill_wmma_host COMMAND prefill_wmma_test --host-only)
      add_executable(model_prefill_test tests/model_prefill_test.cpp)
      target_link_libraries(model_prefill_test PRIVATE g4_model)
      add_executable(blas_test tests/blas_test.cpp)
      target_link_libraries(blas_test PRIVATE g4_blas)
      add_test(NAME blas COMMAND blas_test)
      add_executable(model_contract_test tests/model_contract_test.cpp)
      target_link_libraries(model_contract_test PRIVATE g4_model)
      add_executable(gemma4_26b_verify_linear_test tests/gemma4_26b_verify_linear_test.hip)
      target_link_libraries(gemma4_26b_verify_linear_test PRIVATE g4_model)
      add_test(NAME gemma4_26b_verify_linear COMMAND gemma4_26b_verify_linear_test)
      add_executable(gemma4_26b_verify_attn_test tests/gemma4_26b_verify_attn_test.hip)
      target_link_libraries(gemma4_26b_verify_attn_test PRIVATE g4_model)
      add_test(NAME gemma4_26b_verify_attn COMMAND gemma4_26b_verify_attn_test)
      add_executable(gemma4_26b_mtp_test tests/gemma4_26b_mtp_test.cpp)
      target_link_libraries(gemma4_26b_mtp_test PRIVATE g4_model g4_tokenizer)
      add_test(NAME gemma4_26b_mtp COMMAND gemma4_26b_mtp_test)
      if(G4_MODEL)
        add_test(NAME local_paged_kv_model COMMAND paged_kv_test "${G4_MODEL}")
        add_test(NAME local_mm_mask_model COMMAND mm_mask_test "${G4_MODEL}")
        add_test(NAME local_elastic_vmm COMMAND elastic_vmm_test "${G4_MODEL}")
        set_tests_properties(local_elastic_vmm PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME local_model_prefill_contract COMMAND model_prefill_test "${G4_MODEL}")
        add_test(NAME local_model_contract COMMAND model_contract_test "${G4_MODEL}")
      endif()
      if(G4_MODEL AND G4_MTP_MODEL_26B)
        add_test(NAME local_gemma4_26b_mtp COMMAND gemma4_26b_mtp_test "${G4_MODEL}" "${G4_MTP_MODEL_26B}")
      elseif(G4_MTP_MODEL_26B)
        add_test(NAME local_gemma4_26b_mtp COMMAND gemma4_26b_mtp_test "${G4_MTP_MODEL_26B}")
      endif()
    endif()

    if(G4_ENABLE_GEMMA4_31B)
      add_executable(gemma4_31b_kernels_test tests/gemma4_31b_kernels_test.hip)
      target_link_libraries(gemma4_31b_kernels_test PRIVATE g4_model)
      add_test(NAME gemma4_31b_kernels COMMAND gemma4_31b_kernels_test)
      add_executable(gemma4_31b_wmma_test tests/gemma4_31b_wmma_test.hip)
      target_link_libraries(gemma4_31b_wmma_test PRIVATE g4_model)
      add_test(NAME gemma4_31b_wmma COMMAND gemma4_31b_wmma_test)
      add_executable(gemma4_31b_mtp_test tests/gemma4_31b_mtp_test.cpp)
      target_link_libraries(gemma4_31b_mtp_test PRIVATE g4_model g4_tokenizer)
      add_test(NAME gemma4_31b_mtp COMMAND gemma4_31b_mtp_test)
      if(G4_MODEL_31B AND G4_MTP_MODEL)
        add_test(NAME local_gemma4_31b_mtp COMMAND gemma4_31b_mtp_test "${G4_MODEL_31B}" "${G4_MTP_MODEL}")
      elseif(G4_MODEL AND G4_MTP_MODEL)
        add_test(NAME local_gemma4_31b_mtp COMMAND gemma4_31b_mtp_test "${G4_MODEL}" "${G4_MTP_MODEL}")
      elseif(G4_MTP_MODEL)
        add_test(NAME local_gemma4_31b_mtp COMMAND gemma4_31b_mtp_test "${G4_MTP_MODEL}")
      endif()
    endif()

    if(G4_ENABLE_QWEN4_35B)
      add_executable(quant_parity_bench tests/quant_parity_bench.hip)
      target_link_libraries(quant_parity_bench PRIVATE g4_quant)
      target_compile_options(quant_parity_bench PRIVATE ${G4_HIP_WARN_FLAGS})
      add_test(NAME quant_parity_bench COMMAND quant_parity_bench)

      add_executable(qwen4_fdot2_dense_test tests/qwen4_fdot2_dense_test.hip)
      target_link_libraries(qwen4_fdot2_dense_test PRIVATE g4_quant)
      target_compile_options(qwen4_fdot2_dense_test PRIVATE ${G4_HIP_WARN_FLAGS})
      add_test(NAME qwen4_fdot2_dense COMMAND qwen4_fdot2_dense_test --test-only)

      add_executable(qwen4_fdot2_moe_test tests/qwen4_fdot2_moe_test.hip)
      target_include_directories(qwen4_fdot2_moe_test PRIVATE src/models/qwen4_35b)
      target_link_libraries(qwen4_fdot2_moe_test PRIVATE g4_model)
      target_compile_options(qwen4_fdot2_moe_test PRIVATE ${G4_HIP_WARN_FLAGS})
      add_test(NAME qwen4_fdot2_moe COMMAND qwen4_fdot2_moe_test --tests-only)

      add_executable(qwen4_lora_test tests/qwen4_lora_test.hip)
      target_link_libraries(qwen4_lora_test PRIVATE g4_quant)
      target_compile_options(qwen4_lora_test PRIVATE ${G4_HIP_WARN_FLAGS})
      add_test(NAME qwen4_lora COMMAND qwen4_lora_test)
      if(G4_MODEL_QWEN4)
        add_test(NAME local_qwen4_server COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen4_server_test.py" "$<TARGET_FILE:failnot-server>" "${G4_MODEL_QWEN4}")
      endif()
      if(G4_LORA_QWEN4)
        add_test(NAME qwen4_lora_real COMMAND qwen4_lora_test --real "${G4_LORA_QWEN4}")
        set_tests_properties(qwen4_lora_real PROPERTIES SKIP_RETURN_CODE 77)
      endif()

      add_executable(qwen4_hc_ple_gdn_test tests/qwen4_hc_ple_gdn_test.hip)
      target_include_directories(qwen4_hc_ple_gdn_test PRIVATE src/models/qwen4_35b)
      target_link_libraries(qwen4_hc_ple_gdn_test PRIVATE g4_model)
      target_compile_options(qwen4_hc_ple_gdn_test PRIVATE ${G4_HIP_WARN_FLAGS})
      add_test(NAME qwen4_hc_ple_gdn COMMAND qwen4_hc_ple_gdn_test)

      add_executable(qwen4_qsa_attn_test tests/qwen4_qsa_attn_test.hip)
      target_include_directories(qwen4_qsa_attn_test PRIVATE src/models/qwen4_35b)
      target_link_libraries(qwen4_qsa_attn_test PRIVATE g4_model)
      target_compile_options(qwen4_qsa_attn_test PRIVATE ${G4_HIP_WARN_FLAGS})
      add_test(NAME qwen4_qsa_attn COMMAND qwen4_qsa_attn_test)

      add_executable(qwen4_dflash2_unit_test tests/qwen4_dflash2_unit_test.cpp)
      target_link_libraries(qwen4_dflash2_unit_test PRIVATE g4_model)
      target_compile_options(qwen4_dflash2_unit_test PRIVATE ${G4_CXX_WARN_FLAGS})
      add_test(NAME qwen4_dflash2_unit_cpu COMMAND qwen4_dflash2_unit_test --cpu-only)

      add_executable(qwen4_kv_transform_test tests/qwen4_kv_transform_test.cpp)
      target_include_directories(qwen4_kv_transform_test PRIVATE src/models/qwen4_35b)
      target_link_libraries(qwen4_kv_transform_test PRIVATE g4_model)
      target_compile_options(qwen4_kv_transform_test PRIVATE ${G4_CXX_WARN_FLAGS})
      add_test(NAME qwen4_kv_transform_cpu COMMAND qwen4_kv_transform_test --cpu-only)

      add_executable(qwen4_vision_test tests/qwen4_vision_test.cpp)
      target_link_libraries(qwen4_vision_test PRIVATE g4_vision g4_image Threads::Threads)
      target_compile_options(qwen4_vision_test PRIVATE ${G4_CXX_WARN_FLAGS})
      add_test(NAME qwen4_vision COMMAND qwen4_vision_test)
      set(G4_MMPROJ_QWEN4 "" CACHE FILEPATH "Optional local Qwen4 mmproj GGUF for vision CTest")
      if(NOT G4_MMPROJ_QWEN4 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/mmproj/mmproj-Qwen4-35B-A3B-BF16.gguf")
        set(G4_MMPROJ_QWEN4 "${CMAKE_CURRENT_SOURCE_DIR}/mmproj/mmproj-Qwen4-35B-A3B-BF16.gguf")
      endif()
      if(G4_MMPROJ_QWEN4)
        add_test(NAME local_qwen4_vision COMMAND qwen4_vision_test --mmproj "${G4_MMPROJ_QWEN4}")
      endif()

      add_executable(qwen4_elastic_test tests/qwen4_elastic_test.cpp)
      target_include_directories(qwen4_elastic_test PRIVATE src/models/qwen4_35b)
      target_link_libraries(qwen4_elastic_test PRIVATE g4_model)
      if(G4_MODEL_QWEN4)
        foreach(_q4_elastic_sc
          elastic-pre-mirrored
          elastic-lazy-d2h
          elastic-vmm-64k
          elastic-eager-pinned
          static-manual-16
          static-auto
          online-promo-parity)
          add_test(NAME "local_qwen4_elastic_${_q4_elastic_sc}"
            COMMAND qwen4_elastic_test "${G4_MODEL_QWEN4}" --only "${_q4_elastic_sc}")
          set_tests_properties("local_qwen4_elastic_${_q4_elastic_sc}" PROPERTIES
            SKIP_RETURN_CODE 77)
        endforeach()
        set_tests_properties(local_qwen4_elastic_online-promo-parity PROPERTIES
          ENVIRONMENT "G4_QWEN4_ONLINE_PROMO=1")
      endif()
      add_executable(qwen4_cpu_expert_test tests/qwen4_cpu_expert_test.cpp)
      target_include_directories(qwen4_cpu_expert_test PRIVATE src/models/qwen4_35b)
      target_link_libraries(qwen4_cpu_expert_test PRIVATE g4_model Threads::Threads)
      target_compile_options(qwen4_cpu_expert_test PRIVATE ${G4_CXX_WARN_FLAGS})
      add_test(NAME qwen4_cpu_expert COMMAND qwen4_cpu_expert_test)

      add_executable(qwen4_expert_cache_unit_test tests/qwen4_expert_cache_unit_test.cpp)
      target_include_directories(qwen4_expert_cache_unit_test PRIVATE src/models/qwen4_35b)
      target_link_libraries(qwen4_expert_cache_unit_test PRIVATE g4_model Threads::Threads)
      target_compile_options(qwen4_expert_cache_unit_test PRIVATE ${G4_CXX_WARN_FLAGS})
      add_test(NAME qwen4_expert_cache_unit COMMAND qwen4_expert_cache_unit_test)

      add_executable(qwen4_multiquant_ple_test tests/qwen4_multiquant_ple_test.cpp)
      target_include_directories(qwen4_multiquant_ple_test PRIVATE src/models/qwen4_35b)
      target_link_libraries(qwen4_multiquant_ple_test PRIVATE g4_model)
      target_compile_options(qwen4_multiquant_ple_test PRIVATE ${G4_CXX_WARN_FLAGS})
      add_test(NAME qwen4_multiquant_ple_cpu COMMAND qwen4_multiquant_ple_test)
    endif()
  endif()
endif()
