add_library(dory2_kernels STATIC
  src/models/dory2/kernels/dory2_kernels.cu)
target_include_directories(dory2_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dory2_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_dory2 STATIC
  src/models/dory2/adapter.cpp
  src/models/dory2/pack.cpp
  src/models/dory2/model.cpp
  src/models/dory2/session.cpp
  src/models/dory2/session_forward.cpp
  src/models/dory2/session_decode.cpp
  src/models/dory2/session_prompt.cpp
  src/models/dory2/session_state.cpp)
target_include_directories(model_dory2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_dory2 PUBLIC
  model engine_session dory2_kernels session_core core kernels
  window_gemm prefill_fp8 prefill_fp4 tokenizer ${_gpu_runtime_target})
