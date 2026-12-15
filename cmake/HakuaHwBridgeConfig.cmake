# HakuaHwBridgeConfig.cmake
# System-wide CMake INTERFACE package for Hakua AVX-512<->AVX2 & CUDA 13.5 PCIe 3<->4 kernels.
if(NOT TARGET Hakua::HwBridge)
  add_library(Hakua::HwBridge INTERFACE IMPORTED)
  set_target_properties(Hakua::HwBridge PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/../include"
    INTERFACE_COMPILE_FEATURES "cxx_std_20"
  )
endif()
