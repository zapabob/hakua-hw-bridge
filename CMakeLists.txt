cmake_minimum_required(VERSION 3.24)
project(HakuaHwBridge VERSION 0.1.0 LANGUAGES CXX)

option(HAKUA_HW_BRIDGE_ENABLE_CUDA "Build CUDA 13.5 PCIe 3.0 <-> Pseudo-PCIe 4.0 GPU test/benchmark" ON)

add_library(hakua_hw_bridge INTERFACE)
add_library(Hakua::HwBridge ALIAS hakua_hw_bridge)
target_include_directories(hakua_hw_bridge INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_features(hakua_hw_bridge INTERFACE cxx_std_20)

if(HAKUA_HW_BRIDGE_ENABLE_CUDA)
  enable_language(CUDA)
  add_executable(hakua_hw_bridge_test hakua_hw_bridge_test.cu)
  target_link_libraries(hakua_hw_bridge_test PRIVATE Hakua::HwBridge)
  set_target_properties(hakua_hw_bridge_test PROPERTIES
    CXX_STANDARD 20
    CUDA_STANDARD 20
    CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual"
  )
  if(MSVC)
    target_compile_options(hakua_hw_bridge_test PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/W4;/sdl;/O2;/GS;/guard:cf;/wd4819>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3;--extra-device-vectorization;-Xptxas=-O3;-Xcompiler=/W4,/sdl,/O2,/GS,/guard:cf,/wd4819>
    )
    target_link_options(hakua_hw_bridge_test PRIVATE /OPT:REF /OPT:ICF /DYNAMICBASE /HIGHENTROPYVA /NXCOMPAT /GUARD:CF /CETCOMPAT)
  endif()
endif()
