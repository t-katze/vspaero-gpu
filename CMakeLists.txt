# Minimal out-of-tree build of the VSPAERO solver only (no viewer, no vspaero_opt).
# SOLVER_DIR points at a patched copy of OpenVSP src/vsp_aero/Solver.
# Compiler settings follow OpenVSP 3.57.1 src/CMakeLists.txt (C++17 and WIN32 definitions).
cmake_minimum_required(VERSION 3.24)
project(vspaero_gpu CXX)
set(CMAKE_CXX_STANDARD 17)
if(WIN32)
  add_definitions(/D _CRT_SECURE_NO_WARNINGS /D "NOMINMAX" /D _USE_MATH_DEFINES /MP)
endif()
option(VSPAERO_NO_CORE_FIX "Lock GPU kernel to unmodified upstream core_mode=0" OFF)
if(VSPAERO_NO_CORE_FIX)
  add_compile_definitions(VSPAERO_NO_CORE_FIX=1)
endif()
set(VSP_NO_VSPAERO_OPT ON)
set(VSP_BINARY_DIR ${CMAKE_BINARY_DIR})
if(NOT SOLVER_DIR)
  message(FATAL_ERROR "Set -DSOLVER_DIR=<copy of src/vsp_aero/Solver>")
endif()
add_subdirectory(${SOLVER_DIR} solver)
