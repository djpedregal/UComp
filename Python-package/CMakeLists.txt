# CMakeLists.txt of UComp._core (scikit-build-core + pybind11).
#
# Armadillo (header-only): cpp/armadillo/include if it exists (the sdist and
# the wheels of GitHub Actions, see dev/get_deps.py), otherwise the folder in
# the environment variable ARMADILLO_INCLUDE.
# BLAS and LAPACK, called directly by Armadillo (32-bit integers):
#   - OPENBLAS_DIR set (Windows): the OpenBLAS release in that folder
#     (lib/libopenblas.lib; its bin/libopenblas.dll goes into the wheel with
#     delvewheel);
#   - macOS: Accelerate;
#   - otherwise: the system's LAPACK and BLAS (OpenBLAS in the manylinux
#     containers, copied into the wheel by auditwheel).
cmake_minimum_required(VERSION 3.18)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/armadillo/include/armadillo")
  set(ARMADILLO_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/cpp/armadillo/include")
elseif(DEFINED ENV{ARMADILLO_INCLUDE})
  set(ARMADILLO_INCLUDE "$ENV{ARMADILLO_INCLUDE}")
else()
  message(FATAL_ERROR "Armadillo not found: put it in cpp/armadillo or set ARMADILLO_INCLUDE")
endif()
message(STATUS "Armadillo: ${ARMADILLO_INCLUDE}")

# The core (cpp/core, copied by dev/sync.py): headers plus qnpp.cpp
pybind11_add_module(_core cpp/ucomp_core.cpp cpp/core/qnpp.cpp)
# cpp/compat first: its RcppArmadillo.h replaces the R package's
target_include_directories(_core PRIVATE cpp/compat "${ARMADILLO_INCLUDE}" cpp/core)

if(MSVC)
  # /bigobj: the core is one large translation unit. The constexpr std::mutex of
  # Visual Studio 2022 17.10+ crashes with an older MSVCP140.dll loaded by the
  # process (found with the MATLAB version), hence the macro.
  target_compile_options(_core PRIVATE /bigobj)
  target_compile_definitions(_core PRIVATE _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()

if(DEFINED ENV{OPENBLAS_DIR})
  find_library(OPENBLAS_LIB NAMES libopenblas openblas PATHS "$ENV{OPENBLAS_DIR}/lib"
               NO_DEFAULT_PATH REQUIRED)
  message(STATUS "OpenBLAS: ${OPENBLAS_LIB}")
  target_link_libraries(_core PRIVATE "${OPENBLAS_LIB}")
elseif(APPLE)
  find_library(ACCELERATE Accelerate REQUIRED)
  target_link_libraries(_core PRIVATE "${ACCELERATE}")
else()
  set(BLA_VENDOR OpenBLAS)         # not the reference BLAS, if both are installed
  find_package(LAPACK REQUIRED)    # also finds BLAS
  target_link_libraries(_core PRIVATE LAPACK::LAPACK BLAS::BLAS)
endif()

install(TARGETS _core DESTINATION UComp)
