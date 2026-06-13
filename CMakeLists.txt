cmake_minimum_required(VERSION 3.18)
project(hnswlite VERSION 0.1.0 LANGUAGES CXX)

option(HNSWLITE_AVX2 "Compile with AVX2+FMA distance kernels" ON)
option(HNSWLITE_BUILD_PYTHON "Build the Python extension module" ON)
option(HNSWLITE_BUILD_TESTS "Build native tests" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(hnswlite INTERFACE)
target_include_directories(hnswlite INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(hnswlite INTERFACE cxx_std_17)

if(HNSWLITE_AVX2)
    if(MSVC)
        set(HNSWLITE_SIMD_FLAGS /arch:AVX2)
    else()
        set(HNSWLITE_SIMD_FLAGS -mavx2 -mfma)
    endif()
endif()

if(HNSWLITE_BUILD_PYTHON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_core bindings/pymodule.cpp)
    target_link_libraries(_core PRIVATE hnswlite)
    target_compile_options(_core PRIVATE ${HNSWLITE_SIMD_FLAGS})
    install(TARGETS _core DESTINATION hnswlite)
endif()

if(HNSWLITE_BUILD_TESTS)
    enable_testing()
    add_executable(smoke tests/cpp/smoke.cpp)
    target_link_libraries(smoke PRIVATE hnswlite)
    target_compile_options(smoke PRIVATE ${HNSWLITE_SIMD_FLAGS})
    add_test(NAME smoke COMMAND smoke)
endif()
