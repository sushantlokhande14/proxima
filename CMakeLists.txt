cmake_minimum_required(VERSION 3.18)
project(proxima VERSION 0.1.0 LANGUAGES CXX)

option(PROXIMA_AVX2 "Compile with AVX2+FMA distance kernels" ON)
option(PROXIMA_BUILD_PYTHON "Build the Python extension module" ON)
option(PROXIMA_BUILD_TESTS "Build native tests" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(proxima INTERFACE)
target_include_directories(proxima INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_compile_features(proxima INTERFACE cxx_std_17)

if(PROXIMA_AVX2)
    if(MSVC)
        set(PROXIMA_SIMD_FLAGS /arch:AVX2)
    else()
        set(PROXIMA_SIMD_FLAGS -mavx2 -mfma)
    endif()
endif()

if(PROXIMA_BUILD_PYTHON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_core bindings/pymodule.cpp)
    target_link_libraries(_core PRIVATE proxima)
    target_compile_options(_core PRIVATE ${PROXIMA_SIMD_FLAGS})
    install(TARGETS _core DESTINATION proxima)
endif()

if(PROXIMA_BUILD_TESTS)
    enable_testing()
    add_executable(smoke tests/cpp/smoke.cpp)
    target_link_libraries(smoke PRIVATE proxima)
    target_compile_options(smoke PRIVATE ${PROXIMA_SIMD_FLAGS})
    add_test(NAME smoke COMMAND smoke)
endif()
