cmake_minimum_required(VERSION 3.20)
project(PointToMeshStudy LANGUAGES C CXX)

option(ENABLE_CUDA "Build CUDA GPU Harmonic-DWG accelerator" OFF)
option(ENABLE_PCL  "Build optional PCL external baseline runner (comparison only)" OFF)
find_package(Threads REQUIRED)
find_package(OpenMP QUIET)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(p2m_headers INTERFACE)
target_include_directories(p2m_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(p2m_headers INTERFACE Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(p2m_headers INTERFACE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    target_compile_options(p2m_headers INTERFACE /W4 /fp:precise)
else()
    target_compile_options(p2m_headers INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -ffp-contract=off>
    )
endif()

add_executable(p2m_phase1_bench src/p2m_phase1_bench.cpp)
target_link_libraries(p2m_phase1_bench PRIVATE p2m_headers)

add_executable(p2m_audit_obj src/p2m_audit_obj.cpp)
target_link_libraries(p2m_audit_obj PRIVATE p2m_headers)

if(ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
    # Compile CUDA kernels ONCE as a shared static library instead of 3x per executable!
    add_library(p2m_cuda STATIC src/harmonic_dwg_cuda.cu)
    target_compile_definitions(p2m_cuda PUBLIC P2M_HAS_CUDA=1)
    target_compile_options(p2m_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
    target_link_libraries(p2m_cuda PUBLIC p2m_headers)

    foreach(tgt p2m_phase2_bench p2m_phase3_bench p2m_sota_runner)
        add_executable(${tgt} src/${tgt}.cpp)
        target_link_libraries(${tgt} PRIVATE p2m_cuda)
    endforeach()
else()
    foreach(tgt p2m_phase2_bench p2m_phase3_bench p2m_sota_runner)
        add_executable(${tgt} src/${tgt}.cpp)
        target_link_libraries(${tgt} PRIVATE p2m_headers)
    endforeach()
endif()

if(ENABLE_PCL)
    find_package(PCL 1.10 REQUIRED COMPONENTS common io kdtree features surface)
    add_executable(p2m_pcl_baseline src/p2m_pcl_baseline.cpp)
    target_include_directories(p2m_pcl_baseline PRIVATE ${PCL_INCLUDE_DIRS})
    target_link_libraries(p2m_pcl_baseline PRIVATE p2m_headers ${PCL_LIBRARIES})
    target_compile_definitions(p2m_pcl_baseline PRIVATE ${PCL_DEFINITIONS})
endif()
