cmake_minimum_required(VERSION 3.20)
project(PointToMeshStudy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(p2m_headers INTERFACE)
target_include_directories(p2m_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(p2m_headers INTERFACE /W4 /fp:precise)
else()
    target_compile_options(p2m_headers INTERFACE
        -Wall -Wextra -Wpedantic
        -ffp-contract=off
    )
endif()

add_executable(p2m_phase1_bench src/p2m_phase1_bench.cpp)
target_link_libraries(p2m_phase1_bench PRIVATE p2m_headers)
