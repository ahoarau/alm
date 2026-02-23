cmake_minimum_required(VERSION 3.22)
project(alm)

if(NOT TARGET Eigen3::Eigen)
    include(FetchContent)
    FetchContent_Declare(
        eigen
        URL https://github.com/eigen-mirror/eigen/archive/667cabe3aa54d53d6c542950f6d3876c7f0ba58f.zip
    )
    FetchContent_MakeAvailable(eigen)
endif()


add_library(proxqp_alm INTERFACE)
target_compile_features(proxqp_alm INTERFACE cxx_std_23)
target_link_libraries(proxqp_alm INTERFACE Eigen3::Eigen)
target_include_directories(proxqp_alm INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(test_alm test_alm.cpp)
target_link_libraries(test_alm PRIVATE proxqp_alm)