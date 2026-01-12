cmake_minimum_required(VERSION 3.10)
project(GpuPipeline)

find_package(OpenCV REQUIRED)

add_executable(gpu_pipeline codigo/main.cpp)
target_link_libraries(gpu_pipeline ${OpenCV_LIBS})