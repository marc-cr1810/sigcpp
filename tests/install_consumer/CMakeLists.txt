# Builds against an installed sigcpp, as a downstream project would:
#   cmake -S tests/install_consumer -B <dir> -DCMAKE_PREFIX_PATH=<install prefix>
# CI runs it to catch a header missing from the install list.
cmake_minimum_required(VERSION 3.28)
project(sigcpp_install_consumer LANGUAGES CXX)

find_package(sigcpp REQUIRED)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE sig::sigcpp)
