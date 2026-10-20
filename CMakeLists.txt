cmake_minimum_required(VERSION 3.24)
project(ece379k_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(ENABLE_TSAN "Check CPU tests with ThreadSanitizer" OFF)

find_package(Threads REQUIRED)
add_library(inference_runtime engine/runtime.cpp)
target_include_directories(inference_runtime PUBLIC engine)
target_link_libraries(inference_runtime PUBLIC Threads::Threads)

if(ENABLE_TSAN)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" OR WIN32)
        message(FATAL_ERROR "ThreadSanitizer requires a supported Linux compiler")
    endif()
    target_compile_options(inference_runtime PUBLIC -fsanitize=thread -g)
    target_link_options(inference_runtime PUBLIC -fsanitize=thread)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(runtime_test tests/runtime_test.cpp)
    target_link_libraries(runtime_test PRIVATE inference_runtime)
    add_test(NAME runtime_contract COMMAND runtime_test)
    set_tests_properties(runtime_contract PROPERTIES TIMEOUT 30)

endif()
