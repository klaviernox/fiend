cmake_minimum_required(VERSION 3.20)
project(fiend LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Core static library
add_library(fiend_core STATIC
    cpp/src/types.cpp
    cpp/src/move_gen.cpp
    cpp/src/game_state.cpp
    cpp/src/encoder.cpp
    cpp/src/vec_env.cpp
    cpp/src/search.cpp
)
target_include_directories(fiend_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)
target_compile_options(fiend_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -march=native -Wall -Wextra -Wpedantic>
)
# Ensure PIC when linking into shared Python extension
set_target_properties(fiend_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# C++ unit tests & 1M fuzz benchmark
add_executable(test_engine
    cpp/tests/test_engine.cpp
)
target_link_libraries(test_engine PRIVATE fiend_core)
target_compile_options(test_engine PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -march=native -Wall -Wextra -Wpedantic>
)
if(MINGW)
    target_link_options(test_engine PRIVATE
        -static-libgcc -static-libstdc++
    )
    target_link_libraries(test_engine PRIVATE
        -Wl,-Bstatic -lstdc++ -lwinpthread -Wl,-Bdynamic
    )
endif()

# Python nanobind extension
option(FIEND_BUILD_PYTHON "Build Python nanobind extension" ON)
if(FIEND_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE nb_res
    )
    if(NOT nb_res EQUAL 0)
        message(FATAL_ERROR "Failed to locate nanobind CMake directory via ${Python_EXECUTABLE}")
    endif()
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_fiend_cpp STABLE_ABI
        cpp/bindings/py_fiend.cpp
    )
    target_link_libraries(_fiend_cpp PRIVATE fiend_core)
    target_compile_options(_fiend_cpp PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-O3 -march=native -Wall -Wextra>
    )
    if(MINGW)
        target_link_options(_fiend_cpp PRIVATE
            -static-libgcc -static-libstdc++
        )
        target_link_libraries(_fiend_cpp PRIVATE
            -Wl,-Bstatic -lstdc++ -lwinpthread -Wl,-Bdynamic
        )
    endif()

    # Copy built .pyd into fiend/ package directory for seamless direct import
    add_custom_command(TARGET _fiend_cpp POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_SOURCE_DIR}/fiend"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:_fiend_cpp>"
            "${CMAKE_CURRENT_SOURCE_DIR}/fiend/"
        COMMENT "Copying $<TARGET_FILE_NAME:_fiend_cpp> to fiend/"
    )
endif()
