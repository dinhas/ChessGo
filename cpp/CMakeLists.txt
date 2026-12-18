cmake_minimum_required(VERSION 3.20)

project(chessgo VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(CHESSGO_WERROR "Treat project warnings as errors" OFF)

find_package(Threads REQUIRED)

set(CHESSGO_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(CHESSGO_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/chess-library")

function(chessgo_set_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
        if(CHESSGO_WERROR)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
        if(CHESSGO_WERROR)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# Rules, game wrapper, evaluator interface, MCTS and the UCI front end.
add_library(chessgo_core STATIC
    src/game.cpp
    src/evaluator.cpp
    src/mcts.cpp
    src/uci_engine.cpp
)
target_include_directories(chessgo_core PUBLIC "${CHESSGO_INCLUDE_DIR}")
# The vendored MIT rules library is third-party code: treat it as a system include
# so its warnings never pollute our build, and never modify it in place.
target_include_directories(chessgo_core SYSTEM PUBLIC "${CHESSGO_THIRD_PARTY_DIR}")
target_compile_features(chessgo_core PUBLIC cxx_std_20)
target_link_libraries(chessgo_core PUBLIC Threads::Threads)
chessgo_set_warnings(chessgo_core)

add_executable(chessgo-uci src/uci_main.cpp)
target_link_libraries(chessgo-uci PRIVATE chessgo_core)
chessgo_set_warnings(chessgo-uci)

# Unity test binary: test_main.cpp includes the production .cpp files and the test
# files, which is also what tools/ce_runner.py bundles for cloud-only builds.
add_executable(chessgo-tests tests/test_main.cpp)
target_include_directories(chessgo-tests PRIVATE "${CHESSGO_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_include_directories(chessgo-tests SYSTEM PRIVATE "${CHESSGO_THIRD_PARTY_DIR}")
target_link_libraries(chessgo-tests PRIVATE Threads::Threads)
chessgo_set_warnings(chessgo-tests)

enable_testing()

add_test(NAME chessgo_quick COMMAND chessgo-tests --quick)
set_tests_properties(chessgo_quick PROPERTIES TIMEOUT 120)

add_test(NAME chessgo_full COMMAND chessgo-tests)
set_tests_properties(chessgo_full PROPERTIES TIMEOUT 300)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME uci_smoke
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../python/tests/test_uci_smoke.py" "$<TARGET_FILE:chessgo-uci>"
    )
    set_tests_properties(uci_smoke PROPERTIES TIMEOUT 180)
else()
    message(WARNING "Python 3 not found; the uci_smoke test is disabled")
endif()

install(TARGETS chessgo-uci RUNTIME DESTINATION bin)
