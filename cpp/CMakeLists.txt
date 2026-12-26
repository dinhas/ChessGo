cmake_minimum_required(VERSION 3.20)

project(chessgo VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(CHESSGO_WERROR "Treat project warnings as errors" OFF)
option(CHESSGO_PEXT "Use BMI2 PEXT sliding attacks from chess-library (x86_64 only)" OFF)
option(CHESSGO_NATIVE "Tune codegen for the build CPU (-march=native, MSVC: /arch:AVX2)" OFF)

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

# Rules, game wrapper, evaluator interface, MCTS, encoding, replay, self-play,
# neural bridge, match runner and the UCI front end.
add_library(chessgo_core STATIC
    src/game.cpp
    src/starts.cpp
    src/evaluator.cpp
    src/encoding.cpp
    src/replay.cpp
    src/slimport.cpp
    src/selfplay.cpp
    src/neural_client.cpp
    src/match.cpp
    src/mcts.cpp
    src/uci_engine.cpp
    src/simulator.cpp
)
target_include_directories(chessgo_core PUBLIC "${CHESSGO_INCLUDE_DIR}")
# The vendored MIT rules library is third-party code: treat it as a system include
# so its warnings never pollute our build, and never modify it in place.
target_include_directories(chessgo_core SYSTEM PUBLIC "${CHESSGO_THIRD_PARTY_DIR}")
target_compile_features(chessgo_core PUBLIC cxx_std_20)
target_link_libraries(chessgo_core PUBLIC Threads::Threads)
if(WIN32)
    target_link_libraries(chessgo_core PUBLIC ws2_32)
endif()
chessgo_set_warnings(chessgo_core)

# Optional CPU-specific codegen. Both off by default so CI/release binaries
# stay portable; enable on a known machine (e.g. a Kaggle kernel) with
# -DCHESSGO_PEXT=ON -DCHESSGO_NATIVE=ON. The vendored chess-library uses
# PEXT for slider attacks when CHESS_USE_PEXT is defined (chess.hpp).
function(chessgo_set_arch target)
    if(CHESSGO_NATIVE)
        if(MSVC)
            target_compile_options(${target} PRIVATE /arch:AVX2)
        elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
            target_compile_options(${target} PRIVATE -march=native)
        endif()
    endif()
    if(CHESSGO_PEXT AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        target_compile_definitions(${target} PRIVATE CHESS_USE_PEXT)
        if(NOT MSVC)
            target_compile_options(${target} PRIVATE -mbmi2)
        endif()
    endif()
endfunction()
chessgo_set_arch(chessgo_core)

add_executable(chessgo-uci src/uci_main.cpp)
target_link_libraries(chessgo-uci PRIVATE chessgo_core)
chessgo_set_warnings(chessgo-uci)
chessgo_set_arch(chessgo-uci)

add_executable(chessgo-selfplay src/selfplay_main.cpp)
target_link_libraries(chessgo-selfplay PRIVATE chessgo_core)
chessgo_set_warnings(chessgo-selfplay)
chessgo_set_arch(chessgo-selfplay)

add_executable(chessgo-match src/match_main.cpp)
target_link_libraries(chessgo-match PRIVATE chessgo_core)
chessgo_set_warnings(chessgo-match)
chessgo_set_arch(chessgo-match)

add_executable(chessgo-slimport src/slimport_main.cpp)
target_link_libraries(chessgo-slimport PRIVATE chessgo_core)
chessgo_set_warnings(chessgo-slimport)
chessgo_set_arch(chessgo-slimport)

add_executable(chessgo-sim src/simulator_main.cpp)
target_link_libraries(chessgo-sim PRIVATE chessgo_core)
chessgo_set_warnings(chessgo-sim)
chessgo_set_arch(chessgo-sim)

# Unity test binary: test_main.cpp includes the production .cpp files and the test
# files, which is also what tools/ce_runner.py bundles for cloud-only builds.
add_executable(chessgo-tests tests/test_main.cpp)
target_include_directories(chessgo-tests PRIVATE "${CHESSGO_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_include_directories(chessgo-tests SYSTEM PRIVATE "${CHESSGO_THIRD_PARTY_DIR}")
target_link_libraries(chessgo-tests PRIVATE Threads::Threads)
if(WIN32)
    target_link_libraries(chessgo-tests PRIVATE ws2_32)
endif()
chessgo_set_warnings(chessgo-tests)
chessgo_set_arch(chessgo-tests)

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

    # Stdlib-only neural protocol smoke: real C++ binaries against a mock server.
    add_test(
        NAME neural_protocol_smoke
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../python/tests/test_neural_protocol_smoke.py"
                --selfplay "$<TARGET_FILE:chessgo-selfplay>"
                --match "$<TARGET_FILE:chessgo-match>"
    )
    set_tests_properties(neural_protocol_smoke PROPERTIES TIMEOUT 240)
else()
    message(WARNING "Python 3 not found; the uci_smoke and neural_protocol_smoke tests are disabled")
endif()

install(TARGETS chessgo-uci chessgo-selfplay chessgo-match chessgo-slimport chessgo-sim RUNTIME DESTINATION bin)
