#pragma once

// Tiny zero-dependency test framework used by the Chessgo C++ tests. It works
// both in normal single-TU builds and when bundled into Compiler Explorer.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace chessgo::test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        registry().push_back(TestCase{name, std::move(fn)});
    }
};

struct TestAbort {};

inline int& currentFailures() {
    static int failures = 0;
    return failures;
}

template <typename T>
std::string describe(const T& value) {
    using U = std::remove_cvref_t<T>;
    if constexpr (std::is_same_v<U, std::string>) {
        return value;
    } else if constexpr (std::is_same_v<U, std::string_view>) {
        return std::string(value);
    } else if constexpr (std::is_same_v<U, const char*> || std::is_same_v<U, char*>) {
        return value != nullptr ? std::string(value) : std::string("(null)");
    } else if constexpr (std::is_same_v<U, bool>) {
        return value ? "true" : "false";
    } else if constexpr (std::is_arithmetic_v<U>) {
        return std::to_string(value);
    } else if constexpr (requires { value.move(); }) {
        return "move#" + std::to_string(static_cast<unsigned>(value.move()));
    } else if constexpr (requires(std::ostream& os, const U& v) { os << v; }) {
        std::ostringstream out;
        out << value;
        return out.str();
    } else {
        return "<value>";
    }
}

inline void reportFailure(const char* file, int line, const std::string& message) {
    ++currentFailures();
    std::printf("    FAIL %s:%d: %s\n", file, line, message.c_str());
}

inline void checkCondition(const char* file, int line, const char* expression, bool condition) {
    if (!condition) {
        reportFailure(file, line, std::string("CHECK failed: ") + expression);
    }
}

inline void requireCondition(const char* file, int line, const char* expression, bool condition) {
    if (!condition) {
        reportFailure(file, line, std::string("REQUIRE failed: ") + expression);
        throw TestAbort{};
    }
}

template <typename A, typename B>
void checkEqual(const char* file, int line, const char* exprA, const char* exprB, const A& a, const B& b) {
    if (!(a == b)) {
        reportFailure(file, line, std::string("CHECK_EQ failed: ") + exprA + " == " + exprB + " (got " +
                                    describe(a) + " vs " + describe(b) + ")");
    }
}

template <typename A, typename B>
void checkNotEqual(const char* file, int line, const char* exprA, const char* exprB, const A& a, const B& b) {
    if (a == b) {
        reportFailure(file, line, std::string("CHECK_NE failed: ") + exprA + " != " + exprB + " (both " +
                                    describe(a) + ")");
    }
}

inline void checkNear(const char* file, int line, const char* exprA, const char* exprB, double a, double b,
                      double tolerance) {
    if (!(std::fabs(a - b) <= tolerance)) {
        reportFailure(file, line, std::string("CHECK_NEAR failed: ") + exprA + " ~= " + exprB + " (got " +
                                    std::to_string(a) + " vs " + std::to_string(b) + ", tolerance " +
                                    std::to_string(tolerance) + ")");
    }
}

inline int runAll(int argc, char** argv) {
    bool quick = false;
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--quick") {
            quick = true;
        } else if (arg.rfind("--filter=", 0) == 0) {
            filter = std::string(arg.substr(9));
        } else {
            std::printf("unknown argument: %.*s\n", static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }

    int passed = 0;
    int failed = 0;
    int skipped = 0;
    for (const TestCase& test : registry()) {
        if (quick && test.name.rfind("heavy_", 0) == 0) {
            ++skipped;
            continue;
        }
        if (!filter.empty() && test.name.find(filter) == std::string::npos) {
            ++skipped;
            continue;
        }

        std::printf("[ RUN      ] %s\n", test.name.c_str());
        std::fflush(stdout);
        currentFailures() = 0;
        const auto start = std::chrono::steady_clock::now();
        try {
            test.fn();
        } catch (const TestAbort&) {
            // Failure was already recorded by the failed REQUIRE.
        } catch (const std::exception& error) {
            reportFailure("<exception>", 0, std::string("unhandled std::exception: ") + error.what());
        } catch (...) {
            reportFailure("<exception>", 0, "unhandled non-std exception");
        }
        const auto elapsedMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();

        if (currentFailures() == 0) {
            ++passed;
            std::printf("[       OK ] %s (%lld ms)\n", test.name.c_str(), static_cast<long long>(elapsedMs));
        } else {
            ++failed;
            std::printf("[   FAILED ] %s (%lld ms)\n", test.name.c_str(), static_cast<long long>(elapsedMs));
        }
        std::fflush(stdout);
    }

    std::printf("\n%d passed, %d failed, %d skipped\n", passed, failed, skipped);
    std::fflush(stdout);
    return failed == 0 ? 0 : 1;
}

}  // namespace chessgo::test

#define TEST(name)                                                               \
    static void chessgo_test_##name();                                           \
    static ::chessgo::test::Registrar chessgo_test_registrar_##name(             \
        #name, []() { chessgo_test_##name(); });                                 \
    static void chessgo_test_##name()

#define CHECK(expr) ::chessgo::test::checkCondition(__FILE__, __LINE__, #expr, static_cast<bool>(expr))
#define REQUIRE(expr) ::chessgo::test::requireCondition(__FILE__, __LINE__, #expr, static_cast<bool>(expr))
#define CHECK_EQ(a, b) ::chessgo::test::checkEqual(__FILE__, __LINE__, #a, #b, (a), (b))
#define CHECK_NE(a, b) ::chessgo::test::checkNotEqual(__FILE__, __LINE__, #a, #b, (a), (b))
#define CHECK_NEAR(a, b, tolerance) \
    ::chessgo::test::checkNear(__FILE__, __LINE__, #a, #b, static_cast<double>(a), static_cast<double>(b), (tolerance))

#define CHECK_THROWS_AS(expr, ExceptionType)                                                        \
    do {                                                                                            \
        bool chessgo_caught_expected = false;                                                       \
        try {                                                                                       \
            (void)(expr);                                                                           \
        } catch (const ExceptionType&) {                                                            \
            chessgo_caught_expected = true;                                                         \
        } catch (...) {                                                                             \
        }                                                                                           \
        ::chessgo::test::checkCondition(__FILE__, __LINE__, "throws " #ExceptionType ": " #expr,   \
                                        chessgo_caught_expected);                                   \
    } while (false)

#define CHECK_NOTHROW(expr)                                                                         \
    do {                                                                                            \
        bool chessgo_no_throw = true;                                                               \
        try {                                                                                       \
            (void)(expr);                                                                           \
        } catch (...) {                                                                             \
            chessgo_no_throw = false;                                                               \
        }                                                                                           \
        ::chessgo::test::checkCondition(__FILE__, __LINE__, "does not throw: " #expr,              \
                                        chessgo_no_throw);                                          \
    } while (false)
