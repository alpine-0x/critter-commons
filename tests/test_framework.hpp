#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace cc_test {

struct Failure {
    std::string file;
    int line;
    std::string message;
};

inline std::vector<Failure>& failures() {
    static std::vector<Failure> f;
    return f;
}

inline int& test_count() {
    static int c = 0;
    return c;
}

inline void record_failure(const char* file, int line, const std::string& msg) {
    failures().push_back({file, line, msg});
    std::cerr << "[FAIL] " << file << ":" << line << ": " << msg << "\n";
}

#define CC_CHECK(expr)                                                                  \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            ::cc_test::record_failure(__FILE__, __LINE__, "Check failed: " #expr);      \
        }                                                                               \
    } while (false)

#define CC_CHECK_EQ(a, b)                                                               \
    do {                                                                                \
        const auto _va = (a);                                                           \
        const auto _vb = (b);                                                           \
        if (!(_va == _vb)) {                                                            \
            std::ostringstream _oss;                                                    \
            _oss << "Expected " #a " == " #b " (got " << _va << " vs " << _vb << ")";   \
            ::cc_test::record_failure(__FILE__, __LINE__, _oss.str());                  \
        }                                                                               \
    } while (false)

#define CC_CHECK_NEAR(a, b, tol)                                                        \
    do {                                                                                \
        const double _va = static_cast<double>(a);                                      \
        const double _vb = static_cast<double>(b);                                      \
        const double _vt = static_cast<double>(tol);                                    \
        if (!(std::abs(_va - _vb) <= _vt)) {                                            \
            std::ostringstream _oss;                                                    \
            _oss << "Expected |" #a " - " #b "| <= " << _vt                             \
                 << " (got " << _va << " vs " << _vb                                    \
                 << ", diff=" << std::abs(_va - _vb) << ")";                            \
            ::cc_test::record_failure(__FILE__, __LINE__, _oss.str());                  \
        }                                                                               \
    } while (false)

#define CC_RUN_TEST(fn)                                                                 \
    do {                                                                                \
        ++::cc_test::test_count();                                                      \
        const size_t _before = ::cc_test::failures().size();                            \
        fn();                                                                           \
        if (::cc_test::failures().size() == _before) {                                  \
            std::cout << "[PASS] " #fn "\n";                                            \
        }                                                                               \
    } while (false)

inline int summary(const char* suite_name) {
    if (failures().empty()) {
        std::cout << "Suite '" << suite_name << "': all " << test_count() << " tests passed.\n";
        return 0;
    }
    std::cerr << "Suite '" << suite_name << "': " << failures().size()
              << " assertion(s) failed across " << test_count() << " tests.\n";
    return 1;
}

} // namespace cc_test
