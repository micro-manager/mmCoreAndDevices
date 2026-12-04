#include <catch2/catch_all.hpp>

#include "MMFromChars.h"

#include <cerrno>
#include <clocale>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#ifndef MMDEVICE_HAVE_FROMCHARS
#error MMDEVICE_HAVE_FROMCHARS should be defined in C++17
#endif

namespace {

enum class Impl { Public, Fallback };

std::vector<Impl> ImplsToTest()
{
#ifdef MMDEVICE_FROMCHARS_HAVE_STRTOD_L
   return {Impl::Public, Impl::Fallback};
#else
   return {Impl::Public};
#endif
}

const char* ImplName(Impl impl)
{
   return impl == Impl::Public ? "public" : "fallback";
}

template <typename T>
struct Parsed {
   std::errc ec;
   std::ptrdiff_t consumed;
   T value;
};

template <typename T>
constexpr T kSentinel = T(-12345.0);

template <typename T>
Parsed<T> Parse(Impl impl, std::string_view s,
   std::chars_format fmt = std::chars_format::general)
{
   T v = kSentinel<T>;
   const char* first = s.data();
   const char* last = s.data() + s.size();
   std::from_chars_result r{};
   if (impl == Impl::Public) {
      r = MM::FromChars(first, last, v, fmt);
   } else {
#ifdef MMDEVICE_FROMCHARS_HAVE_STRTOD_L
      r = MM::internal::FromCharsFallback(first, last, v, fmt);
#endif
   }
   return {r.ec, r.ptr - first, v};
}

// On out-of-range, value may be unmodified or set to +/-inf or +/-0.
template <typename T>
bool IsAllowedOutOfRangeValue(T v, bool overflow, bool negative)
{
   if (v == kSentinel<T>)
      return true;
   if (std::signbit(v) != negative)
      return false;
   return overflow ? std::isinf(v) : v == T(0);
}

struct FiniteCase {
   const char* input;
   std::chars_format fmt;
   std::errc ec;
   std::ptrdiff_t consumed;
   long double value; // exactly representable in float
};

constexpr auto general = std::chars_format::general;
constexpr auto fixed = std::chars_format::fixed;
constexpr auto scientific = std::chars_format::scientific;
constexpr auto hex = std::chars_format::hex;
constexpr std::errc ok{};
constexpr std::errc invalid = std::errc::invalid_argument;
constexpr std::errc outOfRange = std::errc::result_out_of_range;

const FiniteCase finiteCases[] = {
   {"1.5", general, ok, 3, 1.5L},
   {"-0", general, ok, 2, -0.0L},
   {"1e10", general, ok, 4, 1e10L},
   {".5", general, ok, 2, 0.5L},
   {"5.", general, ok, 2, 5.0L},
   {"12.5e-1", general, ok, 7, 1.25L},
   {"1.5abc", general, ok, 3, 1.5L},
   {"0x10", general, ok, 1, 0.0L},
   {"1e", general, ok, 1, 1.0L},
   {"1e+", general, ok, 1, 1.0L},
   {"1E2", general, ok, 3, 100.0L},
   {"", general, invalid, 0, 0.0L},
   {".", general, invalid, 0, 0.0L},
   {"-", general, invalid, 0, 0.0L},
   {"-.", general, invalid, 0, 0.0L},
   {"e5", general, invalid, 0, 0.0L},
   {" 1", general, invalid, 0, 0.0L},
   {"+1", general, invalid, 0, 0.0L},
   {"x", general, invalid, 0, 0.0L},
   {"1e5", fixed, ok, 1, 1.0L},
   {"1.25", fixed, ok, 4, 1.25L},
   {"-2.5e", fixed, ok, 4, -2.5L},
   {"1.5", scientific, invalid, 0, 0.0L},
   {"1.5e", scientific, invalid, 0, 0.0L},
   {"1.5e2", scientific, ok, 5, 150.0L},
   {"1.5E+2", scientific, ok, 6, 150.0L},
   {"1.8p1", hex, ok, 5, 3.0L},
   {"-a", hex, ok, 2, -10.0L},
   {"A.8", hex, ok, 3, 10.5L},
   {"0x1", hex, ok, 1, 0.0L},
   {"1p", hex, ok, 1, 1.0L},
   {"1P-1", hex, ok, 4, 0.5L},
   {"g", hex, invalid, 0, 0.0L},
};

} // namespace

TEST_CASE("FromChars integers", "[FromChars]")
{
   int i = 0;
   CHECK(MM::FromChars(std::string_view("123"), i).ec == std::errc{});
   CHECK(i == 123);
   CHECK(MM::FromChars(std::string_view("-42"), i).ec == std::errc{});
   CHECK(i == -42);
   CHECK(MM::FromChars(std::string_view("ff"), i, 16).ec == std::errc{});
   CHECK(i == 255);
   CHECK(MM::FromChars(std::string_view("+1"), i).ec ==
      std::errc::invalid_argument);

   unsigned u = 7;
   CHECK(MM::FromChars(std::string_view("-1"), u).ec ==
      std::errc::invalid_argument);
   CHECK(u == 7);

   const std::string s = "42abc";
   long l = 0;
   const auto r = MM::FromChars(s.data(), s.data() + s.size(), l);
   CHECK(r.ec == std::errc{});
   CHECK(r.ptr == s.data() + 2);
   CHECK(l == 42);
}

TEMPLATE_TEST_CASE("FromChars finite values and syntax", "[FromChars]",
   float, double, long double)
{
   const Impl impl = GENERATE(from_range(ImplsToTest()));
   for (const auto& c : finiteCases) {
      INFO(ImplName(impl) << " \"" << c.input << "\" fmt "
         << static_cast<int>(c.fmt));
      const auto p = Parse<TestType>(impl, c.input, c.fmt);
      CHECK(p.ec == c.ec);
      CHECK(p.consumed == c.consumed);
      if (c.ec == std::errc{}) {
         CHECK(p.value == static_cast<TestType>(c.value));
         CHECK(std::signbit(p.value) == std::signbit(c.value));
      } else {
         CHECK(p.value == kSentinel<TestType>);
      }
   }
}

TEMPLATE_TEST_CASE("FromChars infinity and NaN", "[FromChars]",
   float, double, long double)
{
   const Impl impl = GENERATE(from_range(ImplsToTest()));
   const auto fmt = GENERATE(general, fixed, scientific, hex);
   INFO(ImplName(impl) << " fmt " << static_cast<int>(fmt));

   struct Case {
      const char* input;
      std::ptrdiff_t consumed;
      bool isNaN;
      bool negative;
   };
   const Case cases[] = {
      {"inf", 3, false, false},
      {"INF", 3, false, false},
      {"-infinity", 9, false, true},
      {"InFiNiTy", 8, false, false},
      {"infin", 3, false, false},
      {"nan", 3, true, false},
      {"-nan", 4, true, true},
      {"NaN(abc_1)", 10, true, false},
      {"nan()", 5, true, false},
      {"nan(", 3, true, false},
      {"nan(a b)", 3, true, false},
   };
   for (const auto& c : cases) {
      INFO(c.input);
      const auto p = Parse<TestType>(impl, c.input, fmt);
      CHECK(p.ec == std::errc{});
      CHECK(p.consumed == c.consumed);
      if (c.isNaN) {
         CHECK(std::isnan(p.value));
      } else {
         CHECK(std::isinf(p.value));
         CHECK(std::signbit(p.value) == c.negative);
      }
   }
}

TEST_CASE("FromChars double out of range", "[FromChars]")
{
   const Impl impl = GENERATE(from_range(ImplsToTest()));
   INFO(ImplName(impl));

   auto p = Parse<double>(impl, "1e400");
   CHECK(p.ec == outOfRange);
   CHECK(p.consumed == 5);
   CHECK(IsAllowedOutOfRangeValue(p.value, true, false));

   p = Parse<double>(impl, "-1e400");
   CHECK(p.ec == outOfRange);
   CHECK(p.consumed == 6);
   CHECK(IsAllowedOutOfRangeValue(p.value, true, true));

   p = Parse<double>(impl, "1e-400");
   CHECK(p.ec == outOfRange);
   CHECK(p.consumed == 6);
   CHECK(IsAllowedOutOfRangeValue(p.value, false, false));

   p = Parse<double>(impl, "-1e-400");
   CHECK(p.ec == outOfRange);
   CHECK(p.consumed == 7);
   CHECK(IsAllowedOutOfRangeValue(p.value, false, true));

   p = Parse<double>(impl, "4.9e-324");
   CHECK(p.ec == std::errc{});
   CHECK(p.value > 0.0);

   p = Parse<double>(impl, "0e-400");
   CHECK(p.ec == std::errc{});
   CHECK(p.value == 0.0);
}

TEST_CASE("FromChars float out of range", "[FromChars]")
{
   const Impl impl = GENERATE(from_range(ImplsToTest()));
   INFO(ImplName(impl));

   auto p = Parse<float>(impl, "1e39");
   CHECK(p.ec == outOfRange);
   CHECK(p.consumed == 4);
   CHECK(IsAllowedOutOfRangeValue(p.value, true, false));

   p = Parse<float>(impl, "1e-50");
   CHECK(p.ec == outOfRange);
   CHECK(IsAllowedOutOfRangeValue(p.value, false, false));

   p = Parse<float>(impl, "1e-40");
   CHECK(p.ec == std::errc{});
   CHECK(p.value > 0.0f);
}

TEST_CASE("FromChars does not read past last", "[FromChars]")
{
   const std::string s = "1.57";
   double d = 0.0;
   const auto r = MM::FromChars(std::string_view(s.data(), 3), d);
   CHECK(r.ec == std::errc{});
   CHECK(r.ptr == s.data() + 3);
   CHECK(d == 1.5);

   d = 0.0;
   CHECK(MM::FromChars("2.5", d).ec == std::errc{});
   CHECK(d == 2.5);
}

TEMPLATE_TEST_CASE("FromChars long input", "[FromChars]",
   float, double, long double)
{
   const Impl impl = GENERATE(from_range(ImplsToTest()));
   INFO(ImplName(impl));

   const std::string longInput = "0." + std::string(200, '0') + "1e201";
   auto p = Parse<TestType>(impl, longInput);
   CHECK(p.ec == std::errc{});
   CHECK(p.consumed == static_cast<std::ptrdiff_t>(longInput.size()));
   CHECK(p.value == TestType(1));

   // Around the fallback's fixed buffer size
   for (std::size_t len = 124; len <= 130; ++len) {
      const std::string dec = "1." + std::string(len - 2, '0');
      INFO("dec length " << len);
      p = Parse<TestType>(impl, dec);
      CHECK(p.ec == std::errc{});
      CHECK(p.consumed == static_cast<std::ptrdiff_t>(len));
      CHECK(p.value == TestType(1));

      const std::string hexInput = "-1." + std::string(len - 3, '0');
      INFO("hex length " << len);
      p = Parse<TestType>(impl, hexInput, hex);
      CHECK(p.ec == std::errc{});
      CHECK(p.consumed == static_cast<std::ptrdiff_t>(len));
      CHECK(p.value == TestType(-1));
   }
}

TEST_CASE("FromChars preserves errno", "[FromChars]")
{
   const Impl impl = GENERATE(from_range(ImplsToTest()));
   INFO(ImplName(impl));

   errno = 12345;
   CHECK(Parse<double>(impl, "1e400").ec == outOfRange);
   CHECK(errno == 12345);
   CHECK(Parse<double>(impl, "1.5").ec == std::errc{});
   CHECK(errno == 12345);
   errno = 0;
}

TEST_CASE("FromChars ignores global locale", "[FromChars]")
{
   const std::string saved = std::setlocale(LC_NUMERIC, nullptr);
   bool commaLocale = false;
   for (const char* name : {"de_DE.UTF-8", "de_DE", "fr_FR.UTF-8", "fr_FR"}) {
      if (std::setlocale(LC_NUMERIC, name) != nullptr &&
            std::string(std::localeconv()->decimal_point) == ",") {
         commaLocale = true;
         break;
      }
   }
   if (!commaLocale) {
      std::setlocale(LC_NUMERIC, saved.c_str());
      SKIP("No locale with comma decimal point available");
   }

   CHECK(std::strtod("1,5", nullptr) == 1.5);

   for (Impl impl : ImplsToTest()) {
      INFO(ImplName(impl));
      const auto p = Parse<double>(impl, "1.5");
      CHECK(p.ec == std::errc{});
      CHECK(p.consumed == 3);
      CHECK(p.value == 1.5);

      const auto q = Parse<double>(impl, "1,5");
      CHECK(q.consumed == 1);
      CHECK(q.value == 1.0);
   }

   std::setlocale(LC_NUMERIC, saved.c_str());
}

#ifdef MMDEVICE_FROMCHARS_HAVE_STRTOD_L

TEMPLATE_TEST_CASE("FromChars fallback matches native std::from_chars",
   "[FromChars]", float, double, long double)
{
   if constexpr (!MM::internal::kNativeFloatFromChars<TestType>) {
      SKIP("No native std::from_chars for this type");
   } else {
      const char* const inputs[] = {
         "", "-", ".", "-.", "+1", " 1", "x", "e", "p",
         "0", "-0", "1", "-1", "1.5", ".5", "5.", "0.1", "3.14159265358979",
         "1e", "1e+", "1e-", "1e5", "1E5", "1e+5", "1e-5", "1.5e2x",
         "1p", "1p3", "1.8p1", "1P-1", "a", "-a.8", "ABCDEF", "g",
         "0x1", "0x1p3", "-0x1.8p1", "0X10",
         "1e400", "-1e400", "1e-400", "1e39", "1e-40", "1e-50",
         "4.9e-324", "2.5e-324", "1e5000", "1p5000", "1p-5000",
         "inf", "-inf", "INFINITY", "infin", "nan", "-nan", "nan(1_a)",
         "nan(", "nan(a b)", "nanx", "in", "na",
         "123456789012345678901234567890",
         "0.000000000000000000000000000001",
         "1.00000000000000011102230246251565404236316680908203125",
         "1.00000005960464477539062500000000000000000000000001",
      };
      for (const char* input : inputs) {
         for (const auto fmt : {general, fixed, scientific, hex}) {
            INFO("\"" << input << "\" fmt " << static_cast<int>(fmt));
            const auto n = Parse<TestType>(Impl::Public, input, fmt);
            const auto f = Parse<TestType>(Impl::Fallback, input, fmt);
            CHECK(f.ec == n.ec);
            CHECK(f.consumed == n.consumed);
            if (n.ec == outOfRange)
               continue; // value is unspecified
            if (std::isnan(n.value)) {
               CHECK(std::isnan(f.value));
            } else {
               CHECK(f.value == n.value);
               CHECK(std::signbit(f.value) == std::signbit(n.value));
            }
         }
      }
   }
}

#endif
