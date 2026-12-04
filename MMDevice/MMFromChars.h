///////////////////////////////////////////////////////////////////////////////
// PROJECT:       Micro-Manager
// SUBSYSTEM:     MMDevice
//-----------------------------------------------------------------------------
// COPYRIGHT:     2026, Board of Regents of the University of Wisconsin System
//
// LICENSE:       This file is distributed under the BSD license.
//                License text is included with the source distribution.
//
//                This file is distributed in the hope that it will be useful,
//                but WITHOUT ANY WARRANTY; without even the implied warranty
//                of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
//
//                IN NO EVENT SHALL THE COPYRIGHT OWNER OR
//                CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
//                INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES.

#pragma once

// MMDevice itself is C++14; MM::FromChars() is available only to code
// compiled as C++17 or later (MMDEVICE_HAVE_FROMCHARS is then defined).

#if defined(_MSVC_LANG)
#  define MMDEVICE_FROMCHARS_CPLUSPLUS _MSVC_LANG
#else
#  define MMDEVICE_FROMCHARS_CPLUSPLUS __cplusplus
#endif

#if MMDEVICE_FROMCHARS_CPLUSPLUS >= 201703L && defined(__has_include)
#  if __has_include(<charconv>)
#    define MMDEVICE_HAVE_FROMCHARS 1
#  endif
#endif

#undef MMDEVICE_FROMCHARS_CPLUSPLUS

#ifdef MMDEVICE_HAVE_FROMCHARS

#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>

// libc++ (through at least LLVM 22) lacks long double, and before LLVM 20 (or
// before macOS 26 on Apple) also float and double.
#if defined(_LIBCPP_VERSION)
#  if _LIBCPP_VERSION >= 200000 && \
      defined(_LIBCPP_AVAILABILITY_HAS_FROM_CHARS_FLOATING_POINT)
#    if _LIBCPP_AVAILABILITY_HAS_FROM_CHARS_FLOATING_POINT
#      define MMDEVICE_FROMCHARS_NATIVE_FLOAT 1
#      define MMDEVICE_FROMCHARS_NATIVE_DOUBLE 1
#    endif
#  endif
#  if defined(__cpp_lib_to_chars)
#    define MMDEVICE_FROMCHARS_NATIVE_LONG_DOUBLE 1
#  endif
#elif defined(__cpp_lib_to_chars)
#  define MMDEVICE_FROMCHARS_NATIVE_FLOAT 1
#  define MMDEVICE_FROMCHARS_NATIVE_DOUBLE 1
#  define MMDEVICE_FROMCHARS_NATIVE_LONG_DOUBLE 1
#endif

#ifndef _WIN32
#  define MMDEVICE_FROMCHARS_HAVE_STRTOD_L 1
#  include <locale.h>
#  include <stdlib.h>
#  if defined(__APPLE__) || defined(__FreeBSD__) || defined(__NetBSD__) || \
      defined(__OpenBSD__) || defined(__DragonFly__)
#    include <xlocale.h>
#  endif
#endif

namespace MM {
namespace internal {

template <typename T>
inline constexpr bool kIsStandardFloat = std::is_same_v<T, float> ||
   std::is_same_v<T, double> || std::is_same_v<T, long double>;

template <typename T> inline constexpr bool kNativeFloatFromChars = false;
#ifdef MMDEVICE_FROMCHARS_NATIVE_FLOAT
template <> inline constexpr bool kNativeFloatFromChars<float> = true;
#endif
#ifdef MMDEVICE_FROMCHARS_NATIVE_DOUBLE
template <> inline constexpr bool kNativeFloatFromChars<double> = true;
#endif
#ifdef MMDEVICE_FROMCHARS_NATIVE_LONG_DOUBLE
template <> inline constexpr bool kNativeFloatFromChars<long double> = true;
#endif

#ifdef MMDEVICE_FROMCHARS_HAVE_STRTOD_L

inline bool FromCharsIsDecDigit(char c) { return c >= '0' && c <= '9'; }

inline bool FromCharsIsHexDigit(char c)
{
   return FromCharsIsDecDigit(c) || (c >= 'a' && c <= 'f') ||
      (c >= 'A' && c <= 'F');
}

inline bool FromCharsIsAlnumOrUnderscore(char c)
{
   return FromCharsIsDecDigit(c) || (c >= 'a' && c <= 'z') ||
      (c >= 'A' && c <= 'Z') || c == '_';
}

// lit must be lowercase
inline bool FromCharsStartsWithIgnoringCase(const char* p, const char* last,
   const char* lit)
{
   for (; *lit != '\0'; ++p, ++lit) {
      if (p == last)
         return false;
      char c = *p;
      if (c >= 'A' && c <= 'Z')
         c = static_cast<char>(c - 'A' + 'a');
      if (c != *lit)
         return false;
   }
   return true;
}

struct FromCharsScanResult {
   std::size_t len; // 0 if no match
   bool isInfOrNaN;
};

// Find the longest prefix matching the std::from_chars() pattern.
inline FromCharsScanResult ScanFloat(const char* first, const char* last,
   std::chars_format fmt)
{
   const char* p = first;
   if (p != last && *p == '-')
      ++p;

   if (FromCharsStartsWithIgnoringCase(p, last, "inf")) {
      p += 3;
      if (FromCharsStartsWithIgnoringCase(p, last, "inity"))
         p += 5;
      return {static_cast<std::size_t>(p - first), true};
   }
   if (FromCharsStartsWithIgnoringCase(p, last, "nan")) {
      p += 3;
      if (p != last && *p == '(') {
         const char* q = p + 1;
         while (q != last && FromCharsIsAlnumOrUnderscore(*q))
            ++q;
         if (q != last && *q == ')')
            p = q + 1;
      }
      return {static_cast<std::size_t>(p - first), true};
   }

   const bool hex = fmt == std::chars_format::hex;
   const auto isDigit = hex ? FromCharsIsHexDigit : FromCharsIsDecDigit;
   std::size_t nDigits = 0;
   while (p != last && isDigit(*p)) {
      ++p;
      ++nDigits;
   }
   if (p != last && *p == '.') {
      ++p;
      while (p != last && isDigit(*p)) {
         ++p;
         ++nDigits;
      }
   }
   if (nDigits == 0)
      return {0, false};

   // Returns pointer past the exponent, or nullptr if there isn't one.
   const auto scanExponent = [last](const char* q, char marker) -> const char* {
      if (q == last || (*q != marker && *q != marker - 'a' + 'A'))
         return nullptr;
      ++q;
      if (q != last && (*q == '+' || *q == '-'))
         ++q;
      if (q == last || !FromCharsIsDecDigit(*q))
         return nullptr;
      while (q != last && FromCharsIsDecDigit(*q))
         ++q;
      return q;
   };

   if (hex) {
      if (const char* q = scanExponent(p, 'p'))
         p = q;
   } else {
      const bool sci = (fmt & std::chars_format::scientific) ==
         std::chars_format::scientific;
      const bool fix = (fmt & std::chars_format::fixed) ==
         std::chars_format::fixed;
      if (sci) {
         if (const char* q = scanExponent(p, 'e'))
            p = q;
         else if (!fix)
            return {0, false};
      }
   }
   return {static_cast<std::size_t>(p - first), false};
}

inline locale_t FromCharsCNumericLocale()
{
   static const locale_t loc =
      newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(0));
   return loc;
}

template <typename T>
std::from_chars_result FromCharsFallback(const char* first, const char* last,
   T& value, std::chars_format fmt)
{
   static_assert(kIsStandardFloat<T>);

   const FromCharsScanResult scan = ScanFloat(first, last, fmt);
   if (scan.len == 0)
      return {first, std::errc::invalid_argument};
   const char* const matchEnd = first + scan.len;

   const locale_t loc = FromCharsCNumericLocale();
   if (loc == static_cast<locale_t>(0))
      return {first, std::errc::not_enough_memory};

   const bool addHexPrefix = fmt == std::chars_format::hex && !scan.isInfOrNaN;
   const std::size_t bufLen = scan.len + (addHexPrefix ? 2 : 0);

   char smallBuf[128];
   std::string largeBuf;
   char* buf = smallBuf;
   if (bufLen + 1 > sizeof(smallBuf)) {
      largeBuf.resize(bufLen);
      buf = largeBuf.data();
   }

   char* out = buf;
   const char* in = first;
   if (*in == '-')
      *out++ = *in++;
   if (addHexPrefix) {
      *out++ = '0';
      *out++ = 'x';
   }
   const std::size_t rest = static_cast<std::size_t>(matchEnd - in);
   std::memcpy(out, in, rest);
   out[rest] = '\0';

   const int savedErrno = errno;
   errno = 0;
   char* end = nullptr;
   T result;
   if constexpr (std::is_same_v<T, float>)
      result = strtof_l(buf, &end, loc);
   else if constexpr (std::is_same_v<T, double>)
      result = strtod_l(buf, &end, loc);
   else
      result = strtold_l(buf, &end, loc);
   const bool rangeError = errno == ERANGE;
   errno = savedErrno;

   if (end != buf + bufLen)
      return {first, std::errc::invalid_argument};
   if (rangeError && (std::isinf(result) || result == T(0)))
      return {matchEnd, std::errc::result_out_of_range};
   value = result;
   return {matchEnd, std::errc{}};
}

#endif // MMDEVICE_FROMCHARS_HAVE_STRTOD_L

template <typename T>
inline constexpr bool kIsFromCharsInteger =
   std::is_integral_v<T> && !std::is_same_v<std::remove_cv_t<T>, bool>;

} // namespace internal

/**
 * Parse an integer; same as std::from_chars().
 *
 * Only available in C++17 or later.
 */
template <typename T,
   std::enable_if_t<internal::kIsFromCharsInteger<T>, int> = 0>
std::from_chars_result FromChars(const char* first, const char* last,
   T& value, int base = 10)
{
   return std::from_chars(first, last, value, base);
}

/**
 * Parse a floating-point number; same as std::from_chars().
 *
 * Only available in C++17 or later.
 *
 * Like std::from_chars(), this is independent of the current locale. Unlike
 * std::from_chars(), this is available for float, double, and long double
 * even with standard libraries that do not support them (such as libc++
 * before LLVM 20 or macOS 26), except on Windows.
 *
 * On std::errc::result_out_of_range, value is unspecified: it may be left
 * unmodified (as the standard specifies) or set to +/-infinity or zero (as
 * libc++ does).
 */
// Deliberately not normalized, so that replacing this with std::from_chars()
// in the future does not change behavior.
template <typename T,
   std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
std::from_chars_result FromChars(const char* first, const char* last,
   T& value, std::chars_format fmt = std::chars_format::general)
{
   if constexpr (internal::kNativeFloatFromChars<T> ||
         !internal::kIsStandardFloat<T>) {
      // Extended floating-point types (e.g., std::float16_t) are supported
      // only if the standard library supports them.
      return std::from_chars(first, last, value, fmt);
   } else {
#ifdef MMDEVICE_FROMCHARS_HAVE_STRTOD_L
      return internal::FromCharsFallback(first, last, value, fmt);
#else
      static_assert(internal::kNativeFloatFromChars<T>,
         "MM::FromChars: floating-point from_chars is not available with "
         "this standard library, and there is no fallback on this platform");
      return {first, std::errc::not_supported};
#endif
   }
}

/**
 * Parse an integer from a string_view; ptr of result points into sv.
 *
 * Only available in C++17 or later.
 */
template <typename T,
   std::enable_if_t<internal::kIsFromCharsInteger<T>, int> = 0>
std::from_chars_result FromChars(std::string_view sv, T& value,
   int base = 10)
{
   return FromChars(sv.data(), sv.data() + sv.size(), value, base);
}

/**
 * Parse a floating-point number from a string_view; ptr of result points into
 * sv. See the pointer-range overload for details.
 *
 * Only available in C++17 or later.
 */
template <typename T,
   std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
std::from_chars_result FromChars(std::string_view sv, T& value,
   std::chars_format fmt = std::chars_format::general)
{
   return FromChars(sv.data(), sv.data() + sv.size(), value, fmt);
}

} // namespace MM

#endif // MMDEVICE_HAVE_FROMCHARS
