#include <catch2/catch_all.hpp>

#include "MMFromChars.h"

TEST_CASE("MMFromChars.h is empty before C++17", "[FromChars]")
{
#ifdef MMDEVICE_HAVE_FROMCHARS
   FAIL("MMDEVICE_HAVE_FROMCHARS defined in C++14 build");
#endif
   SUCCEED();
}
