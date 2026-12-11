// SPDX-License-Identifier: MIT
// Includes every public header through the umbrella and runs one transform,
// so a header left out of the install, or a symbol left out of the library,
// fails here rather than in a user's build.
#include <complex>
#include <cstdio>
#include <vector>

#include "sig/sig.hpp"

auto main() -> int
{
  auto plan = sig::create<sig::fft_plan_t<float>>(std::size_t{12});
  if (!plan)
  {
    return 1;
  }
  std::vector<std::complex<float>> x(12, {1.0F, 0.0F});
  std::vector<std::complex<float>> y(12);
  if (!plan->forward(x, y))
  {
    return 1;
  }
  // A constant input transforms to N at bin 0 and zero elsewhere.
  if (std::abs(y[0] - std::complex<float>{12.0F, 0.0F}) > 1e-4F || std::abs(y[5]) > 1e-4F)
  {
    return 1;
  }
  std::printf("sigcpp %d.%d.%d installed and working\n", sig::VERSION.major, sig::VERSION.minor, sig::VERSION.patch);
  return 0;
}
