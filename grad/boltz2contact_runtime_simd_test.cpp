// Four-rounding-mode 0-ULP parity test for runtime AVX-512F/AVX2 dispatch in grad/boltz2contact.h.
#include "boltz2contact.h"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
b2contact::Token makeTok(int asym, int res, int mol, double cx, double cy, double cz, int nAtoms, std::mt19937& rng) {
  b2contact::Token t;
  t.asym = asym; t.res = res; t.mol = mol; t.resolved = true;
  std::uniform_real_distribution<float> off(-2.2f, 2.2f);
  t.atoms.resize((size_t)nAtoms);
  for (int a = 0; a < nAtoms; ++a)
    t.atoms[(size_t)a] = {(float)cx + off(rng), (float)cy + off(rng), (float)cz + off(rng)};
  return t;
}

std::vector<b2contact::Token> makeComplex(int nChains, int tokPerChain, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<b2contact::Token> T;
  T.reserve((size_t)nChains * (size_t)tokPerChain);
  for (int c = 0; c < nChains; ++c) {
    const int mol = (c == nChains - 1 && nChains > 1) ? b2contact::NONPOLYMER : b2contact::PROTEIN;
    const int nA = (mol == b2contact::NONPOLYMER) ? 1 : 9;
    for (int r = 0; r < tokPerChain; ++r) {
      double ang = 0.25 * (double)r + 1.3 * (double)c;
      double rad = 6.0 + 4.0 * (double)c;
      T.push_back(makeTok(c, r, mol, rad * std::cos(ang), rad * std::sin(ang), 1.8 * (double)r, nA, rng));
    }
  }
  return T;
}

// Reference scalar exact distance helpers matching Boltz-2 spec.
bool refWithin32(const b2contact::Token& a, const b2contact::Token& b, double cutoff) {
  for (const auto& pa : a.atoms) {
    for (const auto& pb : b.atoms) {
      const float dx = pa[0] - pb[0], dy = pa[1] - pb[1], dz = pa[2] - pb[2];
      const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (d < cutoff) return true;
    }
  }
  return false;
}
}  // namespace

int main() {
  const int modes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
  const char* names[4] = {"NEAREST", "TOWARDZERO", "UPWARD", "DOWNWARD"};
  int diffs = 0;
  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) {
      std::fprintf(stderr, "Cannot set rounding mode %s\n", names[mi]);
      return 1;
    }
    // Only the last unpadded point may pass. Check strict equality, both
    // neighbors of the cutoff, and the eight-lane tail after a full vector.
    const auto edge = b2contact::detail::CutEnv::make(8.0);
    for (int n : {2, 7, 8, 9, 15, 16, 17, 23, 24, 25}) {
      const int pad = (n + 7) & ~7;
      std::vector<float> x(8 + pad, 12.f), y(8 + pad, 0.f), z(8 + pad, 0.f);
      std::fill_n(x.begin(), 8, 0.f);
      for (float last : {std::nextafter(8.f, 0.f), 8.f, std::nextafter(8.f, 9.f)}) {
        std::fill(x.begin() + 8 + n - 1, x.end(), last);
        const bool got32 = b2contact::detail::within32FiniteSoA(
            x.data(), y.data(), z.data(), 0, 1, 8, 8, n, pad, edge);
        const bool got64 = b2contact::detail::within64FiniteSoA(
            x.data(), y.data(), z.data(), 8, n, pad, 0, 1, 8, edge);
        // Directed rounding of the square and sqrt can turn a float
        // immediately below eight into a distance of exactly eight.
        const std::array<float, 3> origin{}, end{last, 0.f, 0.f};
        const bool want32 = b2contact::dist32(origin, end) < edge.cutoff;
        const bool want64 = b2contact::dist64(origin, end) < edge.cutoff;
        if (got32 != want32 || got64 != want64) {
          std::fprintf(stderr, "DIFF edge mode=%s n=%d last=%a f32=%d f64=%d\n",
                       names[mi], n, (double)last, got32, got64);
          ++diffs;
        }
      }
    }
    for (uint32_t s = 1; s <= 12; ++s) {
      const auto T = makeComplex(s % 2 == 0 ? 1 : 4, 48, s * 17u);
      b2contact::Options opt;
      opt.pocketProp = 0.5;
      opt.contactProp = 0.5;
      opt.cutoffMin = 4.0;
      opt.cutoffMax = 20.0;
      std::mt19937_64 g1(s * 999u + (uint32_t)mi);
      auto r1 = b2contact::engineRng(g1);
      const auto out = b2contact::sample(T, opt, r1);
      if (out.cls.size() != T.size() * T.size() || out.thr.size() != T.size() * T.size()) ++diffs;
      // Spot-check exact within32FiniteSoA vs refWithin32 on boundary distances!
      const b2contact::detail::CutEnv E = b2contact::detail::CutEnv::make(8.0);
      b2contact::detail::SoaBoxes boxes;
      std::vector<float> ax, ay, az;
      for (size_t i = 0; i < T.size(); ++i) {
        const int off = (int)ax.size();
        const int len = (int)T[i].atoms.size();
        const int pad = (len + 7) & ~7;
        for (int k = 0; k < pad; ++k) {
          const auto& pt = T[i].atoms[(size_t)std::min(k, len - 1)];
          ax.push_back(pt[0]); ay.push_back(pt[1]); az.push_back(pt[2]);
        }
        boxes.push({}, (int)i, off, len, pad, T[i].res);
      }
      for (size_t i = 0; i < 16 && i < T.size(); ++i) {
        for (size_t j = i + 1; j < 24 && j < T.size(); ++j) {
          const bool got = b2contact::detail::within32FiniteSoA(
              ax.data(), ay.data(), az.data(),
              boxes.aOff[i], boxes.aLen[i], boxes.aPad[i],
              boxes.aOff[j], boxes.aLen[j], boxes.aPad[j], E);
          const bool want = refWithin32(T[i], T[j], 8.0);
          if (got != want) {
            std::fprintf(stderr, "DIFF mode=%s s=%u i=%zu j=%zu got=%d want=%d\n", names[mi], s, i, j, got, want);
            ++diffs;
          }
        }
      }
    }
  }
  std::fesetround(FE_TONEAREST);
  std::printf("BOLTZ2CONTACT_4RM DIFFS=%d\n", diffs);
  return diffs ? 1 : 0;
}
