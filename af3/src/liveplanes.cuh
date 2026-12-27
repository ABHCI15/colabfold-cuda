// The planes of a triangle multiplication that are contracted (liveunits.cuh orders them), by the triangle's name. All C of them where
// nothing was ordered: every model but AF3's wide ones, and the ports that take these kernels without liveunits.cuh (AF2, RFD4P).
#pragma once
#include <map>
#include <string>
#ifndef LF_TLS
#define LF_TLS
#endif
namespace live {
struct PlaneCount { int padded, products; };
inline LF_TLS std::map<std::string, PlaneCount> PLANES;
inline int planes(const std::string& pre, int C) {
  auto it = PLANES.find(pre);
  return it == PLANES.end() ? C : it->second.padded;
}
inline int products(const std::string& pre, int C) {
  auto it = PLANES.find(pre);
  return it == PLANES.end() ? C : it->second.products;
}
}  // namespace live
