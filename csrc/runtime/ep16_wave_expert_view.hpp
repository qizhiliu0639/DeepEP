#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
namespace deepep::wave_host {
// Tensor storage retains this lease, including through aliases/views.
struct ExpertViewLease {
 std::shared_ptr<std::atomic<uint32_t>> count;
 explicit ExpertViewLease(std::shared_ptr<std::atomic<uint32_t>> value):count(std::move(value)){++*count;}
 ~ExpertViewLease(){--*count;}
};
inline uint64_t ExpertViewBytes(uint64_t rows,uint64_t required,uint64_t capacity){
 const uint64_t end=std::min<uint64_t>(capacity,4ULL<<30);
 if(rows>65536 || required>end || rows*7168>end-required)
  throw std::invalid_argument("Registered expert view exceeds workspace source region");
 return rows*7168;
}
} // namespace deepep::wave_host
