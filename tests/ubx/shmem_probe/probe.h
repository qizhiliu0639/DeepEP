#pragma once
#include <cstdint>

constexpr uint64_t kProbeHeapBytes = 64ULL << 20;
constexpr uint64_t kProbeAllocationBytes = 4ULL << 20;
constexpr uint64_t kProbeDestination = 1ULL << 20;
constexpr uint64_t kProbeStaging = 2ULL << 20;
constexpr uint32_t kProbeReadBytes = 32768;

// Single AIV/QP; no receiver loop, device barrier or clock calibration.
void launch_shmem_probe(void* stream, uint8_t* heap, uint32_t rank,
                        uint32_t bytes, uint32_t mode);
