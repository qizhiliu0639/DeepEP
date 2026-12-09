#pragma once
#include <cstdint>
namespace deep_ep::ep16_token {
constexpr uint32_t kAbi=1,kRanks=16,kCores=56,kFmCores=21,kClosCores=6,kComputeFirst=27,kHidden=3584,kRowBytes=7168;
constexpr uint32_t kUbBytes=192*1024,kMaxTasksPerCore=512,kMaxSendsPerCore=16384;
struct alignas(32) Config {
 uint32_t abi,rank,capacity,bs,sendCount,taskCount,flagsCount,reserved;
 uint64_t bankBytes,controlOffset,reserved64[6];
};
struct alignas(32) Send {
 uint64_t destination,source,localReady,remoteReady;
 uint32_t peer,sourceIsStage,owner,lane,reserved[4];
};
struct alignas(32) Input {
 uint64_t address,ready;
 float weight;uint32_t local,reserved[2];
};
struct alignas(32) Task {
 Input inputs[8];
 uint64_t destination,localReady;
 uint32_t count,owner,final,token,reserved[8];
};
struct alignas(32) Range {uint32_t sendBegin,sendCount,taskBegin,taskCount,reserved[4];};
static_assert(sizeof(Config)==96 && sizeof(Send)==64 && sizeof(Input)==32 && sizeof(Task)==320 && sizeof(Range)==32);
} // namespace deep_ep::ep16_token
