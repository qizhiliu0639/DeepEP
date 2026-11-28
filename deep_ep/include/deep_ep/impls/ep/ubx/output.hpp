// Copyright (c) 2026, Lu Lu
// Dispatch-only output contract consumed by receiver CopyoutBatch. Each IO
// writes opaque payload/scales and initializes unsupported Combine metadata.
#pragma once
#include <deep_ep/impls/ep/ubx/planning/tasks.hpp>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_OUTPUT_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_OUTPUT_INLINE inline
#endif
namespace deep_ep::ubx {
template<class IO>
DEEPEP_UBX_OUTPUT_INLINE void CopyDispatchOutput(IO& io, const planning::ReceiveTask& task,
                                                uint32_t slot) {
    io.CopyHidden(task.outputRow, slot);
    io.CopyScales(task.outputRow, slot);
    io.WriteIdentity(task.outputRow, task.sourceRank, task.sourceToken, task.topkIndex);
    io.InitializeCombineMetadata(task.outputRow);
}
} // namespace deep_ep::ubx
#undef DEEPEP_UBX_OUTPUT_INLINE
