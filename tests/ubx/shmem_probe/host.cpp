// Diagnostic only: uses the installed SHMEM allocator and transport unchanged.
#include "probe.h"
#include <cstdio>
#include <cstring>
#include <acl/acl.h>
#include <shmem.h>

namespace {
uint8_t* heap = nullptr;
aclrtStream stream = nullptr;
uint32_t rank_id = 0;
int report(int code, const char* phase) {
    std::fprintf(stderr, "[SHMEM_PROBE] phase=%s status=%d\n", phase, code);
    if (code) {
        const char* detail = aclGetRecentErrMsg();
        if (detail) std::fprintf(stderr, "[SHMEM_PROBE] recent_error=%s\n", detail);
    }
    std::fflush(stderr);
    return code;
}
}
extern "C" int probe_init(uint32_t rank, const char* endpoint) {
    if (rank > 1 || !endpoint || heap) return -1;
    aclshmemx_init_attr_t attr{};
    aclshmemx_uniqueid_t uid{};
    if (std::strlen(endpoint) >= sizeof(attr.ip_port)) return -1;
    attr.my_pe = rank;
    attr.n_pes = 2;
    attr.local_mem_size = kProbeHeapBytes;
    std::strcpy(attr.ip_port, endpoint);
    attr.comm_args = &uid;
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_ROCE;
    attr.option_attr.shm_init_timeout = 30;
    attr.option_attr.shm_create_timeout = 30;
    attr.option_attr.control_operation_timeout = 30;
    int rc = report(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 1), "set_qp_num");
    if (rc) return rc;
    rc = report(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), "init");
    if (rc) return rc;
    heap = static_cast<uint8_t*>(aclshmem_align(512, kProbeAllocationBytes));
    if (!heap) return report(-1, "allocation");
    rank_id = rank;
    rc = report(aclrtMemset(heap, kProbeAllocationBytes, 0, kProbeAllocationBytes), "clear_heap");
    if (rc) return rc;
    return report(aclrtCreateStream(&stream), "create_stream");
}
extern "C" int probe_prepare(const void* source, uint32_t bytes) {
    if (!heap || !source || bytes > 16384) return -1;
    int rc = report(aclrtMemcpy(heap + rank_id * 1024ULL, bytes, source, bytes,
                              ACL_MEMCPY_HOST_TO_DEVICE), "prepare_source");
    if (rc) return rc;
    return report(aclrtMemset(heap + kProbeDestination, kProbeReadBytes, 0,
                             kProbeReadBytes), "clear_destination");
}
extern "C" int probe_run(uint32_t bytes, uint32_t mode) {
    if (!heap || !stream || mode > 3 || (bytes != 512 && bytes != 4096 && bytes != 8192)) return -1;
    report(0, "launch_enter");
    launch_shmem_probe(stream, heap, rank_id, bytes, mode);
    report(0, "stream_wait_enter");
    return report(aclrtSynchronizeStream(stream), "stream_wait_return");
}
extern "C" int probe_read(void* target, uint32_t bytes) {
    if (!heap || !target || bytes != kProbeReadBytes) return -1;
    return report(aclrtMemcpy(target, bytes, heap + kProbeDestination, bytes,
                             ACL_MEMCPY_DEVICE_TO_HOST), "read_destination");
}
extern "C" int probe_close() {
    // Called only after both ranks complete validation and a Host barrier.
    // No device reset, no queue teardown on an uncompleted transfer.
    int rc = report(aclrtDestroyStream(stream), "destroy_stream");
    if (rc) return rc;
    stream = nullptr;
    aclshmem_free(heap);
    heap = nullptr;
    return report(aclshmem_finalize(), "finalize");
}
