# Native TileXR RDMA experiment

User approved switching to TileXR native RDMA for an independent UBX experiment, retaining DeepEP Python/DeepJIT/output and local MTE. Base: 7f2f7c6, branch personal/l00826879-tilexr-rdma. Existing SHMEM candidate remains unchanged.

1. Vendor pinned runtime and release device headers; optional build with native verbs/ibv_extend requirements.
2. Session owns native QPs/MR/views. Use MTE-only SHMEM for allocation/local mappings, register only the owner allocation, exchange metadata with the existing process group. Release native queues/MRs before allocation.
3. Native device adapter publishes WQEs, rings Doorbell, waits CQ, saves persistent QP counters. Preserve packet planning and fragmented payload layout initially to isolate transport. This first integration retains contiguous staging, not the compact zero-copy 4/8-SGE specialization.
4. Explicit transport configuration enters Session signature and DeepJIT cache. Payload groups use separate peer QPs; RouteSync uses reserved QP15. Native mode is dispatch-only; SHMEM clock/combine forbidden.
5. CPU transport/lifecycle and existing UBX regression, target build/JIT, then EP32 BS32 M128 four correctness rounds. No performance claims before payload/scale/count/prefix/metadata and multi-round validation.

Main owns vendor/build/JIT/Python wiring; native_host owns Session; native_device owns device adapter and UB resources. Concurrent writes remain disjoint. Device validation uses the existing cited validation session and checks resource occupancy.
