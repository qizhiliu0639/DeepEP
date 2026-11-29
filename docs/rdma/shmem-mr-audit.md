# SHMEM b41 MR audit (read-only)

Source: SHMEM `third-party/shmem`, pinned b41a8fa560b03ddfd9001052cd6002c6a28de809 baseline. No device execution or implementation edits.

## Active manager selection

CMakeLists.txt:476 enables ACLSHMEM_RDMA_V2_SUPPORT when ACLSHMEM_RDMA_SUPPORT and SOC_TYPE=Ascend950. src/host/transport/transport_manager.cpp:30 selects RdmaTransportManagerV2 at compile time under that define. This is not an environment selection. An Ascend950 RDMA build from this source therefore uses V2; confirm actual target build identity/macros rather than infer from merely seeing HNS device headers.

Legacy V1 exists but is not an escape hatch: device_rdma_transport_manager.cpp:103 selects FixedRanksQpManager for HYBM_ROLE_PEER, DynamicRanksQpManager otherwise. FixedRanksQpManager::SetLocalMemories (fixed_ranks_qp_manager.cpp:53) returns SUCCESS without updating after startup. Dynamic's method (:77) schedules asynchronous update. Neither establishes an arbitrary Tensor registration public contract.

## V2 registration and exported keys

- device_rdma_transport_manager_v2.cpp:420 RegisterMemoryRegion rejects any operation after channelPtrs_ becomes nonempty; :461 similarly rejects unregister while connected.
- Before connection it calls HcommMemReg(endpointHandle_, "HcclBuffer", CommMem{DEVICE/HOST,addr,size}) and stores HcommMemHandle, addr, size. DEVICE is selected by HBM flag or NPU virtual-address classification. This accepts a pointer structurally; it is not evidence that every PyTorch allocation is driver-registerable.
- :484 GetPrimaryMemoryHandle chooses registeredMRs_.begin(), i.e. lowest-address entry, NOT an explicit source-region identifier.
- Connect :564 uses that one primary handle; channel descriptors carry primary and atomic handles. FillRdmaInfo/GetRdmaInfoFromChannelEntity :900-925 export first local registered buffer into a SINGLE mr[rank] entry; atomic has separate fields.
- Therefore simply calling RegisterMemoryRegion for x/scales/weights before connection is insufficient. Other MRs are not automatically represented in device lookup; adding a lower-address MR may change which buffer is erroneously treated as the symmetric heap.
- CloseDevice :410 destroys channels, then clears registrations and endpoint. Payload lifetime must cover all outstanding device operations and remote users before teardown; no host API shown automatically retains Tensor storage.

## Device addressing

rdma_device_backend_hns_1825.hpp:665-671 selects remote mem_info[pe] and local mem_info[my_pe]. wr.lkey is always local heap lkey; no source-range/lkey search occurs. wr.local_addr is used directly in SGE encoding (:457-468). A Tensor address plus the heap key is not a valid registered-source capability.

Remote address is translated in src/device/shmemi_device_common.hpp:65 as remote_mr_base + (local_symmetric_ptr - local_heap_base). This applies to destination only. Do not apply this formula to external source addresses or pass a peer VA as if it were the local symmetric pointer.

Aggregate cached paths in rdma_device_backend_base.hpp also cache the local heap key. Multi-SGE changes must update all encoders that would otherwise reuse that key indiscriminately.

## Bounded recommendations

1. First use multiple disjoint ranges in the existing registered heap; validate every full range (address+length without overflow), keep heap lkey internal, exercise variable WQEBBs and completion. This tests multi-SGE but not direct Tensor send.
2. Direct Tensor source support needs explicit SDK work, not a wrapper around current public Put. Smallest clear contract: host-issued opaque source-registration identity bound to Session/PD, owner device, base, size and generation; SDK-owned device table supplies lkey. A source SGE identifies capability + offset + bytes; caller cannot fabricate lkey. Retain backing Tensor until all submits finish; invalidate on unregister, prevent allocator reuse while registered/in flight.
3. V2 currently forbids late registration. Options require evidence: (a) extend Hcomm registration/export path to add local-only source MRs after connection if underlying Hcomm/provider genuinely supports it; no such capability verified here, or (b) register all source allocations before Connect and extend channel export/table to represent them, with a separately named primary symmetric MR. Neither is implemented by current SDK.
4. A pre-registered input allocation contract can avoid late registration, but changes caller allocation/lifetime assumptions and must be explicit. Copying existing Tensor into heap is not zero-copy and must remain measured/labelled.
5. Do not change to legacy V1 merely to bypass V2 rejection: fixed-manager post-start registration can report success without refreshing device keys.

This audit verifies source behavior, not installed SDK identity or real hardware MR acceptance. Native TileXR-runtime integration remains paused.
