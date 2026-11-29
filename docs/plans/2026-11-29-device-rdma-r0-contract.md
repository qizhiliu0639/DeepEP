# R0 resource contract audit

Status: local source review complete; installed SDK confirmation pending. This is not a hardware PASS.

Sources: product P2 f9771b49b594058dc7bc813cfba16405629f1ac8; Choasp eec8f3339a85aba2f4004ac31aafc0bdc7144321; SHMEM source reference b41a8fa560b03ddfd9001052cd6002c6a28de809. Installed SDK identities, headers and build flags must be checked independently on both servers.

| Contract | Source evidence | Integration consequence |
|---|---|---|
| QP count | csrc/runtime/session.cpp configures count from active AIVs; ll_rdma_qp_config.hpp limits it to 56 | Keep current Session unchanged during isolated probe |
| QP selection | comm/transport.hpp uses asc_get_block_idx() for Put/Quiet | Cannot mechanically replace with a binder rejecting QP0; R3 needs explicit worker/QP mapping |
| Exclusive queue ownership | Choasp bind_queue rejects QP0 and records QPN plus persistent SQ/CQ state | Probe uses new SHMEM Session, QP1; no SDK public sends/quiet on this queue |
| Metadata lookup | aclshmemi_get_qp_info_address(0); SQ/SCQ indexed by peer * qp_num + qp_idx | Validate actual installed struct/selector and engine configuration |
| Remote address | remote MR base + local symmetric offset | Pass local symmetric pointer to binder, not already translated remote VA |
| Source MR | local heap region and its lkey | Arbitrary Torch Tensor is not a permitted SGL source |
| Queue accounting | QueueState separates SQ blocks, WRs and CQ entries; Pending stores batch end boundaries | No SDK quiet after new sends, even after queue drain |
| SGID | Choasp takes explicit gid_index; SQ context has no corresponding field | Verify selected local GID and actual product Doorbell before launch |
| Doorbell mode | imported build uses HNS_1825 PI_ON_CHIP=1 | Must match installed working SDK; not assumed from the gitlink |
| Max SGE | API supports up to 16; binder parameter does not query QP capability | R1 executes one SGE; R0 must record actual QP creation request/returned max_send_sge (or SDK equivalent) on both hosts; R2 tests 4/8 only when supported |
| Consumer completion | Quiet retires NIC requests, not remote readers | Probe Host barrier protects source reuse; product Bank protocol retained for R3 |

Imported code is isolated in new unused communication headers and tests/ubx/device_rdma. Product Dispatch remains on existing Put/Quiet. CPU test omits only native Host-view normalization, since that runtime is outside scope. Hardware probe runs only the first single-SGE case (32 writes, four launches); R1 wrap/stress acceptance remains outstanding after this initial case.

Pending before hardware launch: installed SDK comparison; matching CANN device compilation; GID/PI mode confirmation; idle devices and bounded two-peer launch. No reset, SDK replacement, or automatic fallback to native Runtime is authorized by this audit.
