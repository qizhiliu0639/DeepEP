# P5 single-SGE hardware validation

Evidence received from the protected validation session b62d45ee-064f-4028-a400-c89df48a7829. Candidate: 6fe6267df3c400b4c2f077e0988683d6ecf6fcde. This report records that session's hardware receipt; the local CPU model is separate evidence.

Both hosts passed the short case and the long case. Long-case configuration: QP_COUNT=3, QP1, 65568 single-SGE WRITEs, 32 WRITEs per launch. SDK identities unchanged, PI_ON_CHIP=1, host83 GID2 and host86 GID1.

- Each host verified every received byte for 65568 WRITEs, over 2049 data rounds and 2051 launches.
- Empty Quiet passed before and after traffic; six cumulative SQ/WR/CQ counters checked after every launch.
- Actual SQ depth 16384 and CQ depth 32768; SQ wrap, CQ wrap and 16-bit WR counter wrap coverage were all true.
- Both exit codes zero; no timeout, first error or remaining owned process. No reset.
- Both runner SHA256: 3722f014fe98d47f2326b28e22b7090563b5033d09b40824d57ef871d77ecc4c.
- Both probe ELF SHA256: d91cc0a17abd96186c17bcaab30364515ff9d2747818d37ea85335221e56d64e.
- Evidence on each host: /root/deepep-test-validation/p5-6fe6267-wrap-427e9633.

Validated boundary: the two-peer, single-owner QP1 single-SGE path. Other QP allocations, multiple active QPs/peers, SGL, batched Doorbells and product EP32 Dispatch are not covered by this receipt. P6 capability investigation can proceed; multi-SGE hardware launch requires actual QP capability evidence. These tests are correctness stress tests, not performance measurements.
