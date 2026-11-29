# SHMEM multi-SGE adaptation patches

Product baseline: DeepEP `433ecd2a25a34c82fd4f77668c4f722dace03cfe`
(`feat/roce-support` as recorded locally).
SDK baseline: SHMEM `b41a8fa560b03ddfd9001052cd6002c6a28de809`.

`0001-hns-putv-wire-ledger.patch` adds internal 1/4/8-SGE WQE encoding and
completion accounting with independent WR and WQEBB indices. It includes CPU
wire-format and ring/counter tests. It does **not** expose a functional device
putv API yet: Host-owned state, SQ publication, CQ owner validation and mixed
ordinary operations must be integrated before NIC execution.

SHA256: `cb068aea1ec734daecd1e7033558f45f88ec839b64f3b26906bca02c8dccad12`.

Apply only to a clean, isolated checkout at the exact SDK revision. Do not patch
an installed SDK or a source tree used by an active process:

```bash
git -C third-party/shmem rev-parse HEAD
git -C third-party/shmem status --short
git -C third-party/shmem apply --check ../../patches/shmem/0001-hns-putv-wire-ledger.patch
git -C third-party/shmem apply ../../patches/shmem/0001-hns-putv-wire-ledger.patch
```

Run the two commands documented in patched `tests/putv/README.md` from the SHMEM
checkout. Keep the gitlink at the pinned baseline while these are development
patches. If a patched SDK is built, use the existing explicit
`scripts/build_shmem.py --allow-local-changes` workflow in an isolated tree;
its SDK manifest records source modifications. Never pair modified device
headers with an unrecorded or incompatible Host library.

Next integration gates:

1. Add versioned SHMEM-owned per-QP ledger storage and initialization.
2. Track reserved, published and completed BB/WR boundaries separately; preserve
   ordinary Put/Atomic/aggregate sequencing on a QP that uses variable WQEs.
3. Integrate CQ retirement, including tail-only signals, 16-bit ordinal wrap,
   error CQEs and physical ring wrap. CPU modulo arithmetic does not establish
   the NIC's crossing-WQE publication protocol.
4. Publish the new device API only after its complete send/wait path compiles and
   is tested against actual hardware. Register Vector encoding follows this
   correct scalar reference without changing queue ownership.
5. Add registered Tensor source capabilities under SHMEM ownership. Until then,
   heap-only multi-SGE tests must not be labelled Tensor zero-copy support.

The native TileXR Runtime is not part of this patch series. See
`docs/rdma/shmem-data-plane-plan.md` and `docs/rdma/shmem-mr-audit.md` for the
approved migration and source-memory constraints.
