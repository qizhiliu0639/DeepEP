# Minimal SHMEM transport qualification

This diagnostic isolates UBX communication requirements from planning, relay,
receiver polling and clock alignment. It uses the pinned product SHMEM SDK;
it does not alter SHMEM, register TileXR MRs or create TileXR queues.

Build only this library with the same Ascend950 CANN 9.2 toolchain and identified
SHMEM installation used by the product. The existing SDK manifest determines
the HNS doorbell mode.

```bash
cmake -S tests/ubx/shmem_probe -B /tmp/deepep-shmem-probe-build \
  -DCMAKE_CXX_COMPILER="$ASCEND_HOME_PATH/compiler/ccec_compiler/bin/bisheng" \
  -DASCEND_HOME_PATH="$ASCEND_HOME_PATH" -DSHMEM_ROOT="$SHMEM_ROOT"
cmake --build /tmp/deepep-shmem-probe-build -j2
```

Run `run.py` with two torchrun nodes and one process/NPU per node. Both nodes
must use the same library, SHMEM endpoint and established **SHMEM** NIC settings.
Use a fresh process group and free ports; keep an external 180-second timeout
and archive both ranks' logs. No device reset is part of the probe.

```bash
torchrun --nnodes=2 --nproc_per_node=1 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  tests/ubx/shmem_probe/run.py \
  --library /tmp/deepep-shmem-probe-build/libdeepep_shmem_probe.so \
  --endpoint "$SHMEM_ENDPOINT" --output-dir /tmp/shmem-probe-results \
  --mode raw --bytes 512 --rounds 3
```

Run sequentially and stop at the first failing boundary:

1. `raw`, 512 bytes: one SDK Put, then explicit Quiet.
2. `product`, 512 bytes: identical addresses through product Put/Quiet.
3. `product`, 4096 and 8192 bytes: one WR for each aligned single/dual-token payload.
4. `packet`, 4096 and 8192 bytes: product UB-to-GM staging and Packet path.
5. `aggregate`: 4096/8192/4096 bytes, three deferred/submitted WRs followed by Quiet.

Each round changes payload and epoch values. Host coordination ensures both
ranks finish preparing before sending, and both Quiets complete before copyback.
Validation includes the complete payload, every 512-byte fragment's eight epoch
words, the product's per-rank 1024-byte address bias, and untouched destination
guards. The aggregate case is batching **three WRs**, not merging tokens into one.

These results establish completion-time bytes only. They do not prove that a
receiver can safely consume data before Quiet on observing a tail flag. Concurrent
polling, delayed Quiet/reuse, EP32 QP mapping, and complete Dispatch remain later
checks. This first probe deliberately uses an SDK-owned 64 MiB heap, two ranks,
one AIV/QP, and one rank per server; it is not product Session or DeepJIT acceptance.

For a separate, explicitly labelled failure-diagnostic binary, configure with
`-DSHMEM_PROBE_DIAGNOSTICS=ON`. This enables the pinned SDK's existing CQ timeout
and error-syndrome messages without editing its sources. Keep the original
binary and logs: diagnostics change compilation and are not performance data.
