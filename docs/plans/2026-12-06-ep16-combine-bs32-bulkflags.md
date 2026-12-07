# BS32 bulk wire flag initialization experiment

Base: 071ab4c / validated sixteen-wire code55506f1. Keep dynamic TPipe events, eager flags and target buckets; exclude flat traversal, lazy initialization and fixed IDs so the experiment isolates one change.

Add opt-in DEEPEP_UBX_EP16_DIRECT_BULK_FLAGS=0(default)/1, admitted only at BS32 by the host. Wire slots are consecutive7680-byte packets, each containing15 fragments of480-byte payload +32-byte flags. All wire flags therefore form one512-byte-strided sequence starting at wire+480. Replace N separate Duplicate<float>(mask8, repeat15, dstRepStride16) calls with one repeat(N*15) call. Sixteen wires use240 repeats, within the uint8 repeat field; a static assertion protects this bound. Last written byte is wire+N*7680-1. No padding, payload, fence, credit, bank, receiver, Dispatch, or math change.

The original CANN overload and stride/mask are retained. Native CANN9.3 compilation and hardware execution remain required evidence for the extended repeat count. This change may reduce Vector call issuance; no latency gain is assumed. The previous lazy initialization experiment had no benefit but changed scheduling rather than combining calls.

36 CPU checks passed (22.48s). CPU validation executes production Sender code for bulk0/1 across0/6/8/12/16 wires and bucket/flat traversal. Delayed Vector initialization, DMA and payload packing exercise full flag/payload/padding equality, odd tails, ring wrap, zero rows, immutable metadata, guards and event retirement. Host parser accepts only0/1. Run existing receiver/protocol/wire checks as regression evidence.

Hardware gate: isolated .81/CANN9.3 build; bulk1 smoke4 and full17 BS32 exact cases before timing. Then same-build bulk0/bulk1,24Send+32Recv,16wires,bucket,eager,dynamic-events,seed1,50 clock-align graph samples, independent exact golden. Output only slow Mean/P99/tail10 and compact pre/post health. No BS64/128 or Group4. Stop on first failed phase; preserve private logs and receipt. Default remains0 pending measured benefit. Target25.9us remains unmet; prior best28.66us fixed-ID experiment gave only0.23us matched gain.

## Host81 result

ffd6669868c73ae0bae3661ae1cbe7143b369a16 passed4smoke and17full exact BS32 cases;16 cards healthy and idle before/after. Same-build per-wire Mean/P99/tail10=28.68/31.01/29.03us; bulk=28.77/30.30/28.81us. No Mean improvement; leave default0 and do not adopt based on the small P99 change from one run. No additional replay warranted.

Root /root/deepep-build-validation/ubx-ep16-combine-bs32-bulkflags-ffd6669-host81-v1
Run bs32-bulkflags-gate-1796601430729315265
Wheel SHA256 5c1f0245026ce08200ac99f1fa0abc10608836d4a93bc78977e1efed5c09b400
