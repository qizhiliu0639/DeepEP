# Group4 local staging / ready-frame / pull experiment

## Measured starting point

Host81, CANN9.3.0, seed1, clock-aligned graph, 50 samples, slowest-rank kernel Mean (BS64/128): Group4 pipeline88fca13 mask0 74.44/140.65us; mask1 (six Sender slots)72.09/138.36us; mask2 (cached Final plan)74.51/140.58us; mask3 72.19/139.11us. Masks1/3 passed21 protocol cases; all16 devices exited healthy/idle. Cached plan intervals were largely hidden by packet waits. These experiments remain slower than Direct; none is promoted to default.

## Experimental transport (bit2)

Keep the existing ABI2 group plan and 24Send/16Group/16Final split. For grouped rows, Send copies7168 contiguous BF16 bytes to writer-owned local GM staging, then posts a512B ready frame to the elected reducer. Each frame carries the existing32B header,448 zero bytes and all8 ready flag words. Header includes writer rank and FP32 weight bits; no Dispatch metadata change is required. Reducer samples full selected frames, batches flag reduction, and pulls contiguous bodies using six MTE2 inputs. It consumes each weight/header after MTE2→Vector→Scalar publication, releases each input after Cast, and keeps the original k-order FP32 sum and BF16 partial rounding. Direct rows and Final transport stay unchanged.

Local-body MTE3 drain precedes ready-frame publication. Staged batches are flushed before any direct remote payload is issued, so their local completion fence does not inherit those payload writes. Both full batches and short tails retire the same per-slot MTE3→Vector/Scalar events. Ready frames consume512B in addition to7168B body reads; logical total7680B matches the old wire size, but this is not a measured physical transaction count.

## Reuse and resource contracts

Staging is writer-owned, while an old route may elect a different reader than the current route. Therefore its producer waits for bank release from all four potential readers in its own4P group, including self. Waiting only for the newly elected reducer is unsafe. Credits remain monotonic GE, two-window reuse, next-entry publication after all prior local cores have drained. No new global barrier or per-token credit was added. Ready-frame flags are consumer-cleared before that release; Session workspace starts zeroed. The optimization mask is parsed once in Host and pinned for the Session, preventing push/pull format changes on reused storage. All ranks must use the same transport configuration and collective invocation sequence.

Ready mailboxes occupy912..920MiB per bank, disjoint from raw staging768..888MiB, partials896..899.75MiB and their credits. Four pull inputs reuse metadata UB only after Scalar planning has completed; two use the existing raw inputs. They stay disjoint from pending tasks, accumulator, cast, partial-wire and ready samples. Six V_MTE2 and six MTE2_V event IDs leave two transient IDs of each type. UB allocation stays154656B.

## Verification and gate

CPU tests compile actual planner/layout, PacketPipe, SendRows, ReadyStages/ClearReady, PullInputs, Host option parser and Session pinning. Deferred DMA/Vector tests cover full/tail stage batches, body-before-ready, all eight flags, shrinking masks, six-input wrap, signed weights and changing reducer ownership. Nine focused tests passed; the broader CPU protocol/layout/Dispatch/adapter suite passed54 tests with one existing POD case deselected. Independent protocol review found no remaining concrete reachable defect; real CANN compilation and device ordering remain unverified at this point.

Use a fresh host81 build/root. Verify mask5 with4 smoke+21 protocol cases, then compare mask1 (matched push control), mask5 (six-slot staging/pull) and mask7 (plus cached Final) onBS64/128, seed1 only. If mask7 wins, run its full21 cases before considering it. Keep all raw traces and model error metrics. Model accuracy remains UNASSESSED because no model-side BF16 acceptance threshold is available. Do not infer speedup from this design or CPU mocks.
