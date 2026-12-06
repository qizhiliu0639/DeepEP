# Group4 targeted pipeline ablation

Base a6706f3, production reference on host81 CANN9.3.0:73.76/139.59us forBS64/128. Profile93d2d4f matched plain74.01/139.58us, diagnostic75.65/144.08us. On its plain-slowest card, BS128 Sender median65.299us includes49.831us slot wait; GroupReduce median114.830us includes59.731us probes and24.493us raw reads; Final median120.611us includes14.726us repeated route planning and70.863us probes. These overlapping Scalar-observed intervals are not additive pipe busy time.

Two independent opt-in changes, DEEPEP_UBX_EP16_GROUP4_OPT_MASK=0..3, default0:

- bit0: Sender uses six input/wire slots; group partial writers stay at two slots. Sender input starts32768 and wire77824, ending123904. They borrow only UB regions used exclusively by other roles, remain disjoint from Sender metadata, credit, zero and stamp, and add no UB allocation. Six long-lived MTE3_V and MTE3_S IDs each leave two IDs for transient sync. Existing slot retirement, full flags/header publishing and kernel-exit drain remain unchanged.
- bit1: Final builds each immutable per-token route plan once, before pending polling. Each pending record uses32B; its six valid words are copied on swap. Expected packet count, raw/partial masks and group coverage are identical to the uncached BuildSource helper. This changes no contribution order or BF16 rounding.

Modes0/1/2/3 compare control/six-slot/cached-plan/both. Use one seed, separate kernel timing onBS64/128,50clock-aligned graph samples each. Match newmode0 againsta6706f3 because factoring helpers and runtime lane parameters can affect compilation. Run21protocol cases for mode3 before timing; if another improved mode wins, validate its edge cases before adoption. Report model precision as UNASSESSED; no new accuracy threshold or speedup is assumed.

CPU tests compile actual BuildSource with an independent occurrence oracle and actual PacketPipe with deferred loads/Vector/stores at both two and six slots, including short tails, full headers/fragment flags and event release. Independent review found no concrete UB alias, event capacity or cached-swap defect. Hardware CANN/event compatibility and performance remain pending. Group4 remains experimental; current Direct candidate is the fallback and Dispatch device code is unchanged froma6706f3.
