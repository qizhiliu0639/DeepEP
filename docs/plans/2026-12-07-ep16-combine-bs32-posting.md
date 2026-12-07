# BS32 posting schedule prototypes (not hardware qualified)

Base8449c9b/9c32215 early-credit candidate, with the exact functional entry-read change from qualified bf92e76 incorporated. That gate passed4smoke/full17 and measured separate28.45us versus batched28.19us (tail10 28.28 versus28.40us). Current best measured BS32 Mean28.19us, target25.9us. Both posting prototypes keep early-credit1/entry-read1/RemoteFirst0,24Send+32Recv,16allocated wire slots,dynamic events,baseline late Clear and state exit.

POST_MODE0(default) preserves the two-input startup and eight2-packet retirement groups.
POST_MODE1 starts at one input, uses15active wire slots:slot0 posts alone with packed/free group0,slots1/2 usegroup1,...13/14 usegroup7. The single first packet can launch without waiting for rows1/2; each of the remaining pairs retains its completion proof. Up to15packets can remain in flight. Wire15 remains allocated/initialized but unused. An odd first half-pair at Finish is posted alone.
POST_MODE2 also starts at one input and posts every packet immediately. Packed ID=n%8 is reused only after the pair containingn-8/n-7 has retired:before each evenn>=8, Vector waits for that pair's MTE3_V completion. This acknowledges both previous MTE3 waits of the reused IDs. The16physical wire slots wrap atn+16; their old pair was already retired atn+8. Initial per-group seeds are consumed on their first even member below16. A bool pending array records which retirement flags remain outstanding so Finish consumes exactly those, including unused seeds. An odd final packet gets a retirement stamp in Finish; final MTE3_S remains. The earlier retirement may reduce effective in-flight concurrency and regress latency; do not assume early Store improves overall duration.

Host accepts only0/1/2, nonzero requiresBS32/24Send/16wires. Kernel static assertions enforce16wires. No extra hardware event IDs, public ABI, packet bytes, math, receiver or bank-credit changes.

CPU evidence:actual Sender+Host initially42pass/1fail; failure was the original test's maxLoads==2 check after intentionally changing startup depth to1. Updated expected depth while preserving full payload, padding,flags,destination,UB guard and event retirement checks. The targeted Sender case (compiles/runs0/1/2) then passed in2.76s. Other42cases unchanged and passed in45.59s. Added production layout/protocol coverage of all new modes:21pass/7.41s. Includes zero rows,counts1/5/6/7/8/9/14/15/16/17/31/128/683,odd tails,15/16wire wraps and packed-ID reuse. CPU deferred queues are not hardware concurrency proof.

Independent read-only direct_protocol review found no concrete reachable defect in event acknowledgement,deadlock,UB reuse,seed consumption,tail behavior or control-path regression. Reviewer independently ran Sender+Host43pass/42.54s before entry-read incorporation. The posting event schedule is unchanged by that incorporation; main-agent review verified count scratch survives entry release and Source consumes it once. Real CANN event allocation and cross-pipe consumption still require hardware evidence.

Fresh .81 private build; first_single1 and immediate2 each4smoke+17full exact BS32 cases before timing all3modes. Fixed early-credit1,entry-read1,RemoteFirst0,seed1,50clock-align graph Level1 pure kernel duration. Return slow Mean/P99/tail10 and16healthyidle pre/post. No BS64/128,Group4 or multiseed. Stop at first failed phase. No new mode has hardware performance evidence yet.

After entry-read incorporation, the final combined CPU suite passed68checks in52.13s, including all posting×entry0/1 combinations at the admitted configuration. Main-agent final diff review and diff--check passed.

## Host81 result

20df4ef95c34c2834688576b9492f2113aa9d1c0:first-single and immediate each passed4smoke+17full exact checks,pre/post16healthyidle. Same-build early-credit1/entry-read1/RemoteFirst0 Mean/P99/tail10(us):paired28.31/30.02/28.69,first_single29.09/31.31/28.67,immediate30.04/32.75/30.21. Both posting changes regressed Mean. Keep paired0; do not infer total latency from earliest scalar Store issue. Best prior measured Mean remains28.19us. Next work is refreshed best-path profiling, not another blind posting sweep.

Root /root/deepep-build-validation/ubx-ep16-combine-bs32-posting-20df4ef-host81-v1
Run bs32-posting-gate-1796604387628544237
Wheel SHA256 5d48219cd5dbe3d75e2f90a35f35cef2e7dc4079047c7b6a3e2bf34dcd3116f2
