# group4_fast planning ablation, .81

Revision6113ddcc92b4e8e4d7296df5397196ad139ac719; CANN9.3.0; seed1; FM21; clock-aligngraph50samples. Dispatch unchanged from11df981; priorDispatchincrement remains open. ModelaccuracyUNASSESSED. AlltimingsbelowpureCombine, separatelyfromDispatch.

| Mask | Change | BS32 slow/median us | BS64 slow/median us | BS128 slow/median us |
| --- | --- | ---: | ---: | ---: |
| 0 | control | 38.72/37.50 | 58.34/57.69 | 101.94/99.53 |
| 1 | compactpending | 38.22/36.87 | 57.71/56.34 | 96.93/94.63 |
| 2 | vectorRowMetaplanner | 32.17/31.12 | 46.27/45.57 | 75.67/73.83 |
| 3 | both | 30.85/30.12 | 44.99/44.13 | 72.55/71.28 |

Mask3P99:34.08/48.45/78.17us; tail10slowmeans30.51/44.94/73.23us. Largestbenefit comesfromvectorplanning; compactpending addsfurthergain. Targets25.9/~40/69.6us notyetachieved. BS32 remains slowerthanpreviousbestDirect28.19us; do notpromotegroup4_fastglobally.

Mask3four smoke+24full exactorderedBF16cases passed16ranks includingmixedBS,signedpayloadgraphs andemptyrows. Everymaskbenchmarkalso checked exactorderedBF16output and44800clockrecordspercase. CPU47passed1PODdeselected, actualVectorhelperrerun1passed afterpredicatealiascleanup. Pre/post16healthyidle;nooccupantsignals.

WheelSHA2565efeef36d8b96876400ae905453ca83fe2a43b11d9f8fc2967698d042cbd5efd.
Rawartifactroot:
`/root/deepep-build-validation/ubx-ep16-group4-fast-plan-6113ddc-host81-v1/group4-fast-plan-gate-1796622624532610576`

Artifacts:receipt.json,correctness_mask3_smoke/full.json,clock_mask0..3.json,logs,clock_mask*-traces/*/rank_* profilerexports andclockrecords. Cross-zonetaskep16-group4-fast-plan-host81 iteration1PASS; executionPASSisnotperformanceacceptance.

Nextcheck: reuseimmutable6113ddcwheel andfreshprivateartifacts, fixedmask3, matchedFM21/20/22clockgraphseed1threeBS. PreviouslyqualifiedFM21correctnessisreused; FM20/22eachget4smoke+24fulltests. Donotcombineburstwidthchangeswiththisablation. Sourcebranchesanddefaultpathremainunchangeduntilstablepositiveevidence.
