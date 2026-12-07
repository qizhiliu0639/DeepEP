# group4_fast role profiling

Base11df981 passed4smoke+24full exactorderedBF16 tests on .81/CANN9.3.0. PureCombine slowmeans38.25/58.55/100.70us,medianrankmeans37.40/57.38/98.93us; P9942.32/62.15/106.10us. Targetsnotmet; slowerthanplane8. Dispatchincrement+.36/.61/1.12us vsactualcontrol18.59/25.37/44.74us. Do not promote todefault.

Raw firstgate: `/root/deepep-build-validation/ubx-ep16-group4-fast-11df981-host81-v1/group4-fast-gate-1796620879164585287`. WheelSHA256d7f72eae80af4af32d068de55b0af8321a7994fe11020a6c6e64948725c955bd. Pre/post16healthyidle. Modelaccuracyunassessed; orderedBF16protocolpassed.

Independent diagnosticbranch addsprivateprofile tensor[64,56,64]int64 (512Baligned), retainedthroughstream/event. Exact64word enum is group4_fast_profile.h. Generation-ringaddresses are((generation&63)*56+core)*512; constant64-slotringpreservesthe last50calls. No profilemacro/nulltensor: noClock/counter/export operations. Profilemacro:extra512BUBisolatedabovebusinessworkspace; compilechecksactualcapacity; recordexportafterbusinessstateWrite.

Measureplainanddiag50clockalignedgraphsamplesseed1BS32/64/128,FM21. ValidateorderedBF16and44800clockrecords/case; crosschecklast10GetSystemCycle envelopewithLevel1TaskDuration. Aggregatepercardcoremin/median/maxbyroleFM0..20/Clos21..27/M4Partial28..55/M5FinalClos+Recv,reportdiagnosticslowestcardand16cardmedian.

Intervals:entry/init/credit;Sender metadata,Member/Local/Clos issue,drain;Receiverinit,Partialmetadata,batchedweightpreload,Partialwait/reduce,total;Finalwait/reduce,total;Finish/state. IssueintervalsincludeScalarcommandsubmissionandpotentialUBslotrecyclewait; they are not isolatedhardwarepipebusytime. Probe/compute intervals nest lowerlevelclockcounters; neveraddoverlappingintervals. CounterreadsandGMexportperturbdiag;reportplain/diagkernelandinterpretcriticalpathwithobservereffect.

No kernel optimization accompanies this diagnosticcandidate. Observeadmission/postchecksread-only;.81only,nosignals/nokill. Stopfirstfailure,savereceipts/logs,noautomaticreplay. Afterdataexistschooseevidence-basedFM20/21/22orburst2/4ablation.

Pre-hardware diagnostic verification: CPUTraceON/OFF2casespassed; focusedHost+plainSender/Receiver/layout/metadata/reference regressionspassed. Independent review identified and fixed profile-onlyheaderdependencyorder and a misleading-indentationwarning. Scalarclockhooks addnoexplicitbusinessfence; Export usesitsown512Bscratchanddrainsbeforeexit. Remaininggaps: CANNmacroONcompilation, actualremotevisibilityandobservereffect.
