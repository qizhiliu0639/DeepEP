"""Inject actual Direct event helpers into delayed-pipe C++ operator fixtures."""

def inject_events(source, root):
    from pathlib import Path
    text=(Path(root)/'deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_direct_events.hpp').read_text()
    body=text.split('namespace deep_ep::ubx_combine_ep16::direct::sync {',1)[1].split('} // namespace',1)[0]
    old='namespace sync{template<AscendC::HardEvent E>void Sync(){AscendC::SetFlag<E>(7);AscendC::WaitFlag<E>(7);}}'
    assert source.count(old)==1
    source=source.replace(old,'namespace sync {'+body+'}')
    source=source.replace('struct Pipe{', '''inline unsigned eventAllocCalls=0,eventReleaseCalls=0,eventFetchCalls=0;
struct Pipe{
 int FetchEventID(AscendC::HardEvent e){++eventFetchCalls;for(int i=0;i<8;++i)if(!AscendC::allocated[int(e)][i])return i;assert(false);return -1;}
''',1)
    source=source.replace('for(int i=0;i<7;++i)','for(int i=0;i<8;++i)')
    source=source.replace('AllocEventID(){','AllocEventID(){++eventAllocCalls;',1)
    source=source.replace('ReleaseEventID(int i){','ReleaseEventID(int i){++eventReleaseCalls;',1)
    pipe='inline Pipe*GetTPipePtr(){static Pipe p;return &p;}'
    source=source.replace(pipe,pipe+'''
namespace deep_ep::ubx_ep16 {
template<AscendC::HardEvent E>void Sync(){
 int id=GetTPipePtr()->FetchEventID(E);AscendC::SetFlag<E>(id);AscendC::WaitFlag<E>(id);
}}
''',1)
    direct='namespace deep_ep::ubx_combine_ep16::direct {'
    source=source.replace(direct,direct+'''
#ifndef DEEPEP_UBX_EP16_DIRECT_FIXED_EVENTS
#define DEEPEP_UBX_EP16_DIRECT_FIXED_EVENTS 0
#endif
constexpr bool kFixedEvents=DEEPEP_UBX_EP16_DIRECT_FIXED_EVENTS!=0;
''',1)
    return source
