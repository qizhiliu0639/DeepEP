#pragma once
#include "ops/ep16_wave.hpp"
#include "runtime/ep16_token_plan_validation.hpp"
#include "kernels/ep/ep16_token.hpp"
namespace deepep {
class PreparedEp16Token {
 py::object sessionObject_;Session* session_;token_host::Plan plan_;
 Session::WaveIdentity identity_{};uintptr_t stream_;int device_=0;
 std::vector<py::object> buffers_;py::object expert_=py::none(),output_=py::none(),registeredExpert_=py::none();
 uint32_t allocated_=0,active_=0;
 static uint64_t number(const py::handle& o,const char* name){return o.attr(name).cast<uint64_t>();}
 static uint32_t index(const py::handle& o,const char* name){const auto value=number(o,name);if(value>UINT32_MAX)throw std::invalid_argument("Token integer exceeds uint32");return static_cast<uint32_t>(value);}
 static uintptr_t ptr(const py::object& t){return t.attr("data_ptr")().cast<uintptr_t>();}
 void tensor(const py::object& t)const{
  if(py::str(t.attr("dtype")).cast<std::string>()!="torch.bfloat16"||py::str(t.attr("device").attr("type")).cast<std::string>()!="npu"||t.attr("device").attr("index").cast<int>()!=device_||!t.attr("is_contiguous")().cast<bool>()||t.attr("dim")().cast<int>()!=2||t.attr("size")(1).cast<int64_t>()!=3584)
   throw std::invalid_argument("Token tensors must be contiguous BF16 [rows,3584] on Session NPU");
 }
public:
 PreparedEp16Token(py::object session,py::object p,uintptr_t stream):sessionObject_(std::move(session)),session_(&sessionObject_.cast<Session&>()),stream_(stream){
  namespace t=deep_ep::ep16_token;
  if(!stream||!session_->compact11()||session_->world()!=16)throw std::invalid_argument("Token prepare requires compact11 EP16 stream");
  session_->workspace();if(aclrtGetDevice(&device_)!=ACL_SUCCESS)throw std::runtime_error("Cannot get current NPU");
  auto layout=p.attr("layout");auto& c=plan_.config;c.abi=t::kAbi;c.rank=index(p,"rank");c.capacity=index(layout,"capacity");c.bs=index(p,"bs");c.bankBytes=number(layout,"bank_bytes");c.controlOffset=token_host::kBase+2*c.bankBytes;c.flagsCount=4*512*8+6*512;plan_.required=number(layout,"required_bytes");
  const py::tuple fm=p.attr("fm_sends"),clos=p.attr("clos_sends"),partial=p.attr("partial_tasks"),final=p.attr("final_tasks");
  auto checkOwners=[&](const py::tuple& entries,uint32_t first,uint32_t last){for(auto item:entries){const auto owner=index(item,"owner");if(owner<first||owner>=last)throw std::invalid_argument("Token owner outside role range");}};
  checkOwners(fm,0,21);checkOwners(clos,21,27);checkOwners(partial,27,56);checkOwners(final,27,56);
  for(uint32_t core=0;core<56;++core){auto& range=plan_.ranges[core];range.sendBegin=plan_.sends.size();range.taskBegin=plan_.tasks.size();
   for(auto item:fm)if(index(item,"owner")==core){t::Send s{};s.destination=number(item,"destination");s.source=number(item,"source_row");s.remoteReady=number(item,"remote_ready");s.peer=index(item,"peer");s.owner=core;plan_.sends.push_back(s);}
   for(auto item:clos)if(index(item,"owner")==core){t::Send s{};s.destination=number(item,"destination");s.source=number(item,"source");s.localReady=number(item,"local_ready");s.remoteReady=number(item,"remote_ready");s.peer=index(item,"peer");s.owner=core;s.sourceIsStage=1;s.lane=index(item,"lane");plan_.sends.push_back(s);}
   auto append=[&](const py::tuple& entries){for(auto item:entries)if(index(item,"owner")==core){t::Task task{};task.destination=number(item,"destination");task.owner=core;task.final=item.attr("final").cast<bool>();task.token=index(item,"token");auto ready=item.attr("local_ready");if(!ready.is_none())task.localReady=ready.cast<uint64_t>();
    const py::tuple inputs=item.attr("inputs");if(inputs.size()>8)throw std::invalid_argument("Too many token inputs");task.count=inputs.size();
    for(size_t k=0;k<inputs.size();++k){auto in=inputs[k];auto& dst=task.inputs[k];dst.address=number(in,"address");dst.weight=in.attr("weight").cast<float>();const auto kind=in.attr("kind").cast<std::string>();if(kind!="expert"&&kind!="fm"&&kind!="clos")throw std::invalid_argument("Unknown token input kind");dst.local=kind=="expert";auto flag=in.attr("ready");if(!flag.is_none())dst.ready=flag.cast<uint64_t>();}
    plan_.tasks.push_back(task);}};
   append(partial);append(final);range.sendCount=plan_.sends.size()-range.sendBegin;range.taskCount=plan_.tasks.size()-range.taskBegin;
  }
  if(plan_.sends.size()!=fm.size()+clos.size()||plan_.tasks.size()!=partial.size()+final.size())throw std::invalid_argument("Token plan lost records during partitioning");
  if(plan_.sends.size()>UINT32_MAX||plan_.tasks.size()>UINT32_MAX)throw std::invalid_argument("Token descriptor count overflow");
  c.sendCount=static_cast<uint32_t>(plan_.sends.size());c.taskCount=static_cast<uint32_t>(plan_.tasks.size());token_host::Validate(plan_,session_->rank(),session_->capacity());
  identity_={0x544f4b31,c.capacity,c.bankBytes,c.controlOffset,c.bs,21,6,29,1};const bool initialized=session_->check_wave_pin(identity_,stream);
  auto torch=py::module_::import("torch");auto device=py::str("npu:"+std::to_string(device_));
  auto copy=[&](const void* data,size_t size){auto tensor=torch.attr("empty")(py::make_tuple(std::max<size_t>(32,size)),py::arg("dtype")=torch.attr("uint8"),py::arg("device")=device);if(size&&aclrtMemcpy(reinterpret_cast<void*>(ptr(tensor)),size,data,size,ACL_MEMCPY_HOST_TO_DEVICE)!=ACL_SUCCESS)throw std::runtime_error("Token descriptor upload failed");buffers_.push_back(tensor);};
  copy(&c,sizeof(c));copy(plan_.sends.data(),plan_.sends.size()*sizeof(t::Send));copy(plan_.tasks.data(),plan_.tasks.size()*sizeof(t::Task));copy(plan_.ranges.data(),sizeof(plan_.ranges));
  std::array<int,128> owners;owners.fill(-1);for(const auto& s:plan_.sends)if(s.sourceIsStage){const uint32_t qp=s.owner-21;owners[s.peer*8+qp]=3+qp;}
  auto inspection=torch.attr("empty")(py::make_tuple(1024),py::arg("dtype")=torch.attr("int64"),py::arg("device")=device);std::array<ep16_wave::InspectionRow,128> rows{};
  deep_ep::launch_inspect_ep16_wave(reinterpret_cast<void*>(ptr(inspection)),c.rank,reinterpret_cast<void*>(stream));
  if(aclrtSynchronizeStream(reinterpret_cast<aclrtStream>(stream))!=ACL_SUCCESS||aclrtMemcpy(rows.data(),sizeof(rows),reinterpret_cast<void*>(ptr(inspection)),sizeof(rows),ACL_MEMCPY_DEVICE_TO_HOST)!=ACL_SUCCESS)throw std::runtime_error("Token queue inspection failed");
  auto counts=ep16_wave::ValidateInspection(rows,c.rank,owners);allocated_=counts.allocated;active_=counts.active;
  if(!initialized){auto* base=static_cast<uint8_t*>(session_->workspace());const uint64_t flags=token_host::kBase+(4ULL*512*8+6ULL*512)*7168;const uint64_t flagBytes=c.flagsCount*32ULL;
   for(uint32_t bank=0;bank<2;++bank)if(aclrtMemset(base+flags+bank*c.bankBytes,flagBytes,0,flagBytes)!=ACL_SUCCESS)throw std::runtime_error("Token flags reset failed");
   if(aclrtMemset(base+c.controlOffset,token_host::kControlBytes,0,token_host::kControlBytes)!=ACL_SUCCESS) {
    throw std::runtime_error("Token control reset failed");
   }
   session_->remember_wave_pin(identity_,stream);
  }
  {py::gil_scoped_release release;session_->barrier(true);}
 }
 py::object allocate_registered_expert_view(uint64_t rows){
  session_->check_wave_pin(identity_,stream_);wave_host::ExpertViewBytes(rows,plan_.required,session_->capacity());
  if(!registeredExpert_.is_none()){if(registeredExpert_.attr("size")(0).cast<uint64_t>()!=rows)throw std::invalid_argument("Token registered expert row count changed");return registeredExpert_;}
  auto lease=std::make_shared<wave_host::ExpertViewLease>(session_->wave_view_count());auto* address=static_cast<uint8_t*>(session_->workspace())+plan_.required;
  auto view=at_npu::native::from_blob(address,{static_cast<int64_t>(rows),3584},[lease](void*){(void)lease;},at::TensorOptions().dtype(at::kBFloat16));registeredExpert_=py::cast(view);registeredExpert_.attr("_ep16_token_session")=sessionObject_;return registeredExpert_;
 }
 void launch(py::object expert,py::object output,uintptr_t stream){
  if(stream!=stream_) {
   throw std::invalid_argument("Token launch stream changed");
  }
  session_->check_wave_pin(identity_,stream);tensor(expert);tensor(output);
  if(output.attr("size")(0).cast<uint64_t>()!=plan_.config.bs||(plan_.hasRows&&expert.attr("size")(0).cast<uint64_t>()<=plan_.maxRow))throw std::invalid_argument("Token tensor shape does not cover plan");
  const auto base=reinterpret_cast<uint64_t>(session_->workspace()),e=ptr(expert),o=ptr(output);const uint64_t eb=expert.attr("numel")().cast<uint64_t>()*2,ob=uint64_t(plan_.config.bs)*7168;
  auto overlap=[](uint64_t a,uint64_t n,uint64_t b,uint64_t m){return n&&m&&(a<=b?b-a<n:a-b<m);};
  if(e%32||o%32||overlap(e,eb,o,ob)||overlap(o,ob,base,session_->capacity())||overlap(e,eb,base,plan_.required))throw std::invalid_argument("Token tensor alignment/overlap invalid");
  const uint64_t end=std::min<uint64_t>(session_->capacity(),4ULL<<30);
  if(overlap(e,eb,base,session_->capacity())&&(e<base||e-base<plan_.required||e-base>end||eb>end-(e-base)))throw std::invalid_argument("Token expert overlaps reserved workspace");
  if(!expert_.is_none()&&(ptr(expert_)!=e||ptr(output_)!=o)) {
   throw std::invalid_argument("Token graph tensor binding changed");
  }
  expert_=expert;output_=output;
  std::array<void*,4> pointers{};for(size_t i=0;i<4;++i)pointers[i]=reinterpret_cast<void*>(ptr(buffers_[i]));
  py::gil_scoped_release release;deep_ep::launch_ep16_token(base,e,o,pointers[0],pointers[1],pointers[2],pointers[3],reinterpret_cast<void*>(stream));
 }
 uint32_t allocated()const{return allocated_;}uint32_t active()const{return active_;}
};
inline void bind_ep16_token(py::module_& m){py::class_<PreparedEp16Token,std::shared_ptr<PreparedEp16Token>>(m,"PreparedEp16Token")
 .def("allocate_registered_expert_view",&PreparedEp16Token::allocate_registered_expert_view).def("launch",&PreparedEp16Token::launch)
 .def_property_readonly("allocated_jettys",&PreparedEp16Token::allocated).def_property_readonly("active_jettys",&PreparedEp16Token::active);
 m.def("prepare_ep16_token",[](py::object s,py::object p,uintptr_t stream){return std::make_shared<PreparedEp16Token>(s,p,stream);});}
}
