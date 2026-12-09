#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <memory>
#include <torch/extension.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include "runtime/session.hpp"
#include "host/data_plane/shmem_host_rma.h"
#include "runtime/ep16_wave_bound_plan.hpp"
#include "runtime/ep16_wave_inspection.hpp"
#include "kernels/ep/ep16_wave.hpp"
#include "kernels/ep/inspect_ep16_wave.hpp"
namespace deepep {
namespace py=pybind11;
class PreparedEp16Wave {
 py::object sessionObject_;
 Session* session_;
 wave_host::Plan plan_;
 Session::WaveIdentity identity_{};
 uintptr_t stream_;
 std::vector<py::object> buffers_;
 py::object expert_=py::none(), output_=py::none(), registeredExpert_=py::none();
 int device_=0;
 uint32_t allocated_=0,active_=0;
 static uintptr_t ptr(const py::object& tensor){return tensor.attr("data_ptr")().cast<uintptr_t>();}
 void tensor(const py::object& t) const {
  if(py::str(t.attr("dtype")).cast<std::string>()!="torch.bfloat16" ||
     py::str(t.attr("device").attr("type")).cast<std::string>()!="npu" ||
     t.attr("device").attr("index").cast<int>()!=device_ ||
     !t.attr("is_contiguous")().cast<bool>() || t.attr("dim")().cast<int>()!=2 ||
     t.attr("size")(1).cast<int64_t>()!=3584)
   throw std::invalid_argument("Wave tensors must be contiguous BF16 [rows,3584] on the Session NPU");
 }
 public:
 PreparedEp16Wave(py::object session,py::object plan,uintptr_t stream):
  sessionObject_(std::move(session)),session_(&sessionObject_.cast<Session&>()),stream_(stream) {
  if(!stream || !session_->compact11() || session_->world()!=16)
   throw std::invalid_argument("Wave prepare requires compact11 EP16 and a non-null stream");
  session_->workspace();
  if(aclrtGetDevice(&device_)!=ACL_SUCCESS)throw std::runtime_error("Cannot get current NPU");
  auto bytes=[&](const char* name){return plan.attr(name).cast<std::string>();};
  auto configs=wave_host::Decode<deep_ep::ep16_wave::Config>(bytes("config"));
  if(configs.size()!=1)throw std::invalid_argument("Wave config must contain exactly 96 bytes");
  plan_.config=configs[0];
  plan_.sends=wave_host::Decode<deep_ep::ep16_wave::Send>(bytes("sends"));
  plan_.tasks=wave_host::Decode<deep_ep::ep16_wave::Task>(bytes("tasks"));
  plan_.sendRanges=wave_host::Decode<deep_ep::ep16_wave::Range>(bytes("send_ranges"));
  plan_.taskRanges=wave_host::Decode<deep_ep::ep16_wave::Range>(bytes("task_ranges"));
  plan_.incoming=wave_host::Decode<deep_ep::ep16_wave::Link>(bytes("incoming"));
  plan_.outgoing=wave_host::Decode<deep_ep::ep16_wave::Link>(bytes("outgoing"));
  plan_.required=plan.attr("required_bytes").cast<uint64_t>();
  wave_host::Validate(plan_,session_->rank(),session_->capacity());
  const auto& c=plan_.config;
  identity_={c.topology,c.capacity,c.stride,c.fixedOwner,c.waveTokens,c.sendCores,c.fmTransport,c.closTransport,c.closOwners,c.fmOwnersPerPeer};
  const bool initialized=session_->check_wave_pin(identity_,stream);
  auto torch=py::module_::import("torch");
  auto device=py::str("npu:"+std::to_string(device_));
  // Bind both workspace banks while preparation is outside Graph capture.
  // Local expert/output rows retain indices; their bases remain launch-bound.
  const deep_ep::ep16_wave::Layout boundLayout(static_cast<deep_ep::ep16_wave::Topology>(c.topology),c.capacity,c.stride,c.fixedOwner);
  const auto base=reinterpret_cast<uint64_t>(session_->workspace());
  std::array<uint64_t,deep_ep::ep16_wave::kRanks> peers{};
  peers[c.rank]=base;
  for(const auto& task:plan_.tasks)if(task.remote&&!peers[task.peer]) {
   peers[task.peer]=reinterpret_cast<uint64_t>(aclshmem_ptr(session_->workspace(),task.peer));
   if(!peers[task.peer])throw std::invalid_argument("Wave partial destination has no peer mapping");
  }
  const auto bound=wave_host::BindBanks(plan_,boundLayout,base,peers);
  auto copy=[&](const void* source,size_t size) {
   auto t=torch.attr("empty")(py::make_tuple(std::max<size_t>(size,32)),py::arg("dtype")=torch.attr("uint8"),py::arg("device")=device);
   if(size&&aclrtMemcpy(reinterpret_cast<void*>(ptr(t)),size,source,size,ACL_MEMCPY_HOST_TO_DEVICE)!=ACL_SUCCESS)
    throw std::runtime_error("Wave bound descriptor copy failed");
   buffers_.push_back(t);
  };
  copy(&bound.config,sizeof(bound.config));
  copy(bound.sends.data(),bound.sends.size()*sizeof(deep_ep::ep16_wave::Send));
  copy(bound.tasks.data(),bound.tasks.size()*sizeof(deep_ep::ep16_wave::Task));
  for(const char* name:{"send_ranges","task_ranges","incoming","outgoing"}) {
   const auto data=bytes(name);copy(data.data(),data.size());
  }
  std::array<int,128> owners; owners.fill(-1);
  for(const auto& l:plan_.outgoing)if(l.transport==1){const auto qp=l.peer/4==c.rank/4?0:l.owner-3*c.fmOwnersPerPeer;auto& owner=owners[l.peer*8+qp];
   if(owner!=-1&&owner!=int(l.owner))throw std::invalid_argument("Conflicting wave QP owners");
   owner=l.owner;
  }
  auto inspection=torch.attr("empty")(py::make_tuple(1024),py::arg("dtype")=torch.attr("int64"),py::arg("device")=device);
  std::array<ep16_wave::InspectionRow,128> rows{};
  const auto inspectionPtr=ptr(inspection);
  {
   deep_ep::launch_inspect_ep16_wave(reinterpret_cast<void*>(inspectionPtr),c.rank,reinterpret_cast<void*>(stream));
   if(aclrtSynchronizeStream(reinterpret_cast<aclrtStream>(stream))!=ACL_SUCCESS)throw std::runtime_error("Wave inspection execution failed");
  }
  if(aclrtMemcpy(rows.data(),sizeof(rows),reinterpret_cast<void*>(ptr(inspection)),sizeof(rows),ACL_MEMCPY_DEVICE_TO_HOST)!=ACL_SUCCESS)
   throw std::runtime_error("Wave inspection readback failed");
  const auto counts=ep16_wave::ValidateInspection(rows,c.rank,owners,c.fmOwnersPerPeer); allocated_=counts.allocated;active_=counts.active;
  if(!initialized){
   const deep_ep::ep16_wave::Layout layout(static_cast<deep_ep::ep16_wave::Topology>(c.topology),c.capacity,c.stride,c.fixedOwner);
   deep_ep::reset_wave(reinterpret_cast<uintptr_t>(session_->workspace()),layout.control,reinterpret_cast<void*>(stream));
   if(aclrtSynchronizeStream(reinterpret_cast<aclrtStream>(stream))!=ACL_SUCCESS)throw std::runtime_error("Wave control reset failed");
   session_->remember_wave_pin(identity_,stream);
  }
  // Collective prepare: no peer may publish until every rank has reset once.
  { py::gil_scoped_release release; session_->barrier(true); }
 }
 py::object allocate_registered_expert_view(uint64_t rows) {
  session_->check_wave_pin(identity_,stream_);
  const auto bytes=wave_host::ExpertViewBytes(rows,plan_.required,session_->capacity());
  (void)bytes;
  if(!registeredExpert_.is_none()) {
   if(registeredExpert_.attr("size")(0).cast<uint64_t>()!=rows)
    throw std::invalid_argument("Registered expert view row count is fixed for this plan");
   return registeredExpert_;
  }
  auto lease=std::make_shared<wave_host::ExpertViewLease>(session_->wave_view_count());
  auto* address=static_cast<uint8_t*>(session_->workspace())+plan_.required;
  // One serialized workspace source area; plans may intentionally alias it.
  auto view=at_npu::native::from_blob(address,{static_cast<int64_t>(rows),3584},
      [lease](void*){(void)lease;},at::TensorOptions().dtype(at::kBFloat16));
  registeredExpert_=py::cast(view);
  registeredExpert_.attr("_ep16_wave_session")=sessionObject_;
  return registeredExpert_;
 }
 void launch(py::object expert,py::object output,uintptr_t stream) {
  if(stream!=stream_)throw std::invalid_argument("Wave launch stream differs from prepare stream");
  session_->check_wave_pin(identity_,stream);tensor(expert);tensor(output);
  if(output.attr("size")(0).cast<uint64_t>()!=plan_.config.bs ||
     (plan_.hasRows&&expert.attr("size")(0).cast<uint64_t>()<=plan_.maxRow))
   throw std::invalid_argument("Wave expert/output shape does not cover plan rows");
  const uintptr_t base=reinterpret_cast<uintptr_t>(session_->workspace()),e=ptr(expert),o=ptr(output);
  if(e%32 || o%32)throw std::invalid_argument("Wave tensor base must be 32-byte aligned");
  const uint64_t ebytes=expert.attr("numel")().cast<uint64_t>()*2,obytes=uint64_t(plan_.config.bs)*7168;
  auto overlap=[](uintptr_t a,uint64_t n,uintptr_t b,uint64_t m){return n && m && (a<=b?b-a<n:a-b<m);};
  if(overlap(e,ebytes,o,obytes)||overlap(o,obytes,base,session_->capacity())||overlap(e,ebytes,base,plan_.required))
   throw std::invalid_argument("Wave tensor overlaps output or protocol workspace");
  const uint64_t sourceEnd=std::min<uint64_t>(session_->capacity(),uint64_t(4)<<30);
  if(plan_.urmaExpert&&(e<base||e-base<plan_.required||e-base>sourceEnd||ebytes>sourceEnd-(e-base)))
   throw std::invalid_argument("URMA expert_out must reside in registered workspace [required_bytes,min(capacity,4GiB)); external tensor registration is unverified");
  if(overlap(e,ebytes,base,session_->capacity()) &&
     (e<base || e-base<plan_.required || e-base>sourceEnd || ebytes>sourceEnd-(e-base)))
   throw std::invalid_argument("Wave expert_out overlaps reserved Dispatch workspace banks");
  if(!expert_.is_none()&&(ptr(expert_)!=e||ptr(output_)!=o))throw std::invalid_argument("Prepared wave tensor bindings are fixed for graph lifetime");
  expert_=expert;output_=output;
  std::array<void*,7> p{};for(size_t i=0;i<p.size();++i)p[i]=reinterpret_cast<void*>(ptr(buffers_[i]));
  py::gil_scoped_release release;
  deep_ep::launch_wave(base,e,o,p[0],p[1],p[2],p[3],p[4],p[5],p[6],reinterpret_cast<void*>(stream));
 }
 uint32_t allocated()const{return allocated_;} uint32_t active()const{return active_;}
};
inline void bind_ep16_wave(py::module_& m){
 py::class_<PreparedEp16Wave,std::shared_ptr<PreparedEp16Wave>>(m,"PreparedEp16Wave")
  .def("allocate_registered_expert_view",&PreparedEp16Wave::allocate_registered_expert_view,py::arg("rows"))
  .def("launch",&PreparedEp16Wave::launch,py::arg("expert_out"),py::arg("output"),py::arg("stream_address"))
  .def_property_readonly("allocated_jettys",&PreparedEp16Wave::allocated)
  .def_property_readonly("active_jettys",&PreparedEp16Wave::active);
 m.def("prepare_ep16_wave",[](py::object s,py::object p,uintptr_t stream){return std::make_shared<PreparedEp16Wave>(s,p,stream);},py::arg("session"),py::arg("plan"),py::arg("stream_address"),
  "Collective untimed preparation: all sixteen ranks must participate. Use allocate_registered_expert_view(rows) for URMA expert output.");
}
}
