#pragma once
#include <pybind11/pybind11.h>
#include "runtime/session.hpp"
#include "runtime/clos_urma_inspection.hpp"
#include "kernels/ep/inspect_clos_urma.hpp"
namespace deepep {
inline void bind_clos_urma_inspect(pybind11::module_& module) {
 module.def("low_latency_clos_urma_inspect",[](Session& session,uintptr_t stream){
  namespace py=pybind11;
  if(!session.clos_urma() || !stream)throw std::invalid_argument("Inspection requires Clos URMA Session and stream");
  session.workspace();int device=-1;
  if(aclrtGetDevice(&device)!=ACL_SUCCESS)throw std::runtime_error("Cannot get inspection device");
  auto torch=py::module_::import("torch");
  auto buffer=torch.attr("empty")(py::make_tuple(1024),py::arg("dtype")=torch.attr("int64"),py::arg("device")=py::str("npu:"+std::to_string(device)));
  auto pointer=buffer.attr("data_ptr")().cast<uintptr_t>();
  deep_ep::launch_inspect_clos_urma(reinterpret_cast<void*>(pointer),session.rank(),reinterpret_cast<void*>(stream));
  if(aclrtSynchronizeStream(reinterpret_cast<aclrtStream>(stream))!=ACL_SUCCESS)throw std::runtime_error("Clos inspection failed");
  std::array<clos_urma_inspection::InspectionRow,128> rows{};
  if(aclrtMemcpy(rows.data(),sizeof(rows),reinterpret_cast<void*>(pointer),sizeof(rows),ACL_MEMCPY_DEVICE_TO_HOST)!=ACL_SUCCESS)throw std::runtime_error("Clos inspection readback failed");
  std::array<int,128> owners;owners.fill(-1);uint32_t ordinal=0;
  for(uint32_t group=0;group<4;++group)if(group!=uint32_t(session.rank())/4){
   for(uint32_t peer=4*group;peer<4*group+4;++peer)
    for(uint32_t lane=0;lane<2;++lane){const auto qp=2*ordinal+lane;owners[peer*8+qp]=3+qp;}
   ++ordinal;
  }
  auto result=clos_urma_inspection::ValidateInspection(rows,session.rank(),owners);
  if(result.active!=6)throw std::runtime_error("Clos inspection requires six independent active physical queues");
  session.remember_clos_urma_inspection();
  py::dict report;report["allocated"]=result.allocated;report["active"]=result.active;return report;
 },pybind11::arg("session"),pybind11::arg("stream_address"));
}
}
