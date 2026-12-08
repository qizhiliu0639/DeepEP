#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "runtime/session.hpp"
#include "runtime/ep16_wave_inspection.hpp"
#include "kernels/ep/inspect_ep16_wave.hpp"
namespace deepep {
inline void bind_ep16_wave_inspect(pybind11::module_& module)
{
    namespace py=pybind11;
    module.def("inspect_ep16_wave",[](Session& session,py::object output,
                                      std::array<int,128> owners,uintptr_t stream_address) {
        if(!session.compact11() || session.world()!=16 || !stream_address)
            throw std::invalid_argument("Inspection requires compact11 EP16 and a stream");
        session.workspace(); // Context/lifetime validation before any launch.
        if(py::str(output.attr("dtype")).cast<std::string>()!="torch.int64" ||
           py::str(output.attr("device").attr("type")).cast<std::string>()!="npu" ||
           !output.attr("is_contiguous")().cast<bool>() || output.attr("numel")().cast<int64_t>()!=1024)
            throw std::invalid_argument("Inspection output must be contiguous NPU int64[128,8]");
        int32_t device=0;
        if(aclrtGetDevice(&device)!=ACL_SUCCESS || output.attr("device").attr("index").cast<int>()!=device)
            throw std::invalid_argument("Inspection output is on another NPU");
        void* ptr=reinterpret_cast<void*>(output.attr("data_ptr")().cast<uintptr_t>());
        std::array<ep16_wave::InspectionRow,128> rows{};
        {
            py::gil_scoped_release release;
            deep_ep::launch_inspect_ep16_wave(ptr,session.rank(),reinterpret_cast<void*>(stream_address));
            if(aclrtSynchronizeStream(reinterpret_cast<aclrtStream>(stream_address))!=ACL_SUCCESS ||
               aclrtMemcpy(rows.data(),sizeof(rows),ptr,sizeof(rows),ACL_MEMCPY_DEVICE_TO_HOST)!=ACL_SUCCESS)
                throw std::runtime_error("Inspection device execution/readback failed");
        }
        const auto counts=ep16_wave::ValidateInspection(rows,session.rank(),owners);
        py::dict result;
        result["allocated"]=counts.allocated; result["active"]=counts.active;
        result["owners"]=owners; result["validated"]=true;
        return result;
    },py::arg("session"),py::arg("output"),py::arg("owners"),py::arg("stream_address"),
       "Untimed synchronous queue inspection; must run outside graph capture.");
}
}
