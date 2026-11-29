# TileXR native RDMA experiment

Host transport is copied from LingquLab/TileXR commit `0797410beab1da40800611affc9c512cd42525ba`. Device headers are copied from `dispatch/dispatch-release/third_party/TileXR/include` at dual-landing commit `f8ef0e5fa7850c74fa206a7a3e531d1451743a0c`, including its documented CQ/context extensions (see NOTICE.upstream.md). Original notices are retained.

DeepEP owns allocations and local IPC. This subset owns native RDMA QPs, MR registrations and device queue views; it does not instantiate a TileXR communicator or launch TileXR AOT kernels. Native setup uses the existing EP process group to exchange connection metadata. Build is opt-in; no Host RDMA fallback.
