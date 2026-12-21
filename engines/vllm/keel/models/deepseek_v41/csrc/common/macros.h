#pragma once

// Shared host/device qualifier macros for Keel DeepSeek V4.1 SM90a kernels.

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif
