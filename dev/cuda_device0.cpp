// Host probe for build.sh on mixed GPU hosts. No context or kernel required.
#include <cuda.h>
#include <cstdio>
#include <dlfcn.h>

int main() {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 1;
    auto init = reinterpret_cast<decltype(&cuInit)>(dlsym(lib, "cuInit"));
    auto get = reinterpret_cast<decltype(&cuDeviceGet)>(dlsym(lib, "cuDeviceGet"));
    auto attr = reinterpret_cast<decltype(&cuDeviceGetAttribute)>(dlsym(lib, "cuDeviceGetAttribute"));
    CUdevice dev;
    int major, minor;
    if (!init || !get || !attr || init(0) != CUDA_SUCCESS || get(&dev, 0) != CUDA_SUCCESS ||
        attr(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
        attr(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) return 1;
    std::printf("%d%d\n", major, minor);
}
