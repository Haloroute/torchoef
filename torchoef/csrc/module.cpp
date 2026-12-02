#define PY_SSIZE_T_CLEAN
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030a0000
#endif

#include <Python.h>

namespace {

static struct PyModuleDef torchoef_c_module = {
    PyModuleDef_HEAD_INIT,
    "_C",
    "torchoef CUDA accelerated scan extension",
    -1,
    nullptr,
};

} // namespace

PyMODINIT_FUNC PyInit__C(void) {
    return PyModule_Create(&torchoef_c_module);
}
