import pycuda.autoinit
import pycuda.driver as drv
import numpy as np
from pycuda.compiler import SourceModule

print("Inicializando calculo en GPU con PyCUDA...")

a = np.random.randn(400).astype(np.float32)
dest = np.zeros_like(a)

mod = SourceModule("""
  __global__ void multiply_them(float *dest, float *a)
  {
    const int i = threadIdx.x;
    dest[i] = a[i] * 2.0;
  }
""")

multiply_them = mod.get_function("multiply_them")
multiply_them(drv.Out(dest), drv.In(a), block=(400,1,1), grid=(1,1))

print("Primeros 5 resultados:", dest[:5])
print("Calculo en GPU terminado.")