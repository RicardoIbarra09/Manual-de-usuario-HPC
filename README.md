# Clúster HPC: Manual de Usuario

Para garantizar la equidad en la asignación de recursos y proteger la estabilidad de los servidores, **todo el procesamiento computacional intensivo debe ser canalizado a través del gestor de colas Slurm**.

---

## Tabla de Contenidos
1. [Acceso al servidor (SSH)](#1-acceso-al-servidor-ssh)
2. [Configuración inicial (Tu entorno local)](#2-configuración-inicial-tu-entorno-local)
3. [Arquitectura y reglas de uso](#3-arquitectura-y-reglas-de-uso)
4. [Comandos básicos](#4-comandos-básicos)
5. [Ejecución en GPU (Ejemplo en PyCUDA)](#5-ejecución-en-gpu-ejemplo-en-pycuda)
6. [Ejecución en GPU (Ejemplo en CUDA C/C++)](#6-ejecución-en-gpu-ejemplo-en-cuda-cc)
7. [Ubicación de los resultados](#7-ubicación-de-los-resultados)
8. [Preguntas Frecuentes (FAQ)](#8-preguntas-frecuentes-faq)

---

## 1. Acceso al servidor (SSH)

Para trabajar en el clúster, debes conectarte al nodo maestro a través del protocolo SSH.

### Desde Linux o macOS

Abre tu terminal y ejecuta:

```bash
ssh tu_usuario@direccion_ip_del_servidor
```
Por ejemplo:
```bash
ssh user_tele_cp_01@148.247.210.68
```
**Nota:**  
148.247.210.68 Es la IP del servidor que contiene la tarjeta gráfica.



### Desde Windows

- **PowerShell o CMD**:  
  Los sistemas Windows 10 y 11 ya incluyen SSH de forma nativa.  
  Escribe el mismo comando que en Linux:

  ```bash
  ssh tu_usuario@direccion_ip_del_servidor
  ```

- **PuTTY**:  
  Si prefieres una herramienta clásica con interfaz gráfica:
  - Descarga PuTTY
  - Ingresa la IP del servidor en "Host Name"
  - Asegúrate de usar el Puerto 22
  - Haz clic en "Open"

---

## 2. Configuración inicial (Tu entorno local)

El servidor utiliza **CentOS 7**.  
Debido a que es un sistema compartido y no posees permisos de superusuario (root), **todas las instalaciones deben realizarse de forma local en tu carpeta personal**.

Esto garantiza que:

- No haya conflictos entre librerías de distintos usuarios  
- Cada quien tenga las versiones que necesite  



### Paso 1: Ejecutar el script de configuración automatizada

Se preparó un script llamado `run.sh` en tu carpeta personal.  
Este script realizará automáticamente lo siguiente:

1. Instalará **Anaconda** (gestor de entornos y paquetes).
2. Instalará python 3.10.
2. Configurará **Mamba** (motor más rápido que Conda para instalar librerías).
3. Instalará y parchará **PyCUDA** para que reconozca correctamente la GPU Tesla del nodo `cinv01`.

Para ejecutarlo:

```bash
./run.sh nombre_de_tu_entorno
```

**Nota:**  
Si no especificas un nombre (solo ejecutas `./run.sh`), el sistema creará uno por defecto llamado `computoParalelo`.

---

### Paso 2: Validación del entorno

Una vez finalizado el script, tu terminal se reiniciará automáticamente para reflejar los cambios.

Para verificar que la GPU es accesible desde tu cuenta:

```bash
conda activate nombre_de_tu_entorno
python vector_math.py
```

Si ves el mensaje: `Calculo en GPU terminado` junto con resultados numéricos, entonces tu configuración ha sido exitosa.

## 3. Arquitectura y reglas de uso

El clúster se encuentra estructurado en dos particiones (colas) lógicas, diseñadas para procesar diferentes tipos de cargas de trabajo. Es fundamental seleccionar la partición adecuada para las características de cada experimento:

| Característica | Partición CPU (`cpu-part`) | Partición GPU (`gpu-part`) |
| :--- | :--- | :--- |
| **Hardware** | Nodo `cinv02` (Solo CPU) | Nodo `cinv01` (GPU Tesla + CPU) |
| **Uso Ideal** | C/C++, Python estándar, simulaciones CPU. | CUDA, Deep Learning, PyCUDA, TensorFlow. |
| **Horario de Operación**| **24 Horas** (Operación continua) | **Exclusivo Nocturno (20:00 a 08:00 hrs)** |
| **Tiempo Máximo** | 15 días continuos por trabajo. | **2 horas máximo** por trabajo. |
| **Asignación** | **Por defecto** (Si no se especifica). | Requiere solicitud explícita (`-p gpu-part`). |

> **NOTA SOBRE EL HORARIO DE GPU:** Los trabajos pueden ser enviados a la cola `gpu-part` en cualquier momento del día. Si el envío se realiza entre las 08:00 y las 19:59 hrs, el trabajo permanecerá en estado *Pendiente* y su ejecución iniciará automáticamente a las 20:00 hrs. El usuario no necesita mantener su sesión activa.

---

## 4. Comandos básicos

Comandos fundamentales para la interacción diaria con el gestor de colas desde la terminal:

* `sbatch <script.sh>`: Envía un trabajo a la cola de procesamiento.
* `squeue -u <usuario>`: Muestra el estado actual de los trabajos del usuario.
  * **R (Running):** En ejecución.
  * **PD (Pending):** En espera. Si la razón es `(PartitionDown)`, el trabajo espera el turno nocturno.
* `scancel <ID_trabajo>`: Cancela un trabajo en espera o en ejecución.

---

## 5. Ejecución en GPU (Ejemplo en PyCUDA)

Procedimiento para enviar un código que requiere aceleración por hardware (CUDA).

### 5.1. Código Fuente (`vector_math.py`)
```python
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
```

### 5.2. Script de Envío (`lanzar_pycuda.sh`)
Es **obligatorio** declarar la partición de GPU y solicitar explícitamente el recurso de hardware (`--gres=gpu:1`).

```bash
#!/bin/bash
#SBATCH --job-name=Prueba_PyCUDA
#SBATCH --output=resultado_gpu_%j.txt
#SBATCH --error=error_gpu_%j.txt

# --- REGLAS ESTRICTAS PARA ASIGNACIÓN DE GPU ---
#SBATCH --partition=gpu-part       # Requisito obligatorio para GPU
#SBATCH --gres=gpu:1               # Solicita 1 unidad GPU
#SBATCH --time=01:30:00            # Límite máximo permitido: 2 horas
#SBATCH --ntasks=1                 # Un solo proceso principal
#SBATCH --mem=16G                  # Solicita 16 GB de RAM del sistema

# --- PREPARACIÓN DEL ENTORNO DE SOFTWARE (Ejemplo con CONDA) ---
# 1. Inicializar Conda (El usuario debe ajustar la ruta donde tenga instalado miniconda3/anaconda3)
source ~/miniconda3/bin/activate

echo "Trabajo iniciado a las: $(date)"
echo "Nodo asignado: $(hostname)"
echo "Tarjetas GPU asignadas: $CUDA_VISIBLE_DEVICES"

# --- EJECUCIÓN DEL SCRIPT ---
python vector_math.py

echo "Trabajo finalizado a las: $(date)"
```

### 5.3. Envío a la cola
```bash
sbatch lanzar_pycuda.sh
```

---

### 6. Ejecución en GPU (Ejemplo en CUDA C/C++)

El procedimiento para enviar programas escritos nativamente en C/C++ para la tarjeta gráfica es idéntico en cuanto a las directivas de Slurm. La diferencia principal radica en la necesidad de compilar el código previamente utilizando el compilador de NVIDIA (`nvcc`).

**Paso 1: Código fuente (`vector_math.cu`)**
*(Nota: Los archivos de CUDA C/C++ utilizan la extensión `.cu`)*

```cpp
#include <stdio.h>

// Función "Kernel" que se ejecuta físicamente en la GPU
__global__ void hola_desde_gpu() {
    printf("¡Hola desde el hilo %d de la GPU!\n", threadIdx.x);
}

int main() {
    printf("Iniciando programa en CPU...\n");

    // Lanzamiento de 5 hilos en la GPU
    hola_desde_gpu<<<1, 5>>>();
    
    // Sincronización para esperar a que la GPU termine
    cudaDeviceSynchronize(); 

    printf("Trabajo en GPU terminado.\n");
    return 0;
}
```

**Paso 2: Compilación**
El código debe ser compilado en la terminal del nodo maestro antes de enviarlo a la cola, utilizando el compilador del CUDA Toolkit:
```bash
nvcc vector_math.cu -o vector_math.out
```

**Paso 3: Script de Envío (`lanzar_cuda_c.sh`)**
Las directivas de recursos (`#SBATCH`) son idénticas a las utilizadas en el ejemplo de Python.

```bash
#!/bin/bash
#SBATCH --job-name=CUDA_C
#SBATCH --output=resultado_cuda_%j.txt
#SBATCH --error=error_cuda_%j.txt

# --- REGLAS ESTRICTAS PARA ASIGNACIÓN DE GPU ---
#SBATCH --partition=gpu-part       # Requisito obligatorio para GPU
#SBATCH --gres=gpu:1               # Solicita 1 unidad GPU
#SBATCH --time=01:30:00            # Límite máximo permitido: 2 horas
#SBATCH --ntasks=1                 # Un solo proceso principal

# --- PREPARACIÓN DEL ENTORNO ---
# Eliminar el símbolo '#' si se requieren módulos específicos:
# module load cuda/11.8

echo "Trabajo iniciado a las: $(date)"
echo "Tarjetas GPU asignadas: $CUDA_VISIBLE_DEVICES"

# --- EJECUCIÓN DEL BINARIO COMPILADO ---
./vector_math.out

echo "Trabajo finalizado a las: $(date)"
```

**Paso 4: Envío a la cola**
```bash
sbatch lanzar_cuda_c.sh
```
---

## 7. Ubicación de los resultados

Una vez finalizada la ejecución de un trabajo en el clúster, los resultados estarán disponibles en el mismo directorio (carpeta) desde el cual se ejecutó el comando `sbatch`. 

* **Salida de consola (Logs):** Todos los textos, advertencias o resultados numéricos que el programa imprima en pantalla se guardarán automáticamente en los archivos de texto definidos por las directivas `--output` y `--error` dentro del script (por ejemplo, `resultado_gpu_12345.txt`).
* **Archivos generados:** Cualquier archivo exportado físicamente por el código se almacenará por defecto en este mismo directorio, a menos que el código fuente del usuario especifique una ruta absoluta distinta.

---

## 8. Preguntas Frecuentes (FAQ)

**P: Un trabajo enviado a la partición GPU muestra el estado `PD (PartitionDown)` en `squeue`. ¿Hay un error?**
> **R:** No, es el comportamiento esperado. Este estado confirma que el trabajo fue enviado fuera del horario de operación nocturno. El sistema ha reservado el lugar en la fila y lo procesará de manera automática a las 20:00 hrs.

**P: ¿Qué sucede si el usuario desconoce el tiempo exacto que tardará su entrenamiento o simulación en la GPU? ¿Qué valor debe colocar en `--time`?**
> **R:** Para la partición `gpu-part`, el tiempo máximo permitido es estrictamente de 2 horas (`02:00:00`). Si hay incertidumbre sobre la duración, se recomienda solicitar el límite máximo (`#SBATCH --time=02:00:00`). Es importante comprender que si el proceso requiere más tiempo, el sistema lo cancelará al alcanzar dicho límite. Por ello, para trabajos largos en GPU, es **responsabilidad del usuario** implementar en su código la generación de "checkpoints" regulares. De esta manera, el usuario podrá reanudar su entrenamiento desde el último punto guardado durante la siguiente ventana nocturna, enviando un nuevo trabajo a la cola.

**P: Si un trabajo termina antes del tiempo estipulado en la directiva `--time`, ¿el proceso se queda "colgado" bloqueando el nodo hasta que se agote el tiempo estipulado?**
> **R:** No, el trabajo finaliza de inmediato. El parámetro `--time` funciona exclusivamente como un **límite máximo** de seguridad, no como un tiempo de retención obligatorio. En el instante exacto en que el código del usuario termina de ejecutar su última instrucción (o si el programa se detiene por un error en el código), Slurm da por concluido el trabajo, guarda los archivos de salida y libera la tarjeta gráfica o los procesadores de manera instantánea. Los recursos vuelven al estado disponible (`IDLE`) para el siguiente usuario en la fila.

**P: Me di cuenta de que mi código tiene un error o envié el script con los parámetros equivocados. ¿Cómo puedo detenerlo?**
> **R:** Si el trabajo está en fila o ya se está ejecutando, el usuario puede abortarlo en cualquier momento utilizando el comando `scancel`. Primero, se debe ejecutar `squeue -u <usuario>` para identificar el número de identificación del trabajo (Columna `JOBID`). Posteriormente, se ejecuta `scancel <JOBID>` (por ejemplo: `scancel 15792`). El trabajo será eliminado de la cola inmediatamente. Para evitar esto, se recomienda hacer pruebas locales antes de eviar el trabajo a la cola.

**P: Mi trabajo ya no aparece cuando ejecuto `squeue`. ¿Cómo sé si terminó correctamente o si falló?**
> **R:** El comando `squeue` únicamente muestra los trabajos "vivos" (en ejecución o en espera). Una vez que un trabajo concluye (ya sea por éxito, error o límite de tiempo), desaparece de esta lista. Para verificar el resultado, el usuario debe abrir el archivo de texto de salida (ej. `resultado_C_15792.txt`) o el archivo de error (`error_C_15792.txt`) que se generan en su directorio.

**P: Si mi programa ya está compilado en un archivo `.out` (C/C++ o CUDA), ¿aún necesito activar mi entorno virtual de Conda dentro del script de Slurm?**
> **R:** **Sí, es estrictamente necesario.** En sistemas Linux, los binarios compilados utilizan enlaces dinámicos (Dynamic Linking). Esto significa que el archivo `.out` necesita acceder a las librerías compartidas (`.so`) que existen dentro del entorno virtual durante su ejecución. Si el entorno no se activa, el trabajo fallará con un error de "shared libraries not found".

**P: ¿Cómo activo correctamente mi entorno de Conda dentro del script de `sbatch`?**
> **R:** El comando tradicional `conda activate mi_env` suele fallar dentro de los scripts de ejecución por lotes (bash no interactivo). La manera correcta y a prueba de fallos para activar un entorno de Anaconda/Miniconda en Slurm es utilizando el comando `source` apuntando a la ruta de instalación de Conda. 
> 
> Ejemplo de código a incluir en el script (antes de ejecutar el programa):
> ```bash
> # 1. Cargar el entorno base de Conda (Ajustar la ruta según tu instalación)
> source ~/miniconda3/bin/activate
> 
> # 2. Activar el entorno específico del proyecto
> conda activate mi_env
> 
> # 3. Ejecutar el programa
> ./mi_programa.out
> ```