#!/bin/bash

# --- CONFIGURACIÓN ---
ENV_NAME=${1:-"computoParalelo"}
ANACONDA_URL="https://repo.anaconda.com/archive/Anaconda3-2024.02-1-Linux-x86_64.sh"
INSTALL_PATH="$HOME/anaconda3"

echo "Iniciando configuración total para el usuario: $USER"

# --- 1. INSTALACIÓN DE ANACONDA (Si no existe) ---
if [ ! -d "$INSTALL_PATH" ]; then
    echo "Anaconda no detectado. Descargando e instalando..."
    wget $ANACONDA_URL -O anaconda_installer.sh
    bash anaconda_installer.sh -b -p $INSTALL_PATH
    rm anaconda_installer.sh
    
    # Inicializar conda para la sesión actual
    source "$INSTALL_PATH/etc/profile.d/conda.sh"
    conda init bash
    echo "Anaconda instalado correctamente."
else
    echo "Anaconda ya está instalado en $INSTALL_PATH."
    source "$INSTALL_PATH/etc/profile.d/conda.sh"
fi

# --- 2. CREACIÓN DEL ENTORNO ---
if conda info --envs | grep -q "$ENV_NAME"; then
    echo "El entorno '$ENV_NAME' ya existe. Saltando creación..."
else
    echo "Creando entorno virtual '$ENV_NAME' con Python 3.10..."
    conda create --name $ENV_NAME python=3.10 -y
fi

# --- 3. INSTALACIÓN DE LIBRERÍAS ---
conda activate $ENV_NAME
echo "Instalando Mamba y PyCUDA (Esto puede tardar unos minutos)..."
conda install -c conda-forge mamba -y
mamba install -c conda-forge pycuda libstdcxx-ng=15.2.0 -y

# --- 4. PARCHE DE COMPATIBILIDAD (LD_PRELOAD) ---
echo "Aplicando parche de librerías para CentOS 7..."
RUTA_LIB=$(find $INSTALL_PATH/pkgs/ -name "libstdc++.so.6" | grep "15.2.0" | head -n 1)

if [ -z "$RUTA_LIB" ]; then
    echo "Error: No se encontró la librería 15.2.0 para el parche."
else
    mkdir -p $CONDA_PREFIX/etc/conda/activate.d
    echo "export LD_PRELOAD=$RUTA_LIB" > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
    echo "Parche aplicado con éxito."
fi

echo "--------------------------------------------------"
echo "¡PROCESO TERMINADO!"
echo "Para comenzar a trabajar, ejecuta:"
echo "conda activate $ENV_NAME"
echo "--------------------------------------------------"

exec bash --login