export PATH=/usr/local/cuda-12.4/bin${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

export PATH=/opt/nvidia/hpc_sdk/Linux_aarch64/24.5/compilers/bin:$PATH
export LD_LIBRARY_PATH=/opt/nvidia/hpc_sdk/Linux_aarch64/24.5/compilers/lib:$LD_LIBRARY_PATH

export HPCX_HOME=/opt/nvidia/hpcx-v2.19-gcc-inbox-redhat9-cuda12-aarch64
source $HPCX_HOME/hpcx-init.sh
hpcx_load

source scl_source enable gcc-toolset-13
