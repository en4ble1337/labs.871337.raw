#!/bin/bash
set -x
export PATH=/usr/local/cuda-12.9/bin:/opt/buildvenv/bin:$PATH
cd /opt/llama.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=ON
cmake --build build --config Release -j 12
echo BUILD_EXIT=$?
