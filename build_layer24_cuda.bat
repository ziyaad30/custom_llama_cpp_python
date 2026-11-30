@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin;%PATH%"
set "CMAKE_ARGS=-DGGML_CUDA=on"
set "FORCE_CMAKE=1"
set "CMAKE_BUILD_PARALLEL_LEVEL=4"

"C:\Users\User\anaconda3\envs\wan_312\python.exe" -m pip wheel . --no-deps --wheel-dir "C:\Users\User\PycharmProjects\TTS_Final\llama-cpp-python-layer-test\build_layer24_wheel"
exit /b %errorlevel%
