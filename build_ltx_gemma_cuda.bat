@echo off
setlocal

rem Build the LTX-2 Gemma3 capture wheel with the selected Python interpreter.
rem Usage:
rem   build_ltx_gemma_cuda.bat "C:\path\to\env\python.exe"
rem Or run from an activated Conda environment without an argument.

set "PYTHON_EXE=%~1"
if "%PYTHON_EXE%"=="" if defined CONDA_PREFIX set "PYTHON_EXE=%CONDA_PREFIX%\python.exe"

if "%PYTHON_EXE%"=="" (
    echo [ERROR] Pass the environment's python.exe as the first argument.
    exit /b 2
)

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Python executable not found: %PYTHON_EXE%
    exit /b 2
)

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 (
    echo [ERROR] Visual Studio C++ Build Tools initialization failed.
    exit /b 2
)

if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
if not defined CUDA_PATH if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin\nvcc.exe" (
    set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"
    set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin;%PATH%"
)

where nvcc >nul 2>nul
if errorlevel 1 (
    echo [ERROR] CUDA nvcc not found. Install/enable the CUDA Toolkit before building.
    exit /b 2
)

echo [LTX GEMMA BUILD] Python: %PYTHON_EXE%
echo [LTX GEMMA BUILD] CUDA compiler:
nvcc --version

"%PYTHON_EXE%" scripts\patch_ltx_gemma_capture.py
if errorlevel 1 exit /b %errorlevel%

set "CMAKE_ARGS=-DGGML_CUDA=on"
set "FORCE_CMAKE=1"
set "CMAKE_BUILD_PARALLEL_LEVEL=4"

if not exist "dist_ltx_gemma" mkdir "dist_ltx_gemma"

"%PYTHON_EXE%" -m pip wheel . --no-deps --wheel-dir "dist_ltx_gemma"
if errorlevel 1 (
    echo [ERROR] Wheel build failed. The existing installed wheel has not been changed.
    exit /b %errorlevel%
)

echo.
echo [PASS] Wheel build completed.
echo Output:
dir /b "dist_ltx_gemma\*.whl"
echo.
echo Install only after Test 052 is ready:
echo "%CONDA_PREFIX%\python.exe" -m pip install --force-reinstall --no-deps dist_ltx_gemma\YOUR_WHEEL.whl
exit /b 0
