# LTX-2 Gemma3 all-layer capture

Branch: ltx-gemma-all-layer-capture

This branch adds a native llama.cpp capture path for the LTX-2 Gemma3 text encoder.

## What it captures

- State 0: Gemma3 scaled token embedding output.
- States 1–48: output after each of the 48 decoder blocks.
- Expected Gemma3 12B shape: 49 × prompt_tokens × 3840.
- Native buffer layout: token-major [tokens, 49, hidden].
- New API: llama_get_gemma3_layer_outputs.
- Existing Qwen API: llama_get_layer_output remains a separate block-24 capture.

The capture is copied to host memory after each llama.cpp micro-batch. Each micro-batch is interleaved by token and layer before it is appended, so token order is preserved even when n_batch exceeds n_ubatch.

## Build

1. Pull this branch and initialize its pinned submodule:
   git submodule update --init --recursive
2. Run the build from the repository root, passing the exact Python executable for the target ComfyUI environment, for example: `build_ltx_gemma_cuda.bat "C:\\path\\to\\env\\python.exe"`.
3. The build does not install or replace the currently installed wheel.
4. The patcher is pinned to llama.cpp commit 49bfddeca18e62fa3d39114a23e9fcbdf8a22388. It fails closed on another revision and is safe to rerun after a successful patch.
5. The wheel is written to dist_ltx_gemma. The build does not install or replace the currently installed wheel.

The batch file expects the Visual Studio 2022 Build Tools path already used by build_layer24_cuda.bat and nvcc on PATH. It accepts an explicit Python executable, so activating Conda is not required. It enables GGML_CUDA; it does not configure a CPU fallback.

## Test 052

After installing the newly built wheel in a test environment, run:

python scripts/test_gemma3_layer_capture.py --model "C:\path\to\gemma-3-12b-it-Q3_K_S.gguf" --gpu-layers 15 --context 512 --batch 128

The test requests logits_all=True, captures the pointer through the new C API, and checks:

- exactly 49 states;
- every prompt token is present;
- hidden size is 3840;
- all values are finite;
- adjacent states are not identical.

Do not use the new Python binding with an older native DLL: the new C symbol must be present in the wheel being tested. Keep the previous wheel as a fallback until Test 052 passes.

## Verification status

The source patcher, CUDA build script, and Test 052 harness are committed. The wheel has not been built or run on the user's Windows/GPU environment from this session. A successful GitHub push is not evidence that the native C++ patch compiles or that capture works; Test 052 is the required local gate.