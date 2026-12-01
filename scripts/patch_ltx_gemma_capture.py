#!/usr/bin/env python3
"""Apply the LTX-2 Gemma3 all-layer capture patch to the pinned llama.cpp submodule.

Run from the custom_llama_cpp_python repository root:
    python scripts/patch_ltx_gemma_capture.py

The patch is deliberately pinned to the repository's llama.cpp submodule revision.
It restores the existing Qwen3-VL block-24 capture and adds a separate Gemma3 API.
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

EXPECTED_LLAMA_CPP = "49bfddeca18e62fa3d39114a23e9fcbdf8a22388"


def replace_once(path: pathlib.Path, source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{path}: expected exactly one anchor for {label}; found {count}")
    return source.replace(old, new, 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-cpp", default="vendor/llama.cpp")
    args = parser.parse_args()
    root = pathlib.Path(args.llama_cpp).resolve()
    if not (root / "src/models/gemma3.cpp").is_file():
        raise SystemExit(f"Not a llama.cpp source tree: {root}")

    actual = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != EXPECTED_LLAMA_CPP:
        raise SystemExit(
            f"Unsupported llama.cpp revision {actual}; expected {EXPECTED_LLAMA_CPP}. "
            "Do not apply this patch to a different source revision."
        )

    files = {
        "graph_h": root / "src/llama-graph.h",
        "graph_cpp": root / "src/llama-graph.cpp",
        "gemma": root / "src/models/gemma3.cpp",
        "qwen": root / "src/models/qwen3vl.cpp",
        "context_h": root / "src/llama-context.h",
        "context_cpp": root / "src/llama-context.cpp",
        "api_h": root / "include/llama.h",
        "python_api": pathlib.Path("llama_cpp/llama_cpp.py"),
    }
    if not files["python_api"].is_file():
        raise SystemExit("Run this script from the custom_llama_cpp_python repository root.")

    src = {key: path.read_text(encoding="utf-8") for key, path in files.items()}

    if (
        "res->t_gemma3_layer_outputs = gemma3_layer_outputs;" in src["gemma"]
        and "res->t_layer_output = ggml_cont" in src["qwen"]
        and "llama_get_gemma3_layer_outputs" in src["context_cpp"]
        and "llama_get_gemma3_layer_outputs" in src["python_api"]
    ):
        print("LTX GEMMA CAPTURE PATCH ALREADY APPLIED")
        return 0

    # Graph result: keep the historic Qwen capture and add a separate Gemma tensor.
    src["graph_h"] = replace_once(
        files["graph_h"], src["graph_h"],
        "    ggml_tensor * get_embd_pooled() const { return t_embd_pooled; }\n",
        "    ggml_tensor * get_embd_pooled() const { return t_embd_pooled; }\n"
        "    ggml_tensor * get_layer_output() const { return t_layer_output; }\n"
        "    ggml_tensor * get_gemma3_layer_outputs() const { return t_gemma3_layer_outputs; }\n",
        "graph result getters",
    )
    src["graph_h"] = replace_once(
        files["graph_h"], src["graph_h"],
        "    ggml_tensor * t_embd_pooled = nullptr;\n",
        "    ggml_tensor * t_embd_pooled = nullptr;\n"
        "    ggml_tensor * t_layer_output = nullptr; // Qwen3-VL block 24\n"
        "    ggml_tensor * t_gemma3_layer_outputs = nullptr; // [n_embd, n_tokens * 49]\n",
        "graph result tensors",
    )
    src["graph_cpp"] = replace_once(
        files["graph_cpp"], src["graph_cpp"],
        "    t_embd_pooled = nullptr;\n",
        "    t_embd_pooled = nullptr;\n"
        "    t_layer_output = nullptr;\n"
        "    t_gemma3_layer_outputs = nullptr;\n",
        "graph result reset",
    )

    # Gemma: capture scaled token embeddings plus the output after every decoder block.
    src["gemma"] = replace_once(
        files["gemma"], src["gemma"],
        '    cb(inpL, "inp_scaled", -1);\n',
        '    cb(inpL, "inp_scaled", -1);\n'
        "    ggml_tensor * gemma3_layer_outputs = ggml_cont(ctx0, ggml_cast(ctx0, inpL, GGML_TYPE_F32));\n",
        "Gemma scaled embedding capture",
    )
    src["gemma"] = replace_once(
        files["gemma"], src["gemma"],
        "        // input for next layer\n        inpL = cur;\n",
        "        // input for next layer\n"
        "        inpL = cur;\n"
        "        gemma3_layer_outputs = ggml_concat(ctx0, gemma3_layer_outputs,\n"
        "                ggml_cont(ctx0, ggml_cast(ctx0, inpL, GGML_TYPE_F32)), 1);\n",
        "Gemma per-block capture",
    )
    src["gemma"] = replace_once(
        files["gemma"], src["gemma"],
        "    cur = inpL;\n\n    cur = build_norm(cur,",
        "    res->t_gemma3_layer_outputs = gemma3_layer_outputs;\n"
        "    ggml_set_output(res->t_gemma3_layer_outputs);\n\n"
        "    cur = inpL;\n\n    cur = build_norm(cur,",
        "Gemma capture graph output",
    )

    # Restore the original Qwen3-VL block-24 graph capture independently.
    src["qwen"] = replace_once(
        files["qwen"], src["qwen"],
        "        // input for next layer\n        inpL = cur;\n",
        "        // input for next layer\n"
        "        inpL = cur;\n"
        "        if (il == 24) {\n"
        "            res->t_layer_output = ggml_cont(ctx0, ggml_cast(ctx0, inpL, GGML_TYPE_F32));\n"
        "            ggml_set_output(res->t_layer_output);\n"
        "        }\n",
        "Qwen block-24 capture restoration",
    )

    # Public context accessors and retained host buffers.
    src["context_h"] = replace_once(
        files["context_h"], src["context_h"],
        "    float * get_embeddings_seq(llama_seq_id seq_id);\n",
        "    float * get_embeddings_seq(llama_seq_id seq_id);\n"
        "    float * get_layer_output(int32_t * n_tokens, int32_t * n_embd);\n"
        "    float * get_gemma3_layer_outputs(int32_t * n_layers, int32_t * n_tokens, int32_t * n_embd);\n",
        "context capture accessors",
    )
    src["context_h"] = replace_once(
        files["context_h"], src["context_h"],
        "    std::map<llama_seq_id, std::vector<float>> embd_seq;\n",
        "    std::map<llama_seq_id, std::vector<float>> embd_seq;\n\n"
        "    // Qwen3-VL compatibility capture (one block, block 24).\n"
        "    std::vector<float> layer_output;\n"
        "    int32_t layer_output_n_tokens = 0;\n"
        "    int32_t layer_output_n_embd = 0;\n\n"
        "    // Gemma3 capture is token-major: [tokens, 49 layers, hidden dimension].\n"
        "    std::vector<float> gemma3_layer_output;\n"
        "    int32_t gemma3_layer_output_n_tokens = 0;\n"
        "    int32_t gemma3_layer_output_n_embd = 0;\n",
        "context capture storage",
    )

    # Add both capture tensors to graph scheduling, then copy their results to host memory.
    src["context_cpp"] = replace_once(
        files["context_cpp"], src["context_cpp"],
        "        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {\n",
        "        if (res->get_layer_output()) {\n"
        "            ggml_build_forward_expand(gf, res->get_layer_output());\n"
        "        }\n"
        "        if (res->get_gemma3_layer_outputs()) {\n"
        "            ggml_build_forward_expand(gf, res->get_gemma3_layer_outputs());\n"
        "        }\n\n"
        "        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {\n",
        "capture graph scheduling",
    )
    src["context_cpp"] = replace_once(
        files["context_cpp"], src["context_cpp"],
        "    ret = GGML_STATUS_SUCCESS;\n\n    return res;\n",
        """    ret = GGML_STATUS_SUCCESS;

    if (auto * t = res->get_layer_output()) {
        const size_t n_values = (size_t) t->ne[0] * (size_t) t->ne[1];
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        if (!backend || t->type != GGML_TYPE_F32 || t->ne[0] <= 0 || t->ne[1] <= 0) {
            LLAMA_LOG_ERROR("%s: invalid Qwen3-VL capture tensor\\\\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        ggml_backend_synchronize(backend);
        const size_t offset = layer_output.size();
        layer_output.resize(offset + n_values);
        ggml_backend_tensor_get(t, layer_output.data() + offset, 0, n_values * sizeof(float));
        layer_output_n_embd = (int32_t) t->ne[0];
        layer_output_n_tokens += (int32_t) t->ne[1];
    }

    if (auto * t = res->get_gemma3_layer_outputs()) {
        constexpr int32_t n_layers = 49;
        if (t->type != GGML_TYPE_F32 || t->ne[0] <= 0 || t->ne[1] <= 0 ||
            t->ne[1] % n_layers != 0 || t->ne[2] != 1 || t->ne[3] != 1) {
            LLAMA_LOG_ERROR("%s: invalid Gemma3 all-layer capture tensor\\\\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        if (!backend) {
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        ggml_backend_synchronize(backend);
        const int32_t n_embd = (int32_t) t->ne[0];
        const int32_t n_tokens = (int32_t) t->ne[1] / n_layers;
        const size_t layer_values = (size_t) n_tokens * n_embd;
        std::vector<float> layer_major((size_t) n_layers * layer_values);
        ggml_backend_tensor_get(t, layer_major.data(), 0, layer_major.size() * sizeof(float));
        if (gemma3_layer_output_n_embd != 0 && gemma3_layer_output_n_embd != n_embd) {
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
        const size_t old_tokens = (size_t) gemma3_layer_output_n_tokens;
        gemma3_layer_output.resize((old_tokens + n_tokens) * n_layers * n_embd);
        for (int32_t token = 0; token < n_tokens; ++token) {
            for (int32_t layer = 0; layer < n_layers; ++layer) {
                const size_t src = (size_t) layer * layer_values + (size_t) token * n_embd;
                const size_t dst = ((old_tokens + token) * n_layers + layer) * n_embd;
                std::copy_n(layer_major.data() + src, n_embd, gemma3_layer_output.data() + dst);
            }
        }
        gemma3_layer_output_n_tokens += n_tokens;
        gemma3_layer_output_n_embd = n_embd;
    }

    return res;
""",
        "capture host transfer",
    )

    # Clear retained captures at the start of each new encode/decode call.
    src["context_cpp"] = replace_once(
        files["context_cpp"], src["context_cpp"],
        "    // TODO: this clear of the buffer can easily be forgotten - need something better\n    embd_seq.clear();\n\n    sched_reserve();\n",
        "    // TODO: this clear of the buffer can easily be forgotten - need something better\n"
        "    embd_seq.clear();\n"
        "    layer_output.clear(); layer_output_n_tokens = 0; layer_output_n_embd = 0;\n"
        "    gemma3_layer_output.clear(); gemma3_layer_output_n_tokens = 0; gemma3_layer_output_n_embd = 0;\n\n"
        "    sched_reserve();\n",
        "encode capture reset",
    )
    src["context_cpp"] = replace_once(
        files["context_cpp"], src["context_cpp"],
        "    embd_seq.clear();\n    output_swaps.clear();\n",
        "    embd_seq.clear();\n    output_swaps.clear();\n"
        "    layer_output.clear(); layer_output_n_tokens = 0; layer_output_n_embd = 0;\n"
        "    gemma3_layer_output.clear(); gemma3_layer_output_n_tokens = 0; gemma3_layer_output_n_embd = 0;\n",
        "decode capture reset",
    )

    # Context getters and C API functions.
    src["context_cpp"] = replace_once(
        files["context_cpp"], src["context_cpp"],
        "float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {\n",
        """float * llama_context::get_layer_output(int32_t * n_tokens, int32_t * n_embd) {
    if (n_tokens) *n_tokens = layer_output_n_tokens;
    if (n_embd) *n_embd = layer_output_n_embd;
    return layer_output.empty() ? nullptr : layer_output.data();
}

float * llama_context::get_gemma3_layer_outputs(int32_t * n_layers, int32_t * n_tokens, int32_t * n_embd) {
    if (n_layers) *n_layers = 49;
    if (n_tokens) *n_tokens = gemma3_layer_output_n_tokens;
    if (n_embd) *n_embd = gemma3_layer_output_n_embd;
    return gemma3_layer_output.empty() ? nullptr : gemma3_layer_output.data();
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
""",
        "context getter implementations",
    )
    src["context_cpp"] = replace_once(
        files["context_cpp"], src["context_cpp"],
        "// llama adapter API\n",
        """float * llama_get_layer_output(llama_context * ctx, int32_t * n_tokens, int32_t * n_embd) {
    return ctx->get_layer_output(n_tokens, n_embd);
}

float * llama_get_gemma3_layer_outputs(llama_context * ctx, int32_t * n_layers, int32_t * n_tokens, int32_t * n_embd) {
    return ctx->get_gemma3_layer_outputs(n_layers, n_tokens, n_embd);
}

// llama adapter API
""",
        "C API capture functions",
    )

    src["api_h"] = replace_once(
        files["api_h"], src["api_h"],
        "    // Get the embeddings for the ith token. For positive indices, Equivalent to:\n",
        "    // Returns Qwen3-VL block-24 hidden states from the most recent decode.\n"
        "    LLAMA_API float * llama_get_layer_output(struct llama_context * ctx, int32_t * n_tokens, int32_t * n_embd);\n\n"
        "    // Gemma3: returns token-major [n_tokens, n_layers, n_embd] FP32 states.\n"
        "    // n_layers is 49: scaled embedding output followed by all 48 decoder block outputs.\n"
        "    LLAMA_API float * llama_get_gemma3_layer_outputs(struct llama_context * ctx, int32_t * n_layers, int32_t * n_tokens, int32_t * n_embd);\n\n"
        "    // Get the embeddings for the ith token. For positive indices, Equivalent to:\n",
        "public C API declarations",
    )

    src["python_api"] = replace_once(
        files["python_api"], src["python_api"],
        "# // Get the embeddings for a sequence id\n",
        """# Get Gemma3 all-layer hidden states in token-major [tokens, layers, hidden] order.
@ctypes_function(
    "llama_get_gemma3_layer_outputs",
    [
        llama_context_p_ctypes,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ],
    ctypes.POINTER(ctypes.c_float),
)
def llama_get_gemma3_layer_outputs(
    ctx: llama_context_p,
    n_layers: ctypes.POINTER(ctypes.c_int32),
    n_tokens: ctypes.POINTER(ctypes.c_int32),
    n_embd: ctypes.POINTER(ctypes.c_int32),
    /,
) -> CtypesArray[ctypes.c_float]:
    \"\"\"Get 49 Gemma3 states: scaled embedding output plus all decoder blocks.\"\"\"
    ...


# // Get the embeddings for a sequence id
""",
        "Python Gemma3 binding",
    )

    # Only write after every anchor has been found exactly once.
    for key, path in files.items():
        path.write_text(src[key], encoding="utf-8", newline="\n")

    print("LTX GEMMA CAPTURE PATCH APPLIED")
    print("QWEN3-VL: block-24 capture API restored")
    print("GEMMA3: 49 states (embedding + 48 decoder blocks)")
    print("LAYOUT: token-major [tokens, 49, hidden] in native buffer")
    print("NEXT: build CUDA wheel; run Test 052 before using the connector")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[PATCH ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
