# Exporting SAVA

Dependencies are declared in `export/pyproject.toml` (Python 3.12+). From the
repository root, create the environment with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --project export
source export/.venv/bin/activate
```

Or install them with pip into an activated virtual environment:

```sh
python -m pip install ./export pytest
```

Export the registered release, or pass a local SAVA safetensors checkpoint:

```sh
python export/export.py inworld/sava
```

This creates `models/sava.onnx` (FP32), `models/sava-fp16.onnx` (FP16-stored
weights, lossless in practice), `models/sava-q8.onnx` (per-channel int8
weights), `models/sava-q4.onnx` (4-bit `MatMulNBits`), and the shared
`models/sava.json` manifest. The FP16 and Q8 variants only shrink the download:
ONNX Runtime decodes their weights to FP32 when the session is created, so on
WASM they run at FP32 speed (Q8 needs the `session.disable_quant_qdq`
session option, which the worker sets). Q4 keeps 4-bit weights at runtime; it
suits WebGPU but is several times slower than FP32 on WASM. The exporter requires a checkpoint with three
lookahead frames. All variants take PCM and worklet-generated log-mel features;
the manifest describes their initially zeroed recurrent state. Quantization can
change predictions, and operator support depends on the browser and backend.
Models exported by other tools are not compatible with this package's worker
contract. Optional positional arguments override the FP32 model and manifest
paths; quantized variants are written alongside the FP32 model.

To verify export fidelity with a small random model:

```sh
python -m pytest -q export/test_export.py
```
