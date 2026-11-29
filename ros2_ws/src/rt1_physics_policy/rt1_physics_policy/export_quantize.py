# =============================================================================
# export_quantize.py   (4.1 + 4.2)
# -----------------------------------------------------------------------------
# Target:
#   Export the trained policy to ONNX in FP32, FP16 and INT8, prove each copy
#   still predicts what PyTorch predicts, and measure latency per execution provider.
#
# Physics / Math Implemented:
#   - Fixed shapes: frames (1, 6, 3, 224, 224), prompt_embedding (1, 384), opset 17.
#   - Parity on N validation windows: max |logit_onnx - logit_torch| and the
#     fraction of identical argmax bins. FP32 PASS: diff < 1e-3 and 100 % bins.
#   - FP16: the half-precision model is exported on CUDA with FP32 inputs/outputs
#     (casts inside the graph), so callers never handle FP16 arrays.
#   - INT8: static QDQ quantisation (per-channel int8 weights, uint8 activations),
#     ranges calibrated with MinMax on training windows (never validation).
#   - Latency p50/p95 over N runs after 20 warm-up runs; VRAM = nvidia-smi delta (approx.).
#
# Inputs & Outputs:
#   In : <run>/best.pt, train split
#   Out: <run>/model_{fp32,fp16,int8}.onnx, <run>/benchmark.csv, table on stdout
# Run :  python3 -m rt1_physics_policy.export_quantize --run /workspace/data/runs/phys_l03
# =============================================================================

import csv
import time
import onnx
import torch
import torch
import shutil
import argparse
import subprocess
import numpy as np
from torch import nn
from pathlib import Path
import onnxruntime as ort
from rt1_physics_policy.train import load_run
from rt1_physics_policy.embed_prompts import load_embeddings
from rt1_physics_policy.dataset import EpisodeWindowDataset, load_usable_episodes
from rt1_physics_policy.config import EMBEDDINGS_PATH, EMBED_DIM, IMAGE_SIZE, NUM_FRAMES


PROVIDERS = ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")

def make_session(path, providers):
    """
    ORT silently falls back to CPU if a provider fails: callers must check get_providers().
    """
    available   = ort.get_available_providers()
    wanted      = [p for p in dict.fromkeys(providers) if p in available]
    return ort.InferenceSession(str(path), providers=wanted)



class HalfPrecision(nn.Module):
    """
    FP32 in -> FP16 network -> FP32 out.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model.half()

    def forward(self, frames, prompt_embedding):
        return self.model(frames.half(), prompt_embedding.half()).float()


def export(model, path, device):
    frames = torch.zeros(1, NUM_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    prompt = torch.zeros(1, EMBED_DIM, device=device)
    torch.onnx.export(
        model, 
        (frames, prompt), 
        str(path), 
        opset_version=17,
        input_names=["frames", "prompt_embedding"], 
        output_names=["logits"],
        do_constant_folding=True
    )
    onnx.checker.check_model(str(path))
    print(f"exported {path.name} ({path.stat().st_size / 1e6:.1f} MB)")


def sample_windows(episodes, tokenizer, embeddings, count):
    dataset = EpisodeWindowDataset(episodes, tokenizer, embeddings, augment=False)
    indices = np.linspace(0, len(dataset) - 1, count).astype(int)
    items   = [dataset[i] for i in indices]
    return (
        np.stack([item["frames"].numpy() for item in items]),
        np.stack([item["prompt"].numpy() for item in items])
    )


class WindowReader:
    """
    CalibrationDataReader protocol: get_next() returns one feed dict, then None.
    """
    def __init__(self, frames, prompts):
        self.feeds = iter([
            {
                "frames": frames[i:i + 1], 
                "prompt_embedding": prompts[i:i + 1]
            }
            for i in range(len(frames))])

    def get_next(self):
        return next(self.feeds, None)

    def rewind(self):
        pass


def gpu_memory_mb():
    if not shutil.which("nvidia-smi"):
        return float("nan")
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, 
        text=True
    ).stdout
    return float(out.split()[0]) if out.strip() else float("nan")


def run_session(path, provider, frames, prompts, reference, iterations):
    """-> dict(parity + latency) or None if the provider is unavailable."""
    memory_before   = gpu_memory_mb()
    try:
        session     = make_session(path, [provider, "CPUExecutionProvider"])
    except Exception as error:                      # e.g. TensorRT libraries missing
        print(f"  {path.name} on {provider}: unavailable ({str(error)[:80]})")
        return None
    if session.get_providers()[0] != provider:
        print(f"  {path.name} on {provider}: unavailable (fell back to {session.get_providers()[0]})")
        return None
    logits = np.concatenate(
        [
            session.run(
                None, 
                {
                    "frames": frames[i:i + 1],
                    "prompt_embedding": prompts[i:i + 1]
                }
            )
            [0]
            for i in range(len(frames))
        ]
    )        # also the warm-up
    times_ms = []
    for i in range(iterations):
        feed = {
            "frames": frames[i % len(frames)][None], 
            "prompt_embedding": prompts[i % len(frames)][None]
        }
        start = time.perf_counter()
        session.run(None, feed)
        times_ms.append(1e3 * (time.perf_counter() - start))
    return {"max_diff"      : float(np.abs(logits - reference).max()),
            "bin_agreement" : float(np.mean(logits.argmax(-1) == reference.argmax(-1))),
            "p50_ms"        : float(np.percentile(times_ms, 50)), 
            "p95_ms"        : float(np.percentile(times_ms, 95)),
            "vram_mb"       : gpu_memory_mb() - memory_before}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",            required=True)
    parser.add_argument("--checkpoint",                         default="best.pt")
    parser.add_argument("--embeddings",                         default=str(EMBEDDINGS_PATH))
    parser.add_argument("--parity-windows",         type=int,   default=100)
    parser.add_argument("--calibration-windows",    type=int,   default=200)
    parser.add_argument("--iterations",             type=int,   default=200)
    parser.add_argument("--precisions",     nargs="+",          default=["fp32", "fp16", "int8"])
    args        = parser.parse_args()
    run_dir     = Path(args.run)
    model, tokenizer, state = load_run(run_dir, args.checkpoint, "cpu")
    embeddings  = load_embeddings(args.embeddings)
    episodes    = load_usable_episodes(state["train_dir"])
    val_names   = set(state["val_episodes"])
    frames, prompts = sample_windows(
                        [e for e in episodes if e["name"] in val_names],
                        tokenizer, 
                        embeddings, 
                        args.parity_windows
                    )
    with torch.no_grad():
        reference = np.concatenate(
            [
                model(
                    torch.from_numpy(frames[i:i + 10]),
                    torch.from_numpy(prompts[i:i + 10])
                ).numpy()
                for i in range(0, len(frames), 10)
            ]
        )
    # --- 1. EXPORT ---
    paths = {}
    if "fp32" in args.precisions or "int8" in args.precisions:
        paths["fp32"]           = run_dir / "model_fp32.onnx"
        export(model, paths["fp32"], "cpu")
    if "fp16" in args.precisions:
        if torch.cuda.is_available():
            paths["fp16"]       = run_dir / "model_fp16.onnx"
            fp16_model, _, _    = load_run(run_dir, args.checkpoint, "cuda")
            export(HalfPrecision(fp16_model), paths["fp16"], "cuda")
        else:
            print("fp16 skipped: export needs CUDA")
    if "int8" in args.precisions:
        from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process
        prepared        = run_dir / "model_fp32_prep.onnx"
        quant_pre_process(
            str(paths["fp32"]), 
            str(prepared)
        )
        calibration     = sample_windows(
                            [e for e in episodes if e["name"] not in val_names],
                            tokenizer, 
                            embeddings, 
                            args.calibration_windows
                        )
        paths["int8"]   = run_dir / "model_int8.onnx"
        quantize_static(
            str(prepared), 
            str(paths["int8"]), 
            WindowReader(*calibration),
            quant_format=QuantFormat.QDQ, 
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8, 
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax
        )
        prepared.unlink()
        print(f"quantized {paths['int8'].name} ({paths['int8'].stat().st_size / 1e6:.1f} MB)")
    # --- 2. PARITY + BENCHMARK ---
    rows = []
    for precision in [p for p in ("fp32", "fp16", "int8") if p in args.precisions and p in paths]:
        for provider in PROVIDERS:
            result = run_session(paths[precision], provider, frames, prompts, reference, args.iterations)
            if result:
                rows.append({"precision": precision, "provider": provider.replace("ExecutionProvider", ""),
                             **result})
    print(f"\n{'precision':9s} {'provider':9s} {'max|dlogit|':>11s} {'bins=fp32':>9s} "
          f"{'p50 ms':>7s} {'p95 ms':>7s} {'VRAM MB':>8s}")
    for row in rows:
        print(f"{row['precision']:9s} {row['provider']:9s} {row['max_diff']:11.2e} "
              f"{row['bin_agreement']:9.2%} {row['p50_ms']:7.1f} {row['p95_ms']:7.1f} {row['vram_mb']:8.0f}")
    fp32_cpu = [r for r in rows if r["precision"] == "fp32" and r["provider"] == "CPU"]
    if fp32_cpu:
        ok = fp32_cpu[0]["max_diff"] < 1e-3 and fp32_cpu[0]["bin_agreement"] == 1.0
        print(f"\nFP32 parity (CPU): {'PASS' if ok else 'FAIL'}")
    with (run_dir / "benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["precision"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()