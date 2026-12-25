"""Check that the GPU can hold the real-model test suite, before any model is loaded."""

import sys

import torch

# The shared model fixture stays loaded for the whole run, and five full-pipeline tests
# each load a copy of their own beside it. Two fp16 copies (28.7 GB each) and a batch
# (about 1.7 GB) come to about 59 GB; PHASE_1_MODEL_DECISION.md has the measurements.
REQUIRED_GB = 60


def problem(total_gb, free_gb):
    """Say why the suite can't run in this much GPU memory, or return None if it can."""
    if total_gb < REQUIRED_GB:
        return ("This GPU is too small. The suite holds two copies of the model at once and needs "
                f"{REQUIRED_GB} GB. Use an 80 GB A100. Colab hands out both sizes: try the A100 GPU "
                "with High-RAM on. (Data collection loads one copy, so it fits a 40 GB A100.)")
    if free_gb < REQUIRED_GB:
        return (f"Another process is using this GPU, and the suite needs {REQUIRED_GB} GB free. "
                "Restart or disconnect the session that holds the memory, then run this again. "
                "A collection notebook keeps its model loaded until you do.")
    return None


def main():
    if not torch.cuda.is_available():
        print("No CUDA GPU found. The suite needs an 80 GB A100. On Colab: Runtime, "
              "Change runtime type, A100 GPU.", file=sys.stderr)
        return 1
    name = torch.cuda.get_device_name(0)
    try:
        free_gb, total_gb = (size / 1e9 for size in torch.cuda.mem_get_info(0))
    except RuntimeError as error:  # reading it takes a little GPU memory, so a full GPU fails here
        print(f"{name}: could not read its memory ({error}). Another process may have filled it. "
              "Restart or disconnect the session that holds the memory, then run this again.",
              file=sys.stderr)
        return 1
    # Flushed so that it comes before the reason below when both go to one file
    print(f"{name}: {total_gb:.1f} GB in total, {free_gb:.1f} GB free", flush=True)
    reason = problem(total_gb, free_gb)
    if reason:
        print(reason, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
