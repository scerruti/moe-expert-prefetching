"""Reject a mismatched environment even when only one test file is selected."""

from pathlib import Path

import pytest

from run_settings import RunSettingsError, apply_run_settings

# Before anything imports torch: Triton reads its settings when it starts (#133)
try:
    apply_run_settings()
except RunSettingsError as error:
    pytest.exit(str(error), returncode=pytest.ExitCode.USAGE_ERROR)

from dependency_versions import version_mismatches  # noqa: E402


LEGACY_UNIT = {
    "test_data_collection.py", "test_model_loader_guard.py",
    "test_verify_environment.py", "test_dependency_startup.py",
}
LEGACY_INTEGRATION = {
    "test_accelerate_loading.py", "test_batch_variance.py", "test_collection_scope.py",
    "test_extraction_rows.py", "test_forward_pass.py", "test_full_pipeline.py",
    "test_layer_coverage.py", "test_parquet_storage.py", "test_pinned_versions.py",
    "test_pytorch_forward_hooks.py", "test_router_gate_quantization.py",
    "test_router_topk.py", "test_selected_probs.py", "test_sequence_ids.py",
    "test_shared_model.py", "test_tokenizer.py",
}


def pytest_collection_modifyitems(items):
    legacy = Path(__file__).parent / "phase_1/scripts"
    for item in items:
        path = Path(str(item.path))
        if path.parent == legacy:
            if getattr(item.cls, "__name__", None) == "RealDataTests":
                item.add_marker(pytest.mark.integration)
                item.add_marker(pytest.mark.network)
            elif path.name in LEGACY_UNIT:
                item.add_marker(pytest.mark.unit)
            elif path.name in LEGACY_INTEGRATION:
                item.add_marker(pytest.mark.integration)
            if "qwen_tokenizer" in item.fixturenames or item.name in {
                "test_dataset_loading", "test_load_datasets_covers_every_split",
            } or (path.name == "test_pytorch_forward_hooks.py"
                  and "toy_model" in item.fixturenames):
                item.add_marker(pytest.mark.network)
        levels = {m.name for m in item.iter_markers()} & {"unit", "integration", "e2e"}
        if len(levels) != 1:
            raise pytest.UsageError(f"{item.nodeid}: declare exactly one test-level marker")


@pytest.hookimpl(tryfirst=True)
def pytest_sessionstart(session):
    """Compare the installed packages with requirements.txt before any test is collected; exit with code 4 on a mismatch."""
    try:
        mismatches = version_mismatches()
    except (OSError, ValueError) as error:
        pytest.exit(
            f"Cannot validate requirements.txt: {error}",
            returncode=pytest.ExitCode.USAGE_ERROR,
        )
    if mismatches:
        pytest.exit(
            "Dependency versions do not match requirements.txt:\n"
            + "\n".join(f"  {mismatch}" for mismatch in mismatches)
            + "\nInstall requirements.txt in the Python environment running pytest.",
            returncode=pytest.ExitCode.USAGE_ERROR,
        )
