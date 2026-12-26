from types import SimpleNamespace
from unittest import mock

import pytest

import dataset_loaders
from model_loader import ModelLoader

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("loader_class,revision,splits", [
    (dataset_loaders.MBPPLoader, "4bb6404fdc6cacfda99d4ac4205087b89d32030c", ["train", "validation", "test"]),
    (dataset_loaders.GSM8KLoader, "740312add88f781978c0658806c59bc2815b9866", ["train", "test"]),
])
def test_dataset_downloads_use_the_verified_revision(loader_class, revision, splits):
    with mock.patch.object(dataset_loaders, "load_dataset", return_value=[]) as download:
        loader = loader_class()
        assert loader.load(split="test") == []
        assert download.call_args.kwargs["revision"] == revision
        assert download.call_args.kwargs["split"] == "test"
        download.reset_mock()
        assert loader.get_split_sizes() == {split: 0 for split in splits}
        assert [call.kwargs["split"] for call in download.call_args_list] == splits
        assert all(call.kwargs["revision"] == revision for call in download.call_args_list)


@pytest.mark.parametrize("name,revision", [
    ("qwen1.5-moe-a2.7b", "ec052fda178e241c7c443468d2fa1db6618996be"),
    ("mixtral-8x7b", "602298b38fe326f77cfaa480a57cd0494aaf3bfb"),
    ("qwen3-vl-30b", "9c4b90e1e4ba969fd3b5378b57d966d725f1b86c"),
    ("deepseek-v2-lite", "604d5664dddd88a0433dbae533b7fe9472482de0"),
])
def test_model_and_tokenizer_use_the_same_verified_revision(name, revision, monkeypatch):
    monkeypatch.setenv("MOE_ALLOW_CPU_MODEL_LOAD", "1")
    model = SimpleNamespace(eval=lambda: None, parameters=lambda: [])
    with mock.patch("model_loader.AutoTokenizer.from_pretrained") as tokenizer, \
            mock.patch("model_loader.AutoModelForCausalLM.from_pretrained", return_value=model) as weights:
        ModelLoader(name, device="cpu").load()
    assert tokenizer.call_args.kwargs["revision"] == revision
    assert weights.call_args.kwargs["revision"] == revision
    assert tokenizer.call_args.args == weights.call_args.args


def test_dataset_revision_failure_propagates():
    with mock.patch.object(dataset_loaders, "load_dataset", side_effect=OSError("revision unavailable")):
        with pytest.raises(OSError, match="revision unavailable"):
            dataset_loaders.MBPPLoader().load()
