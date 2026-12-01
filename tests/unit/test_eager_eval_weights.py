"""The Windows evaluation workaround must preserve safe loading and restore globals."""

import sys
from types import SimpleNamespace

import pytest

from eval import retrieval_benchmark as benchmark
from eval.retrieval_benchmark import eager_torch_weights


def test_eager_loading_keeps_weights_only_and_overrides_mmap(monkeypatch):
    calls = []

    def original(path, **kwargs):
        calls.append((path, kwargs))
        return "weights"

    torch = SimpleNamespace(load=original)
    monkeypatch.setitem(sys.modules, "torch", torch)
    with eager_torch_weights():
        assert torch.load("checkpoint.bin", weights_only=True, mmap=True) == "weights"
    assert calls == [("checkpoint.bin", {"weights_only": True, "mmap": False})]
    assert torch.load is original


def test_eager_loading_restores_original_on_failure(monkeypatch):
    def original(*args, **kwargs):
        raise ValueError("invalid checkpoint")

    torch = SimpleNamespace(load=original)
    monkeypatch.setitem(sys.modules, "torch", torch)
    with pytest.raises(ValueError, match="invalid checkpoint"), eager_torch_weights():
        torch.load("checkpoint.bin", weights_only=True)
    assert torch.load is original


def test_both_embedding_and_reranker_load_inside_no_mmap_scope(tmp_path, monkeypatch):
    paths = [tmp_path / "embedding", tmp_path / "reranker"]
    for path in paths:
        path.mkdir()
        (path / "pytorch_model.bin").write_bytes(b"fixture")
    calls = []

    def original(path, **kwargs):
        calls.append(kwargs)

    torch = SimpleNamespace(load=original)
    monkeypatch.setitem(sys.modules, "torch", torch)

    def embedding(path, **kwargs):
        assert kwargs["model_kwargs"] == {"use_safetensors": False}
        assert kwargs["local_files_only"] and not kwargs["trust_remote_code"]
        torch.load(path, mmap=True, weights_only=True)
        return SimpleNamespace(device="cpu")

    def reranker(path, **kwargs):
        assert kwargs["automodel_args"] == {"use_safetensors": False}
        assert kwargs["local_files_only"] and not kwargs["trust_remote_code"]
        torch.load(path, mmap=True, weights_only=True)
        return SimpleNamespace(model=SimpleNamespace(device="cpu"))

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=embedding, CrossEncoder=reranker),
    )
    monkeypatch.setattr(benchmark, "version", lambda name: "fixture")
    monkeypatch.setattr(benchmark, "BgeM3EmbeddingProvider", lambda settings, model: model)
    monkeypatch.setattr(benchmark, "CrossEncoderRerankProvider", lambda settings, model: model)
    _, _, identity = benchmark.local_models(*(str(p) for p in paths), eager_weights=True)
    assert calls == [{"mmap": False, "weights_only": True}] * 2
    assert torch.load is original
    assert identity["embedding_weight_loading"] == "pytorch_bin_no_mmap"
    assert identity["reranker_weight_loading"] == "pytorch_bin_no_mmap"
