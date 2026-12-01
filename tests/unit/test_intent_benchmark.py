"""Intent baseline preserves model failures, overlay regressions and source references."""

import json

import pytest

from app.core.exceptions import LLMProviderError
from app.providers.fake import FakeLLMProvider
from eval import intent_benchmark as benchmark


def example(query="取消订单", intent="cancel_order"):
    return {"id": "test", "query": query, "intent": intent}


def model(label):
    return FakeLLMProvider(
        {
            "": json.dumps(
                {
                    "label": label,
                    "confidence": 0.8,
                    "rationale": "test",
                    "prompt_version": "intent_v3",
                }
            )
        }
    )


def test_full_source_pinned_data_preserves_reviewed_inputs_and_planned_distribution():
    rows, info = benchmark.load_intent_dataset()
    assert len(rows) == 100 and len({r["intent"] for r in rows}) == 14
    assert sum(bool(r["legacy_references"]) for r in rows) == info["legacy_adapted_rows"] == 48
    assert sum(r["sample_kind"] == "ordinary" for r in rows) == 52
    assert sum(r["sample_kind"] == "boundary" for r in rows) == 48
    assert not info["independent_holdout"]


def test_missing_legacy_reference_is_rejected_before_predictions(monkeypatch):
    original = benchmark.load_jsonl

    def changed(path):
        rows = original(path)
        if path.name == "intent_development_100.jsonl":
            rows[28]["legacy_references"][0]["sample_id"] = "nonexistent"
        return rows

    monkeypatch.setattr(benchmark, "load_jsonl", changed)
    with pytest.raises(ValueError, match="unknown legacy"):
        benchmark.load_intent_dataset()


def test_runtime_can_change_without_rewriting_gold_manifest(monkeypatch):
    _, info = benchmark.load_intent_dataset()
    before = benchmark.input_identity(benchmark.REGISTRY, info)
    original = benchmark.digest

    def changed(path):
        return "0" * 64 if path.name == "intent_overlay.py" else original(path)

    monkeypatch.setattr(benchmark, "digest", changed)
    examples, _ = benchmark.load_intent_dataset()
    assert len(examples) == 100
    after = benchmark.input_identity(benchmark.REGISTRY, info)
    assert before["dataset_sha256"] == after["dataset_sha256"]
    assert before["registry_sha256"] == after["registry_sha256"]
    assert before["code_sha256"] != after["code_sha256"]


def test_replay_rejects_changed_gold_and_missing_predictions():
    examples = [example("不想取消，只问券规则", "coupon")]
    saved = [
        {
            "id": "test",
            "query": examples[0]["query"],
            "gold": "coupon",
            "llm_pred": "coupon",
            "llm_overlay_pred": "cancel_order",
            "error": None,
        }
    ]
    rows = benchmark.replay_predictions(examples, saved)
    assert rows[0]["llm_pred"] == rows[0]["llm_overlay_pred"] == "coupon"
    assert rows[0]["before_overlay_pred"] == "cancel_order"
    with pytest.raises(ValueError, match="IDs"):
        benchmark.replay_predictions(examples, [])
    with pytest.raises(ValueError, match="gold"):
        benchmark.replay_predictions(examples, [{**saved[0], "gold": "cancel_order"}])


def test_replay_does_not_convert_saved_model_errors_into_model_success():
    rows = benchmark.replay_predictions(
        [example()],
        [
            {
                "id": "test",
                "query": "取消订单",
                "gold": "cancel_order",
                "llm_pred": "ERROR",
                "llm_overlay_pred": "ERROR",
                "error": "provider_error",
            }
        ],
    )
    assert rows[0]["llm_pred"] == rows[0]["llm_overlay_pred"] == "ERROR"
    assert rows[0]["runtime_pred"] == "cancel_order"


def test_error_stays_in_total_and_per_label_denominators():
    result = benchmark.summarize(
        [{"gold": "refund", "pred": "ERROR"}, {"gold": "refund", "pred": "refund"}], "pred"
    )
    assert result["n"] == 2 and result["correct"] == 1 and result["accuracy"] == 0.5
    assert result["per_label"]["refund"]["support"] == 2
    assert result["per_label"]["refund"]["recall"] == 0.5
    assert result["per_label"]["refund"]["f1"] == pytest.approx(2 / 3)
    assert result["confusion"] == {"refund -> ERROR": 1}


async def test_provider_failure_is_not_mislabeled_as_model_success():
    class Unavailable(FakeLLMProvider):
        async def generate(self, *args, **kwargs):
            raise LLMProviderError("unavailable")

    row = await benchmark.classify_one(example(), Unavailable())
    assert row["llm_pred"] == row["llm_overlay_pred"] == "ERROR"
    assert row["runtime_pred"] == "cancel_order"
    assert row["error"] == "provider_error" and row["fallback_used"]


async def test_parse_failure_is_not_mislabeled_as_model_success():
    provider = FakeLLMProvider({"": '{"label":"cancel_order"}'})
    row = await benchmark.classify_one(example(), provider)
    assert len(provider.calls) == 1
    assert row["llm_pred"] == row["llm_overlay_pred"] == "ERROR"
    assert row["runtime_pred"] == "cancel_order" and row["error"] == "parse_error"


async def test_one_completion_exposes_overlay_improvement():
    provider = model("refund")
    row = await benchmark.classify_one(example("请转人工", "human_handoff"), provider)
    assert len(provider.calls) == 1
    assert row["llm_pred"] == "refund" and row["llm_overlay_pred"] == "human_handoff"
    assert not row["fallback_used"] and row["error"] is None


async def test_complex_coupon_query_is_no_longer_overridden_by_cancel_word():
    provider = model("coupon")
    row = await benchmark.classify_one(
        example("我不想取消购买，只是问优惠券的使用规则有哪些限制。", "coupon"), provider
    )
    assert len(provider.calls) == 1
    assert row["llm_pred"] == row["llm_overlay_pred"] == "coupon"
    assert row["gold"] == "coupon" and row["error"] is None
