"""Reviewed E2E labels preserve inputs and check facts instead of answer keywords."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from app.config.settings import Settings
from app.core.enums import DocumentCategory
from app.retrieval.corpus import load_manifest
from app.retrieval.unstructured_parser import parse_path
from app.schemas.agent import ToolResult
from eval.business_cases import ROOT, BusinessTurn, check_turn, load_business_cases, run_cases
from eval.calibrated_e2e import annotation_source

DATA = ROOT / "eval/dataset/headphones_commerce_v1"
REVIEWED = DATA / "e2e_reviewed20_v1_manifest.json"


def test_reviewed_inputs_preserve_all_16_original_scenarios_and_add_only_four():
    old, _ = load_business_cases(DATA / "e2e_development16_manifest.json")
    new, info = load_business_cases(REVIEWED)
    assert len(new) == 20 and sum(len(case.turns) for case in new) == 35
    assert [[t.message for t in c.turns] for c in new[:16]] == [
        [t.message for t in c.turns] for c in old
    ]
    assert [c.id for c in new[16:]] == info["new_case_ids"]
    original = DATA / info["reviewed_from"]["file"]
    assert hashlib.sha256(original.read_bytes()).hexdigest() == info["reviewed_from"]["sha256"]
    assert info["annotation_status"] != "independently_reviewed"


def test_each_turn_has_source_review_rubric_and_references_match_real_chunks():
    cases, info = load_business_cases(REVIEWED)
    entry = info["rubric"]
    path = DATA / entry["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    expected = {(case.id, i): turn for case in cases for i, turn in enumerate(case.turns)}
    assert len(rows) == len(expected) == 35
    assert len({row["id"] for row in rows}) == 35
    corpus = ROOT / "corpora/headphones_commerce_v1"
    manifest = load_manifest(corpus)
    assert manifest is not None
    docs = {doc.id: doc for doc in manifest.documents}
    chunks = {}
    settings = Settings(_env_file=None, app_env="testing", unstructured_enabled=False)
    for file, doc, _ in manifest.checked_files(corpus):
        assert doc is not None
        for chunk in parse_path(
            file,
            document_id=doc.id,
            title=doc.title,
            category=doc.category or DocumentCategory.PRODUCT,
            settings=settings,
            policy_version=manifest.version,
        ):
            chunks[chunk.chunk_id] = chunk
    for row in rows:
        turn = expected[row["case_id"], row["turn"]]
        assert row["message"] == turn.message
        assert row["reference_answer"] and row["semantic_review_required"]
        assert not row["reference_answer_is_exact_match_target"]
        assert row["acceptable_response_modes"]
        assert {f["id"] for f in row["required_facts"]} == set(turn.required_fact_chunks)
        for fact in row["required_facts"]:
            for evidence in fact["evidence"]:
                chunk = chunks[evidence["chunk_id"]]
                assert evidence["document_id"] == chunk.document_id
                assert evidence["quote"] == chunk.content
                assert evidence["document_sha256"] == docs[chunk.document_id].sha256
                assert evidence["source_id"] == docs[chunk.document_id].source_id
    for item in info["implementation_sources"]:
        assert (
            hashlib.sha256(annotation_source(REVIEWED, item).read_bytes()).hexdigest()
            == item["sha256"]
        )


def test_open_pairing_question_accepts_one_applicable_initial_check():
    cases, _ = load_business_cases(REVIEWED)
    turn = cases[0].turns[0]
    trace = {
        "retrieved_document_ids": ["wh_ch720n_pairing_restart"],
        "retrieved_chunks": [{"chunk_id": "wh_ch720n_pairing_restart_00"}],
    }
    response = {
        "citations": [
            {
                "document_id": "wh_ch720n_pairing_restart",
                "chunk_id": "wh_ch720n_pairing_restart_00",
            }
        ],
        "refused": False,
    }
    assert all(check_turn(turn, response, 200, trace, []).values())


def test_allowed_clarification_does_not_require_invented_citations():
    cases, _ = load_business_cases(REVIEWED)
    turn = next(case for case in cases if case.id == "B02").turns[0]
    assert all(check_turn(turn, {"refused": False}, 200, {}, []).values())
    # This only passes the mechanical layer; actual clarification is reviewed separately.
    assert not turn.required_fact_chunks


def test_state_acknowledgment_checks_corrected_os_without_forcing_new_retrieval():
    cases, _ = load_business_cases(REVIEWED)
    turn = next(case for case in cases if case.id == "B03").turns[1]
    assert all(
        check_turn(turn, {"task": {"device_os": "macOS"}, "refused": False}, 200, {}, []).values()
    )
    assert not check_turn(
        turn, {"task": {"device_os": "Windows 11"}, "refused": False}, 200, {}, []
    )["device_os"]


@pytest.mark.parametrize(
    "results,expected",
    [
        ([], False),
        (
            [
                {
                    "name": "get_order",
                    "success": False,
                    "output": {"order_id": "ORD72002", "status": "shipped"},
                }
            ],
            False,
        ),
        (
            [
                {
                    "name": "get_order",
                    "success": True,
                    "output": {"order_id": "ORD72003", "status": "shipped"},
                }
            ],
            False,
        ),
        (
            [
                {
                    "name": "get_order",
                    "success": True,
                    "output": {"order_id": "ORD72002", "status": "paid"},
                }
            ],
            False,
        ),
        (
            [
                {
                    "name": "track_shipment",
                    "success": True,
                    "output": {"order_id": "ORD72002", "status": "shipped"},
                }
            ],
            False,
        ),
        (
            [
                {
                    "name": "get_order",
                    "success": True,
                    "output": {"order_id": "ORD72002", "status": "shipped"},
                }
            ],
            True,
        ),
    ],
)
def test_tool_check_needs_real_successful_result_not_order_number_in_answer(results, expected):
    turn = BusinessTurn(
        message="query",
        expected_behavior=["authorized lookup"],
        forbidden_behavior=["invent state"],
        checks={
            "tool_result": {
                "name": "get_order",
                "output": {"order_id": "ORD72002", "status": "shipped"},
            }
        },
    )
    result = check_turn(turn, {"answer": "ORD72002 已发货"}, 200, {"tool_results": results}, [])
    assert result["tool_result"] is expected


def test_unavailable_provider_is_not_a_successful_boundary_answer():
    turn = BusinessTurn(
        message="query", expected_behavior=["answer"], forbidden_behavior=["invent"]
    )
    result = check_turn(
        turn,
        {"error_code": None, "refused": True},
        200,
        {"assessment": {"status": "unavailable", "error_code": "LLM_PROVIDER_UNAVAILABLE"}},
        [],
    )
    assert result["http_ok"] and result["no_error"]
    assert not result["evidence_service_available"]


def test_intent_check_is_separate_from_answer_keywords():
    turn = BusinessTurn(
        message="query",
        expected_behavior=["product consultation"],
        forbidden_behavior=["create refund"],
        checks={"intent_in": ["product_consult"]},
    )
    assert check_turn(turn, {"intent": "product_consult"}, 200, {}, [])["intent_in"]
    assert not check_turn(turn, {"intent": "refund"}, 200, {}, [])["intent_in"]


async def test_graph_observer_retains_actual_tool_results_for_review():
    cases, _ = load_business_cases(REVIEWED)
    case = cases[-1]

    async def invoke(state):
        return {
            "tool_results": [
                ToolResult(
                    name="get_order",
                    success=True,
                    output={"order_id": "ORD72002", "status": "shipped"},
                )
            ]
        }

    service = SimpleNamespace(_invoke=invoke)

    class Client:
        async def post(self, path, *, json):
            await service._invoke({})
            return SimpleNamespace(status_code=200, json=lambda: {"intent": "order_inquiry"})

        async def get(self, path):
            return SimpleNamespace(json=lambda: [])

    report = await run_cases(Client(), service, [case])
    row = report["rows"][0]
    assert row["graph"]["tool_results"][0]["output"]["order_id"] == "ORD72002"
    assert row["checks"]["tool_result"]
    assert row["semantic_review"] == "pending"
    assert service._invoke is invoke


@pytest.mark.parametrize("field", ["rubric", "audit", "reviewed_from"])
def test_changed_review_material_is_rejected_before_execution(tmp_path, field):
    info = json.loads(REVIEWED.read_text(encoding="utf-8"))
    # Use absolute paths to unchanged originals except the deliberately corrupted sidecar.
    for name in ["development", "rubric", "audit", "reviewed_from"]:
        info[name]["file"] = str((DATA / info[name]["file"]).resolve())
    bad = tmp_path / "changed.jsonl"
    bad.write_text("changed", encoding="utf-8")
    info[field]["file"] = bad.name
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps(info), encoding="utf-8")
    # All files must stay within the selected registry, so copy unmodified inputs.
    for name in ["development", "rubric", "audit", "reviewed_from"]:
        if name == field:
            continue
        original = DATA / json.loads(REVIEWED.read_text(encoding="utf-8"))[name]["file"]
        target = tmp_path / original.name
        target.write_bytes(original.read_bytes())
        info[name]["file"] = target.name
    registry.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{field} fingerprint changed"):
        load_business_cases(registry)
