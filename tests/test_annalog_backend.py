"""Boundary and lifecycle tests for the real ANNalog adapter.

Tests use a fake decoder behind the adapter's private boundary. They verify the
contracts the upstream decoder cannot guarantee for us: request-level output
caps, prefix compatibility, and process-state cleanup.
"""

from __future__ import annotations

import os
from contextlib import nullcontext

import pytest
from caddforge.core.job import JobStatus

from cadd_ml.analogs.annalog_backend import (
    AnnalogBackendGenerator,
    _allocate_budget,
    _CpuBudgetGuard,
)
from cadd_ml.analogs.config import AnnalogConfig
from cadd_ml.analogs.generation import GeneratedSmiles, GenerationRequest
from cadd_ml.analogs.workflow import AnnalogWorkflow


def _config(**updates: object) -> AnnalogConfig:
    """Build a lightweight config for adapter-boundary tests."""
    values: dict[str, object] = {
        "input_smiles": "CC(C)O",
        "checks": {"enabled": False},
        "size": {"enforce": False},
        "physchem": {"enabled": False},
        "closeness": {"enforce": False},
    }
    values.update(updates)
    return AnnalogConfig(**values)


def _generated(label: str, count: int) -> list[GeneratedSmiles]:
    """Return deliberately overfull fake decoder output."""
    return [
        GeneratedSmiles(f"{label}-{index}", -float(index)) for index in range(count)
    ]


@pytest.mark.parametrize(
    ("total", "branches", "expected"),
    [
        (1, 6, [1, 0, 0, 0, 0, 0]),
        (7, 3, [3, 2, 2]),
        (6, 3, [2, 2, 2]),
    ],
)
def test_budget_allocation_is_exact(
    total: int, branches: int, expected: list[int]
) -> None:
    """Fan-out allocation preserves the request cap exactly, including small widths."""
    assert _allocate_budget(total, branches) == expected
    assert sum(_allocate_budget(total, branches)) == total


def test_variant_fanout_never_exceeds_requested_total(monkeypatch) -> None:
    """Variants distribute width exactly instead of forcing one output per branch."""
    import cadd_ml.analogs.annalog_backend as backend_module

    backend = AnnalogBackendGenerator(_config())
    monkeypatch.setattr(
        backend_module,
        "randomized_smiles",
        lambda smiles, count, seed: ["variant-a", "variant-b"],
    )
    calls: list[tuple[str, int]] = []

    def fake_once(generator, smiles, request, encoding):
        calls.append((smiles, request.generation_number))
        return _generated(encoding, request.generation_number + 3)

    monkeypatch.setattr(backend, "_generate_once", fake_once)
    request = GenerationRequest(
        method="beam",
        generation_number=7,
        exploration="variants",
        variant_number=2,
    )
    results = backend._generate_variants(object(), "seed", request)

    assert calls == [("seed", 3), ("variant-a", 2), ("variant-b", 2)]
    assert len(results) == 7


def test_width_one_variants_make_one_call_and_one_output(monkeypatch) -> None:
    """A width below variant count never multiplies into hidden work."""
    import cadd_ml.analogs.annalog_backend as backend_module

    backend = AnnalogBackendGenerator(_config())
    monkeypatch.setattr(
        backend_module,
        "randomized_smiles",
        lambda smiles, count, seed: ["variant-a", "variant-b", "variant-c"],
    )
    calls: list[int] = []

    def fake_once(generator, smiles, request, encoding):
        calls.append(request.generation_number)
        return _generated(encoding, 3)

    monkeypatch.setattr(backend, "_generate_once", fake_once)
    request = GenerationRequest(
        method="beam", generation_number=1, exploration="variants", variant_number=3
    )
    results = backend._generate_variants(object(), "seed", request)

    assert calls == [1]
    assert len(results) == 1


def test_recursive_fanout_never_exceeds_requested_total(monkeypatch) -> None:
    """Recursive descendants share one global cap across depths and parents."""
    backend = AnnalogBackendGenerator(_config())
    calls: list[int] = []

    def fake_once(generator, smiles, request, encoding):
        calls.append(request.generation_number)
        return _generated(f"{encoding}-{smiles}", request.generation_number + 2)

    monkeypatch.setattr(backend, "_generate_once", fake_once)
    request = GenerationRequest(
        method="beam", generation_number=5, exploration="recursive", loops=3
    )
    results = backend._generate_recursive(object(), "seed", request)

    assert calls == [2, 1, 1, 1]
    assert len(results) == 5
    assert sum(calls) == 5


def test_generate_once_defensively_clamps_upstream_output(monkeypatch) -> None:
    """An upstream over-return cannot violate the request boundary."""
    import cadd_ml.analogs.annalog_backend as backend_module

    backend = AnnalogBackendGenerator(_config())
    monkeypatch.setattr(backend_module, "_RngGuard", lambda: nullcontext())

    class Decoder:
        def generate_smiles(self, **kwargs):
            return [("CCO", -1.0), ("CCN", -2.0), ("CCC", -3.0)]

    results = backend._generate_once(
        Decoder(),
        "CCO",
        GenerationRequest(method="beam", generation_number=1),
        "seed",
    )
    assert [result.smiles for result in results] == ["CCO"]


def test_literal_prefix_with_variants_fails_before_model_loading(monkeypatch) -> None:
    """A valid seed literal cannot silently target randomized spellings."""
    backend = AnnalogBackendGenerator(_config())
    monkeypatch.setattr(
        backend,
        "_ensure_loaded",
        lambda: pytest.fail("model loading must not start for invalid request"),
    )
    request = GenerationRequest(
        method="beam",
        generation_number=4,
        exploration="variants",
        prefix="CC(",
    )
    with pytest.raises(ValueError, match="only supported"):
        backend.generate("CC(C)O", request)


def test_literal_prefix_with_normal_exploration_is_forwarded(monkeypatch) -> None:
    """Literal prefixes remain supported for the one spelling they name."""
    backend = AnnalogBackendGenerator(_config())
    seen: list[GenerationRequest] = []
    monkeypatch.setattr(backend, "_ensure_loaded", lambda: object())
    monkeypatch.setattr(backend, "_preflight", lambda seed: None)

    def fake_once(generator, smiles, request, encoding):
        seen.append(request)
        return _generated(encoding, 1)

    monkeypatch.setattr(backend, "_generate_once", fake_once)
    request = GenerationRequest(
        method="beam", generation_number=4, exploration="normal", prefix="CC("
    )
    assert len(backend.generate("CC(C)O", request)) == 1
    assert seen[0].prefix == "CC("


@pytest.mark.parametrize("value", [-1, True])
def test_invalid_numeric_prefix_fails_config_validation(value: int | bool) -> None:
    """Numeric values upstream would slice or coerce unexpectedly are rejected."""
    with pytest.raises(ValueError, match="generation.prefix"):
        AnnalogConfig(input_smiles="CCO", generation={"prefix": value})


def test_cpu_budget_guard_restores_process_state() -> None:
    """A completed backend cannot leave environment or Torch thread state behind."""
    import torch

    variables = _CpuBudgetGuard._VARIABLES
    previous_env = {name: os.environ.get(name) for name in variables}
    previous_threads = torch.get_num_threads()
    guard = _CpuBudgetGuard(1)
    try:
        assert guard.apply() == 1
        assert all(os.environ[name] == "1" for name in variables)
        assert torch.get_num_threads() == 1
        assert guard.torch_interop_threads == torch.get_num_interop_threads()
    finally:
        guard.close()
    assert torch.get_num_threads() == previous_threads
    assert {name: os.environ.get(name) for name in variables} == previous_env


def test_workflow_closes_only_its_owned_generator(tmp_path) -> None:
    """Owned real backends close on both success and failure; injected seams do not."""

    class ClosableGenerator:
        def __init__(self, fail: bool = False) -> None:
            self.closed = 0
            self.fail = fail

        def generate(self, seed_smiles, request):
            if self.fail:
                raise RuntimeError("synthetic generator failure")
            return [GeneratedSmiles("CCN", -1.0)]

        def describe(self):
            return {"backend": "closable-fake"}

        def close(self):
            self.closed += 1

    config = _config(
        run_directory=tmp_path / "owned",
        registry_path=tmp_path / "registry.sqlite",
        targets={"target_molecules": 1, "max_rounds": 1},
    )
    owned = ClosableGenerator()
    workflow = AnnalogWorkflow(config)
    workflow._runtime_generator = owned
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.COMPLETED
    assert owned.closed == 1

    failing = ClosableGenerator(fail=True)
    failing_workflow = AnnalogWorkflow(
        config.model_copy(
            update={
                "run_directory": tmp_path / "failed",
                "registry_path": tmp_path / "failed.sqlite",
            }
        )
    )
    failing_workflow._runtime_generator = failing
    failed = failing_workflow.run(failing_workflow.prepare_job())
    assert failed.status == JobStatus.FAILED
    assert failing.closed == 1

    injected = ClosableGenerator()
    injected_workflow = AnnalogWorkflow(
        config.model_copy(
            update={
                "run_directory": tmp_path / "injected",
                "registry_path": tmp_path / "injected.sqlite",
            }
        ),
        generator=injected,
    )
    injected_result = injected_workflow.run(injected_workflow.prepare_job())
    assert injected_result.status == JobStatus.COMPLETED
    assert injected.closed == 0
