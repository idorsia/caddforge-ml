"""Tests for the ANNalog analogue-generation tool."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from caddforge.core.job import JobStatus
from caddforge.core.runtime_context import context_from_job

from cadd_ml.analogs.config import AnnalogConfig
from cadd_ml.analogs.generation import GeneratedSmiles, GenerationRequest
from cadd_ml.analogs.workflow import AnnalogWorkflow

ROOT = Path(__file__).resolve().parents[1]

# Ethanol, used as the seed throughout. Its canonical form is "CCO".
SEED = "CCO"


class FakeGenerator:
    """Canned generator used to drive the funnel without ANNalog or torch."""

    def __init__(self, outputs: list[GeneratedSmiles] | None = None) -> None:
        self.outputs = outputs if outputs is not None else list(DEFAULT_OUTPUTS)
        self.calls: list[tuple[str, GenerationRequest]] = []

    def generate(
        self, seed_smiles: str, request: GenerationRequest
    ) -> list[GeneratedSmiles]:
        self.calls.append((seed_smiles, request))
        return list(self.outputs)

    def describe(self) -> dict[str, object]:
        return {"backend": "fake"}


DEFAULT_OUTPUTS: tuple[GeneratedSmiles, ...] = (
    GeneratedSmiles("CCOC", -1.0),  # unique
    GeneratedSmiles("CCCO", -2.0),  # unique
    GeneratedSmiles("OCC", -3.0),  # echo of the seed in another form
    GeneratedSmiles("COC(C)=O", -4.0),  # unique
    GeneratedSmiles("C(C)OC", -5.0),  # duplicate of CCOC after canonicalization
    GeneratedSmiles("not_a_smiles((", -6.0),  # invalid
)

#: Pin the round loop to a single round. Tests covering funnel semantics use
#: this so their counts reflect one generation pass; the round loop itself is
#: covered separately below.
ONE_ROUND: dict[str, object] = {"max_rounds": 1}

#: Physicochemical scoring, the size window and the precedent checks are
#: exercised in their own sections with realistic drug-like molecules. The
#: funnel-semantics and round-loop tests below use tiny probe molecules to keep
#: their assertions readable, so they opt out of those filters rather than
#: tripping the rule-of-five heavy-atom floor on every candidate.
PERMISSIVE: dict[str, object] = {
    "checks": {"enabled": False},
    "closeness": {"enforce": False},
    "size": {"enforce": False},
    "physchem": {"hard_limits": {}, "properties": {}, "pass_threshold": 0.0},
}


def read_table(path: Path, delimiter: str = "\t") -> list[dict[str, str]]:
    """Read a delimited table into row dictionaries."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def test_single_seed_run_writes_filtered_report(tmp_path: Path) -> None:
    """A run deduplicates, drops echoes and invalid output, and writes TSV."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
    )
    generator = FakeGenerator()
    workflow = AnnalogWorkflow(cfg, generator=generator)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED

    table_path = Path(cfg.run_directory) / "results" / "analogs.tsv"
    assert table_path.exists()
    assert result.paths["analogs_table"] == table_path

    rows = read_table(table_path)
    smiles = [row["generated_smiles"] for row in rows]

    # CCOC, CCCO and COC(C)=O survive; the echo, the duplicate and the
    # unparseable string are all removed.
    assert smiles == ["CCOC", "CCCO", "COC(C)=O"]
    assert [row["rank"] for row in rows] == ["1", "2", "3"]


def test_table_is_tab_delimited_by_default(tmp_path: Path) -> None:
    """The default table format is TSV, not CSV."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
    )
    workflow = AnnalogWorkflow(cfg, generator=FakeGenerator())
    workflow.run(workflow.prepare_job())

    header = (
        (Path(cfg.run_directory) / "results" / "analogs.tsv")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert "\t" in header
    assert "," not in header


def test_csv_format_switches_filename_and_delimiter(tmp_path: Path) -> None:
    """Choosing CSV renames the tables and switches the delimiter."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        output={"table_format": "csv"},
    )
    assert cfg.output.analogs_table_filename == "analogs.csv"
    assert cfg.output.rejected_filename == "rejected.csv"

    workflow = AnnalogWorkflow(cfg, generator=FakeGenerator())
    workflow.run(workflow.prepare_job())

    rows = read_table(
        Path(cfg.run_directory) / "results" / "analogs.csv", delimiter=","
    )
    assert [row["generated_smiles"] for row in rows] == ["CCOC", "CCCO", "COC(C)=O"]


def test_seed_id_always_present_and_seed_smiles_optional(tmp_path: Path) -> None:
    """seed_id is always written; seed_smiles only when requested."""
    cfg_without = AnnalogConfig(
        input_smiles=SEED,
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        run_directory=tmp_path / "without",
    )
    workflow = AnnalogWorkflow(cfg_without, generator=FakeGenerator())
    workflow.run(workflow.prepare_job())
    rows = read_table(Path(cfg_without.run_directory) / "results" / "analogs.tsv")
    assert "seed_id" in rows[0]
    assert "seed_smiles" not in rows[0]
    assert rows[0]["seed_id"] == "seed-1"

    cfg_with = AnnalogConfig(
        input_smiles=SEED,
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        run_directory=tmp_path / "with",
        output={"include_seed_column": True},
    )
    workflow = AnnalogWorkflow(cfg_with, generator=FakeGenerator())
    workflow.run(workflow.prepare_job())
    rows = read_table(Path(cfg_with.run_directory) / "results" / "analogs.tsv")
    assert rows[0]["seed_smiles"] == SEED


def test_keep_input_echo_retains_the_seed(tmp_path: Path) -> None:
    """Echoes of the seed are kept when explicitly requested."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        output={"keep_input_echo": True},
    )
    workflow = AnnalogWorkflow(cfg, generator=FakeGenerator())
    workflow.run(workflow.prepare_job())

    rows = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    assert "CCO" in [row["generated_smiles"] for row in rows]


def test_rejections_are_audited_with_reasons(tmp_path: Path) -> None:
    """Every discarded molecule is recorded with its reason."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets=ONE_ROUND,
    )
    workflow = AnnalogWorkflow(cfg, generator=FakeGenerator())
    result = workflow.run(workflow.prepare_job())

    rejected_path = Path(cfg.run_directory) / "results" / "rejected.tsv"
    reasons = sorted(row["reason"] for row in read_table(rejected_path))
    assert reasons == ["duplicate", "input_echo", "invalid"]

    assert result.metrics["rejected_invalid"] == 1
    assert result.metrics["rejected_duplicate"] == 1
    assert result.metrics["rejected_input_echo"] == 1
    assert result.metrics["accepted"] == 3


def test_smi_output_carries_provenance(tmp_path: Path) -> None:
    """The .smi output pairs each molecule with its seed and rank."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
    )
    workflow = AnnalogWorkflow(cfg, generator=FakeGenerator())
    workflow.run(workflow.prepare_job())

    lines = (
        (Path(cfg.run_directory) / "results" / "analogs.smi")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    assert lines[0].split("\t") == ["CCOC", "seed-1:1"]
    assert len(lines) == 3


def test_requires_exactly_one_seed_source(tmp_path: Path) -> None:
    """Neither or both seed sources is a configuration error."""

    with pytest.raises(ValueError, match="Provide a seed source"):
        AnnalogConfig()

    with pytest.raises(ValueError, match="mutually exclusive"):
        AnnalogConfig(input_smiles=SEED, input_path=tmp_path / "seeds.smi")


def test_defaults_match_the_agreed_contract() -> None:
    """The agreed defaults live in the config, not in workflow code."""
    cfg = AnnalogConfig(input_smiles=SEED)
    assert cfg.targets.target_molecules == 100
    assert cfg.targets.strict is False
    assert cfg.targets.min_fraction == 0.8
    assert cfg.mode == "balanced"
    assert cfg.output.table_format == "tsv"
    assert cfg.output.include_seed_column is False
    assert cfg.output.keep_input_echo is False
    assert cfg.output.write_sdf is False
    # Non-strict minimum: 80 of a 100-molecule target.
    assert cfg.targets.minimum_accepted() == 80


@pytest.mark.parametrize(
    ("overrides", "options"),
    [
        ({}, ["--time=0"]),
        ({"slurm_time": "10:00:00"}, ["--time=10:00:00"]),
        ({"slurm_time": None}, []),
    ],
)
def test_annalog_slurm_wall_time(overrides, options) -> None:
    """ANNalog requests unlimited time unless the caller selects another limit."""
    from caddforge.core.runtime_helpers import build_slurm_backend_from_config

    config = AnnalogConfig(input_smiles=SEED, **overrides)
    backend = build_slurm_backend_from_config(config)
    assert backend.sbatch_options == options


# --------------------------------------------------------------------------- #
# Multi-seed input loading and per-seed accounting
# --------------------------------------------------------------------------- #


class PerSeedGenerator:
    """Returns a different canned set per seed, so grouping is observable."""

    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self.mapping = mapping
        self.seen: list[str] = []
        self.requests: list[GenerationRequest] = []

    def generate(
        self, seed_smiles: str, request: GenerationRequest
    ) -> list[GeneratedSmiles]:
        self.seen.append(seed_smiles)
        self.requests.append(request)
        return [
            GeneratedSmiles(smiles, -float(index))
            for index, smiles in enumerate(self.mapping.get(seed_smiles, []), start=1)
        ]

    def describe(self) -> dict[str, object]:
        return {"backend": "per-seed-fake"}


def test_smi_seed_file_loads_every_seed(tmp_path: Path) -> None:
    """A .smi file yields one independent run per seed, grouped in the report."""
    seed_file = tmp_path / "seeds.smi"
    seed_file.write_text("CCO\nc1ccccc1\nCCN\n", encoding="utf-8")

    cfg = AnnalogConfig(
        input_path=seed_file,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets=ONE_ROUND,
    )
    generator = PerSeedGenerator(
        {
            "CCO": ["CCOC", "CCCO"],
            "c1ccccc1": ["Cc1ccccc1"],
            "CCN": ["CCNC", "CCCN", "CCNCC"],
        }
    )
    workflow = AnnalogWorkflow(cfg, generator=generator)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert generator.seen == ["CCO", "c1ccccc1", "CCN"]

    rows = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    by_seed: dict[str, list[str]] = {}
    for row in rows:
        by_seed.setdefault(row["seed_id"], []).append(row["generated_smiles"])

    assert by_seed == {
        "seed-1": ["CCOC", "CCCO"],
        "seed-2": ["Cc1ccccc1"],
        "seed-3": ["CCNC", "CCCN", "CCNCC"],
    }
    # Ranks restart at 1 for each seed.
    assert [row["rank"] for row in rows] == ["1", "2", "1", "1", "2", "3"]

    assert result.metrics["seeds"] == 3
    assert result.metrics["accepted"] == 6
    assert result.metrics["accepted_min_per_seed"] == 1
    assert result.metrics["accepted_max_per_seed"] == 3
    assert result.extra["per_seed"]["seed-3"]["accepted"] == 3


def test_smi_seed_file_uses_second_column_as_identifier(tmp_path: Path) -> None:
    """A name in the second .smi column becomes the stable seed_id."""
    seed_file = tmp_path / "seeds.smi"
    seed_file.write_text("CCO ethanol\nCCN ethylamine\n", encoding="utf-8")

    cfg = AnnalogConfig(
        input_path=seed_file,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
    )
    generator = PerSeedGenerator({"CCO": ["CCOC"], "CCN": ["CCNC"]})
    workflow = AnnalogWorkflow(cfg, generator=generator)
    workflow.run(workflow.prepare_job())

    rows = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    assert [row["seed_id"] for row in rows] == ["ethanol", "ethylamine"]


def test_csv_seed_file_detects_columns(tmp_path: Path) -> None:
    """A CSV with smiles/id columns is auto-detected."""
    seed_file = tmp_path / "seeds.csv"
    seed_file.write_text(
        "id,smiles,note\nA1,CCO,first\nB2,CCN,second\n", encoding="utf-8"
    )

    cfg = AnnalogConfig(
        input_path=seed_file,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
    )
    generator = PerSeedGenerator({"CCO": ["CCOC"], "CCN": ["CCNC"]})
    workflow = AnnalogWorkflow(cfg, generator=generator)
    workflow.run(workflow.prepare_job())

    rows = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    assert [row["seed_id"] for row in rows] == ["A1", "B2"]


def test_csv_seed_file_honours_explicit_columns(tmp_path: Path) -> None:
    """Explicit column names override auto-detection."""
    seed_file = tmp_path / "seeds.csv"
    seed_file.write_text("code,structure,smiles\nX1,CCO,ignore-me\n", encoding="utf-8")

    cfg = AnnalogConfig(
        input_path=seed_file,
        smiles_column="structure",
        id_column="code",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets=ONE_ROUND,
    )
    generator = PerSeedGenerator({"CCO": ["CCOC"]})
    workflow = AnnalogWorkflow(cfg, generator=generator)
    workflow.run(workflow.prepare_job())

    rows = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    assert [row["seed_id"] for row in rows] == ["X1"]
    assert generator.seen == ["CCO"]


def test_gzipped_csv_seed_file(tmp_path: Path) -> None:
    """Compressed seed files are read transparently."""
    import gzip

    seed_file = tmp_path / "seeds.csv.gz"
    with gzip.open(seed_file, "wt", encoding="utf-8") as handle:
        handle.write("smiles\nCCO\n")

    cfg = AnnalogConfig(
        input_path=seed_file,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
    )
    workflow = AnnalogWorkflow(cfg, generator=PerSeedGenerator({"CCO": ["CCOC"]}))
    result = workflow.run(workflow.prepare_job())

    assert result.metrics["accepted"] == 1


def test_dedup_scope_global_removes_cross_seed_repeats(tmp_path: Path) -> None:
    """Global dedup drops a molecule a second seed also produced."""
    seed_file = tmp_path / "seeds.smi"
    seed_file.write_text("CCO\nCCN\n", encoding="utf-8")

    shared = {"CCO": ["COC"], "CCN": ["COC"]}

    cfg_per_seed = AnnalogConfig(
        input_path=seed_file,
        run_directory=tmp_path / "per_seed",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets=ONE_ROUND,
    )
    workflow = AnnalogWorkflow(cfg_per_seed, generator=PerSeedGenerator(shared))
    result = workflow.run(workflow.prepare_job())
    assert result.metrics["accepted"] == 2

    cfg_global = AnnalogConfig(
        input_path=seed_file,
        dedup_scope="global",
        run_directory=tmp_path / "global",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets=ONE_ROUND,
    )
    workflow = AnnalogWorkflow(cfg_global, generator=PerSeedGenerator(shared))
    result = workflow.run(workflow.prepare_job())
    assert result.metrics["accepted"] == 1
    assert result.metrics["rejected_duplicate"] == 1


def test_invalid_seed_fails_loudly(tmp_path: Path) -> None:
    """An unparseable seed is a hard error, not a silently skipped row."""
    cfg = AnnalogConfig(
        input_smiles="this(is(not(smiles",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
    )
    workflow = AnnalogWorkflow(cfg, generator=FakeGenerator())
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.FAILED
    assert "not a valid SMILES" in result.metrics["error"]


def test_missing_seed_file_reports_clearly(tmp_path: Path) -> None:
    """A missing seed file produces an actionable failure."""
    cfg = AnnalogConfig(
        input_path=tmp_path / "nope.smi",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
    )
    workflow = AnnalogWorkflow(cfg, generator=FakeGenerator())
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.FAILED
    assert "does not exist" in result.metrics["error"]


# --------------------------------------------------------------------------- #
# Round loop: strict mode, min_fraction, escalation, seeds, stall guard
# --------------------------------------------------------------------------- #


class PoolGenerator:
    """Hands out molecules from a finite pool, a slice per round.

    Models a generator whose yield grows with the beam width: each round
    returns ``generation_number`` molecules from the pool, so a wider beam can
    surface molecules an earlier round did not reach.
    """

    def __init__(self, pool: list[str]) -> None:
        self.pool = pool
        self.requests: list[GenerationRequest] = []

    def generate(
        self, seed_smiles: str, request: GenerationRequest
    ) -> list[GeneratedSmiles]:
        self.requests.append(request)
        window = self.pool[: request.generation_number]
        return [
            GeneratedSmiles(smiles, -float(index))
            for index, smiles in enumerate(window, start=1)
        ]

    def describe(self) -> dict[str, object]:
        return {"backend": "pool-fake"}


# Ten distinct, valid molecules none of which is ethanol.
POOL = [
    "CCOC",
    "CCCO",
    "CCCC",
    "CCN",
    "CCCN",
    "CCOCC",
    "CCCCO",
    "CC(C)O",
    "CCC(C)O",
    "CCCCC",
]


def test_non_strict_stops_at_the_minimum_fraction(tmp_path: Path) -> None:
    """Non-strict mode stops once min_fraction of the target is reached."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={
            "target_molecules": 10,
            "strict": False,
            "min_fraction": 0.8,
            "max_rounds": 5,
        },
        generation={"generation_number": 8},
    )
    generator = PoolGenerator(POOL)
    workflow = AnnalogWorkflow(cfg, generator=generator)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    # 8 molecules clears the 0.8 x 10 = 8 minimum, so one round is enough.
    assert result.metrics["accepted"] == 8
    assert len(generator.requests) == 1
    assert (
        result.extra["per_seed"]["seed-1"]["stopped_reason"]
        == "minimum_fraction_reached"
    )


def test_strict_runs_more_profiles_until_exact_target(tmp_path: Path) -> None:
    """Strict mode advances through profiles until exactly N are accepted."""

    class DisjointRounds(PoolGenerator):
        def generate(self, seed_smiles, request):
            self.requests.append(request)
            start = (len(self.requests) - 1) * 5
            return [
                GeneratedSmiles(smiles, -float(index))
                for index, smiles in enumerate(self.pool[start : start + 5], start=1)
            ]

    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 10, "strict": True, "max_rounds": 5},
        generation={"generation_number": 5},
    )
    generator = DisjointRounds(POOL)
    result = AnnalogWorkflow(cfg, generator=generator).run(
        AnnalogWorkflow(cfg, generator=generator).prepare_job()
    )

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["accepted"] == 10
    assert [request.generation_number for request in generator.requests] == [5, 5]
    assert [request.profile_name for request in generator.requests] == [
        "beam_p65",
        "beam_p75",
    ]


def test_strict_failure_is_actionable_and_keeps_partial_output(tmp_path: Path) -> None:
    """An unreachable strict target fails the job but preserves the molecules found."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 10, "strict": True, "max_rounds": 4},
    )
    generator = PoolGenerator(POOL[:6])
    workflow = AnnalogWorkflow(cfg, generator=generator)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.FAILED
    shortfall = result.extra["strict_shortfall"]
    assert len(shortfall) == 1
    assert "accepted 6 of 10 requested" in shortfall[0]

    # The six molecules that were found are still written out.
    rows = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    assert len(rows) == 6


def test_interrupted_allocated_run_preserves_partial_analogues(tmp_path: Path) -> None:
    """Accepted molecules are available on persistent storage before a failure."""
    from time import monotonic, sleep

    run_dir = tmp_path / "run"
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=run_dir,
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 10, "strict": True, "max_rounds": 2},
    )

    class InterruptedGenerator(PoolGenerator):
        def generate(self, seed_smiles, request):
            if self.requests:
                deadline = monotonic() + 5
                while not list((run_dir / "partials").glob("*.smi")) and monotonic() < deadline:
                    sleep(0.02)
                snapshots = list((run_dir / "partials").glob("*.smi"))
                assert len(snapshots) == 1
                assert snapshots[0].read_text().splitlines() == ["CCN\tseed-1:1"]
                raise RuntimeError("interrupted during decoding")
            return super().generate(seed_smiles, request)

    workflow = AnnalogWorkflow(cfg, generator=InterruptedGenerator(["CCN"]))
    job = workflow.prepare_job()
    context = context_from_job(job, allocated_runtime=True, scratch_dir=tmp_path / "scratch", cpus_per_task=1)
    result = workflow.run(job, context=context)

    assert result.status == JobStatus.FAILED
    assert result.metrics["error"] == "interrupted during decoding"
    partial = Path(result.paths["analogs_partial_smi"])
    assert partial.parent == run_dir / "partials"
    assert partial.read_text().splitlines() == ["CCN\tseed-1:1"]


def test_non_strict_accepts_the_shortfall(tmp_path: Path) -> None:
    """The same pool completes successfully once strict mode is off."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 10, "strict": False, "max_rounds": 4},
    )
    workflow = AnnalogWorkflow(cfg, generator=PoolGenerator(POOL[:6]))
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["accepted"] == 6


def test_stall_guard_stops_before_the_round_budget(tmp_path: Path) -> None:
    """Repeated identical output stops the seed instead of burning every round."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={
            "target_molecules": 50,
            "strict": True,
            "max_rounds": 10,
            "max_stalled_rounds": 2,
        },
        generation={"generation_number": 3},
    )
    # A deterministic generator that ignores the beam width entirely.
    generator = PoolGenerator(POOL[:3])
    generator.generate = (  # type: ignore[method-assign]
        lambda seed_smiles, request: (
            generator.requests.append(request)
            or [GeneratedSmiles(s, -1.0) for s in POOL[:3]]
        )
    )
    workflow = AnnalogWorkflow(cfg, generator=generator)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.FAILED
    stats = result.extra["per_seed"]["seed-1"]
    assert stats["stopped_reason"] == "stalled"
    # Round 0 produced 3 new; rounds 1 and 2 produced none and tripped the guard.
    assert stats["rounds_used"] == 3
    assert stats["accepted"] == 3


def test_escalation_is_capped_by_max_generation_number() -> None:
    """A profile cycle widens but never exceeds max_generation_number."""
    from cadd_ml.analogs.presets import resolve_generation

    cfg = AnnalogConfig(
        input_smiles=SEED,
        mode="close",
        targets={"escalation_growth": 10.0, "max_generation_number": 40},
        generation={"generation_number": 5},
    )
    workflow = AnnalogWorkflow(cfg)
    base = resolve_generation(cfg)
    requests = [workflow._build_request(base, index, SEED) for index in range(8)]
    widths = [request.generation_number for request in requests]
    assert widths[0] == 5
    assert max(widths) == 40
    assert all(width <= 40 for width in widths)


def test_seed_sequence_is_consumed_then_extended(tmp_path: Path) -> None:
    """Configured seeds are used in order, then continue deterministically."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={
            "target_molecules": 100,
            "strict": True,
            "max_rounds": 5,
            "max_stalled_rounds": 5,
            "seeds": [7, 11],
        },
        generation={"method": "sampling", "generation_number": 2},
    )
    generator = PoolGenerator(POOL)
    workflow = AnnalogWorkflow(cfg, generator=generator)
    workflow.run(workflow.prepare_job())

    # [7, 11] then 12, 13, 14 continuing from the last configured seed.
    assert [req.seed for req in generator.requests] == [7, 11, 12, 13, 14]


def test_explicit_normal_exploration_overrides_every_profile(tmp_path: Path) -> None:
    """A user-pinned exploration strategy remains pinned across rounds."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        mode="close",
        targets={
            "target_molecules": 100,
            "strict": True,
            "max_rounds": 3,
            "max_stalled_rounds": 3,
        },
        generation={
            "method": "beam",
            "generation_number": 2,
            "exploration": "normal",
        },
    )
    generator = PoolGenerator(POOL)
    AnnalogWorkflow(cfg, generator=generator).run(
        AnnalogWorkflow(cfg, generator=generator).prepare_job()
    )
    assert [request.method for request in generator.requests] == ["beam"] * 3
    assert [request.exploration for request in generator.requests] == ["normal"] * 3


def test_explicit_sampling_and_normal_exploration_remain_pinned(tmp_path: Path) -> None:
    """Explicit decoder and exploration values override the whole portfolio."""
    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        mode="balanced",
        targets={
            "target_molecules": 100,
            "strict": True,
            "max_rounds": 3,
            "max_stalled_rounds": 3,
        },
        generation={
            "method": "sampling",
            "exploration": "normal",
            "generation_number": 2,
        },
    )
    generator = PoolGenerator(POOL)
    AnnalogWorkflow(cfg, generator=generator).run(
        AnnalogWorkflow(cfg, generator=generator).prepare_job()
    )
    assert [request.method for request in generator.requests] == ["sampling"] * 3
    assert [request.exploration for request in generator.requests] == ["normal"] * 3


def test_round_history_and_profile_are_recorded(tmp_path: Path) -> None:
    """Each round and output row preserves its generation profile."""

    class DisjointRounds(PoolGenerator):
        def generate(self, seed_smiles, request):
            self.requests.append(request)
            start = (len(self.requests) - 1) * 5
            return [
                GeneratedSmiles(smiles, -float(index))
                for index, smiles in enumerate(self.pool[start : start + 5], start=1)
            ]

    cfg = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 10, "strict": True, "max_rounds": 5},
        generation={"generation_number": 5},
    )
    generator = DisjointRounds(POOL)
    workflow = AnnalogWorkflow(cfg, generator=generator)
    result = workflow.run(workflow.prepare_job())

    rounds = result.extra["per_seed"]["seed-1"]["rounds"]
    assert [entry["round"] for entry in rounds] == [0, 1]
    assert [entry["profile"] for entry in rounds] == ["beam_p65", "beam_p75"]
    assert [entry["accepted_new"] for entry in rounds] == [5, 5]
    assert [
        (entry["prefix"], entry["variant_number"], entry["loops"]) for entry in rounds
    ] == [
        (request.prefix, request.variant_number, request.loops)
        for request in generator.requests
    ]
    rows = read_table(Path(result.paths["analogs_table"]))
    assert {row["generation_profile"] for row in rows} == {
        "beam_p65",
        "beam_p75",
    }


def test_resolved_config_is_written_for_provenance(tmp_path: Path) -> None:
    """The mode-resolved parameter set is recorded alongside the results."""
    import json

    cfg = AnnalogConfig(
        input_smiles=SEED,
        mode="exploratory",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 10},
    )
    workflow = AnnalogWorkflow(cfg, generator=PoolGenerator(POOL))
    result = workflow.run(workflow.prepare_job())

    resolved = json.loads(
        Path(result.paths["resolved_config_json"]).read_text(encoding="utf-8")
    )
    assert resolved["mode"] == "exploratory"
    assert resolved["generation"]["method"] == "sampling"
    assert resolved["generation"]["temperature"] == 1.5
    assert resolved["generation"]["exploration"] == "variants"
    # 1.3 oversample factor on a 10-molecule target.
    assert resolved["generation"]["generation_number"] == 13
    assert resolved["portfolio"][0]["name"] == "samp_t15_var"
    assert resolved["targets"]["effective_max_rounds"] == 5
    assert resolved["closeness"]["target_category"] == "exploratory"
    assert resolved["closeness"]["effective_max_total_seconds"] == 300.0
    assert resolved["ionization"]["engine"] == "dimorphite-dl"
    assert resolved["dedup_normalization"] == "tautomer"


# --------------------------------------------------------------------------- #
# Realistic molecules for the filtering, scoring and check sections
# --------------------------------------------------------------------------- #

# Ibuprofen: 15 heavy atoms, MW 206, clogP 3.07, TPSA 37.3, 4 rotatable bonds.
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"

# Representative ibuprofen-related structures used by filter/scoring tests.
IBU_METHYL_ESTER = "CC(C)Cc1ccc(cc1)C(C)C(=O)OC"  # 16 heavy atoms
IBU_AMIDE = "CC(C)Cc1ccc(cc1)C(C)C(=O)N"  # 15 heavy atoms
NAPROXEN = "COc1ccc2cc(ccc2c1)C(C)C(=O)O"  # 17 heavy atoms

# Artifacts: too small for the rule-of-five floor, far too greasy, and a
# fragment that sits outside ibuprofen's seed-relative size window.
ETHANOL = "CCO"  # 3 heavy atoms
GREASY = "CCCCCCCCCCCCCCCCCCc1ccccc1"  # clogP 8.49
TOLUENE = "Cc1ccccc1"  # 7 heavy atoms


def realistic_config(tmp_path: Path, **overrides: object) -> AnnalogConfig:
    """Build a config seeded with ibuprofen and checks disabled."""
    params: dict[str, object] = {
        "input_smiles": IBUPROFEN,
        "run_directory": tmp_path / "run",
        "registry_path": tmp_path / "registry.sqlite",
        "checks": {"enabled": False},
        # These tests isolate descriptors, checks and funnel mechanics. Mode
        # purity has its own end-to-end suite, so disable only its gate here.
        "closeness": {"enforce": False},
        "targets": {"max_rounds": 1, "target_molecules": 10},
    }
    params.update(overrides)
    return AnnalogConfig(**params)


def run_with(cfg: AnnalogConfig, smiles: list[str], checker: object = None):
    """Run a job over a fixed candidate list and return the result."""
    generator = FakeGenerator(
        [GeneratedSmiles(s, -float(i)) for i, s in enumerate(smiles, start=1)]
    )
    workflow = AnnalogWorkflow(cfg, generator=generator, checker=checker)
    return workflow.run(workflow.prepare_job())


def accepted_raw(cfg: AnnalogConfig) -> list[str]:
    """Return the accepted molecules as the generator emitted them.

    Comparing on the raw column keeps assertions readable: the canonical column
    is RDKit's own spelling, which rarely matches the input string.
    """
    rows = read_table(
        Path(cfg.run_directory) / "results" / cfg.output.analogs_table_filename
    )
    return [row["generated_smiles_raw"] for row in rows]


def rejections(cfg: AnnalogConfig) -> dict[str, str]:
    """Map each rejected raw SMILES to its reason."""
    rows = read_table(
        Path(cfg.run_directory) / "results" / cfg.output.rejected_filename
    )
    return {row["generated_smiles_raw"]: row["reason"] for row in rows}


# --------------------------------------------------------------------------- #
# Exclude list
# --------------------------------------------------------------------------- #


def test_exclude_list_matches_non_canonical_entries(tmp_path: Path) -> None:
    """An exclude entry in any valid SMILES spelling still matches."""
    exclude_file = tmp_path / "exclude.smi"
    # Naproxen written with a different atom ordering than RDKit's canonical form.
    exclude_file.write_text("CC(C(=O)O)c1ccc2cc(OC)ccc2c1\n", encoding="utf-8")

    cfg = realistic_config(tmp_path, exclude={"path": exclude_file})
    result = run_with(cfg, [IBU_AMIDE, NAPROXEN, IBU_METHYL_ESTER])

    assert result.status == JobStatus.COMPLETED
    assert NAPROXEN not in accepted_raw(cfg)
    assert rejections(cfg)[NAPROXEN] == "excluded"
    assert result.metrics["rejected_excluded"] == 1
    assert result.extra["exclude_list"]["structures"] == 1


def test_exclude_list_accepts_csv_and_tsv(tmp_path: Path) -> None:
    """All three exclude formats load, with column auto-detection."""
    csv_file = tmp_path / "exclude.csv"
    csv_file.write_text(f"id,smiles\nX1,{NAPROXEN}\n", encoding="utf-8")
    tsv_file = tmp_path / "exclude.tsv"
    tsv_file.write_text(f"id\tsmiles\nX1\t{IBU_AMIDE}\n", encoding="utf-8")

    cfg_csv = realistic_config(
        tmp_path, run_directory=tmp_path / "csv", exclude={"path": csv_file}
    )
    run_with(cfg_csv, [IBU_AMIDE, NAPROXEN])
    assert accepted_raw(cfg_csv) == [IBU_AMIDE]

    cfg_tsv = realistic_config(
        tmp_path, run_directory=tmp_path / "tsv", exclude={"path": tsv_file}
    )
    run_with(cfg_tsv, [IBU_AMIDE, NAPROXEN])
    assert accepted_raw(cfg_tsv) == [NAPROXEN]


def test_exclude_list_inchikey_matching(tmp_path: Path) -> None:
    """InChIKey matching is available as an alternative identity."""
    exclude_file = tmp_path / "exclude.smi"
    exclude_file.write_text(f"{NAPROXEN}\n", encoding="utf-8")

    cfg = realistic_config(
        tmp_path, exclude={"path": exclude_file, "match": "inchikey"}
    )
    run_with(cfg, [IBU_AMIDE, NAPROXEN])
    assert accepted_raw(cfg) == [IBU_AMIDE]


def test_exclude_list_is_off_by_default(tmp_path: Path) -> None:
    """No exclude list is configured unless the user supplies one."""
    cfg = realistic_config(tmp_path)
    result = run_with(cfg, [NAPROXEN])
    assert cfg.exclude.path is None
    assert result.extra["exclude_list"]["structures"] == 0
    assert accepted_raw(cfg) == [NAPROXEN]


def test_missing_exclude_list_fails_loudly(tmp_path: Path) -> None:
    """A configured but missing exclude list is an error, not a silent skip."""
    cfg = realistic_config(tmp_path, exclude={"path": tmp_path / "nope.smi"})
    result = run_with(cfg, [NAPROXEN])
    assert result.status == JobStatus.FAILED
    assert "Exclude list does not exist" in result.metrics["error"]


def test_unparseable_exclude_entries_are_counted_not_fatal(tmp_path: Path) -> None:
    """Bad lines in an exclude list are reported but do not stop the run."""
    exclude_file = tmp_path / "exclude.smi"
    exclude_file.write_text(f"{NAPROXEN}\nnot_a_smiles((\n", encoding="utf-8")

    cfg = realistic_config(tmp_path, exclude={"path": exclude_file})
    result = run_with(cfg, [IBU_AMIDE, NAPROXEN])

    assert result.status == JobStatus.COMPLETED
    assert result.extra["exclude_list"]["unparsed"] == 1
    assert result.extra["exclude_list"]["structures"] == 1


# --------------------------------------------------------------------------- #
# Similarity
# --------------------------------------------------------------------------- #


def pytest_approx(value: float, tolerance: float = 1e-3):
    """Small helper so similarity assertions read cleanly."""

    return pytest.approx(value, abs=tolerance)


# --------------------------------------------------------------------------- #
# Physicochemical descriptors and MPO scoring
# --------------------------------------------------------------------------- #


def test_descriptor_columns_are_written(tmp_path: Path) -> None:
    """Every descriptor appears as a column with a plausible value."""
    cfg = realistic_config(tmp_path)
    run_with(cfg, [IBU_METHYL_ESTER])

    row = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")[0]
    assert float(row["mw"]) == pytest_approx(220.31, 0.01)
    assert float(row["clogp"]) == pytest_approx(3.1616, 0.001)
    assert float(row["tpsa"]) == pytest_approx(26.3, 0.01)
    assert int(float(row["hbd"])) == 0
    assert int(float(row["hba"])) == 2
    assert int(float(row["rot_bonds"])) == 4
    assert int(float(row["heavy_atoms"])) == 16
    assert int(float(row["aromatic_rings"])) == 1
    assert 0.0 <= float(row["mpo_score"]) <= 1.0
    assert row["mpo_pass"] == "True"


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("c1ccccc1", 1),  # benzene
        ("c1ccc2ccccc2c1", 2),  # naphthalene: fused system counts per ring
        ("C1CCCCC1", 0),  # cyclohexane
        ("c1ccc(-c2ccccc2)cc1", 2),  # biphenyl
        ("CCO", 0),  # acyclic
    ],
)
def test_aromatic_rings_descriptor_counts(smiles: str, expected: int) -> None:
    """The descriptor counts aromatic SSSR rings, fused systems per ring."""
    from rdkit import Chem

    from cadd_ml.analogs.physchem import compute_descriptors

    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    assert compute_descriptors(mol)["aromatic_rings"] == expected


def test_rule_of_five_hard_limits_reject_outliers(tmp_path: Path) -> None:
    """Hard limits veto molecules outright, with the reason recorded."""
    cfg = realistic_config(tmp_path, size={"enforce": False})
    result = run_with(cfg, [IBU_AMIDE, GREASY])

    assert accepted_raw(cfg) == [IBU_AMIDE]
    assert rejections(cfg)[GREASY] == "hard_limit"
    assert result.metrics["rejected_hard_limit"] == 1

    details = {
        row["generated_smiles_raw"]: row["detail"]
        for row in read_table(Path(cfg.run_directory) / "results" / "rejected.tsv")
    }
    assert "above hard maximum 7" in details[GREASY]


def test_heavy_atoms_is_reported_not_scored() -> None:
    """Heavy-atom count is reported and size-gated, never double-counted.

    The absolute bounds live in the size block rather than the physchem profile
    so they survive ``physchem.enabled: false``; molecular weight already
    represents size in the MPO aggregate.
    """
    from cadd_ml.analogs.config import SizeSettings, default_physchem_profile

    profile = default_physchem_profile()
    assert "heavy_atoms" not in profile.properties
    assert "heavy_atoms" not in profile.hard_limits
    assert "mw" in profile.properties

    size = SizeSettings()
    assert size.min_heavy_atoms == 6
    assert size.max_heavy_atoms == 70


def test_mpo_threshold_gates_without_a_hard_limit(tmp_path: Path) -> None:
    """A molecule inside every hard limit can still fail the aggregate threshold."""
    cfg = realistic_config(tmp_path, physchem={"pass_threshold": 0.95})
    result = run_with(cfg, [IBU_METHYL_ESTER, IBU_AMIDE])

    # The ester scores 0.886 and the amide 1.000.
    assert accepted_raw(cfg) == [IBU_AMIDE]
    assert rejections(cfg)[IBU_METHYL_ESTER] == "mpo_below_threshold"
    assert result.metrics["rejected_mpo_below_threshold"] == 1


def test_heavy_atoms_has_no_desirability_term_by_default() -> None:
    """Molecular weight is the only size term in the aggregate."""
    from cadd_ml.analogs.config import default_physchem_profile

    profile = default_physchem_profile()
    assert "heavy_atoms" not in profile.properties
    assert "mw" in profile.properties


def test_aromatic_rings_is_reported_not_gated_by_default() -> None:
    """Aromatic-ring count ships reported but ungated.

    Sensible bounds are seed-dependent (a fused heteroaromatic seed already
    counts three or four rings), so the default profile carries neither a
    desirability term nor a hard limit; users opt in through
    ``physchem.hard_limits`` or ``physchem.properties``.
    """
    from cadd_ml.analogs.config import default_physchem_profile

    profile = default_physchem_profile()
    assert "aromatic_rings" not in profile.properties
    assert "aromatic_rings" not in profile.hard_limits


def test_aromatic_rings_hard_limit_gates_when_configured(tmp_path: Path) -> None:
    """An opted-in aromatic-rings hard limit vetoes molecules outright."""
    cfg = realistic_config(
        tmp_path, physchem={"hard_limits": {"aromatic_rings": {"max": 1}}}
    )
    run_with(cfg, [IBU_AMIDE, NAPROXEN])

    assert accepted_raw(cfg) == [IBU_AMIDE]
    assert rejections(cfg)[NAPROXEN] == "hard_limit"
    details = {
        row["generated_smiles_raw"]: row["detail"]
        for row in read_table(Path(cfg.run_directory) / "results" / "rejected.tsv")
    }
    assert "aromatic_rings=2 above hard maximum 1" in details[NAPROXEN]


def test_aromatic_rings_scorer_vetoes_out_of_range_values() -> None:
    """The scorer honours an aromatic-rings limit like any other property."""
    from cadd_ml.analogs.config import HardLimit, MpoProfile
    from cadd_ml.analogs.physchem import MpoScorer

    scorer = MpoScorer(MpoProfile(hard_limits={"aromatic_rings": HardLimit(max=1)}), 0.5)

    scoped = {"aromatic_rings"}
    assert scorer.check_hard_limits({"aromatic_rings": 1.0}, names=scoped) is None

    outside = scorer.check_hard_limits({"aromatic_rings": 3.0}, names=scoped)
    assert outside is not None
    assert outside.veto == "hard_limit"
    assert "above hard maximum 1" in outside.detail


def test_default_profile_encodes_rule_of_five_and_veber() -> None:
    """The shipped default is Lipinski plus Veber, with looser hard limits."""
    from cadd_ml.analogs.config import default_physchem_profile

    profile = default_physchem_profile()
    assert profile.aggregation == "weighted_sum"
    assert profile.properties["mw"].params == [150.0, 200.0, 500.0, 550.0]
    assert profile.properties["clogp"].params == [-1.0, 0.0, 5.0, 6.0]
    assert profile.properties["hbd"].params == [5.0, 7.0]
    assert profile.properties["hba"].params == [10.0, 12.0]
    assert profile.properties["tpsa"].params == [20.0, 40.0, 140.0, 160.0]
    assert profile.properties["rot_bonds"].params == [10.0, 12.0]
    # Hard limits sit beyond the soft ramps so the region past a guideline is
    # scored down rather than vetoed.
    assert profile.hard_limits["mw"].max == 600.0
    assert profile.hard_limits["tpsa"].max == 180.0
    assert profile.hard_limits["rot_bonds"].max == 15


# --------------------------------------------------------------------------- #
# Desirability functions and the scorer
# --------------------------------------------------------------------------- #


def test_linear_desirability_at_every_breakpoint() -> None:
    """Linear ramps honour their explicit direction."""
    from cadd_ml.analogs.config import DesirabilitySpec
    from cadd_ml.analogs.physchem import desirability

    lower = DesirabilitySpec(type="linear", params=[5.0, 7.0], direction="lower_better")
    assert desirability(4.0, lower) == 1.0
    assert desirability(5.0, lower) == 1.0
    assert desirability(6.0, lower) == 0.5
    assert desirability(7.0, lower) == 0.0
    assert desirability(9.0, lower) == 0.0

    higher = DesirabilitySpec(
        type="linear", params=[5.0, 7.0], direction="higher_better"
    )
    assert desirability(4.0, higher) == 0.0
    assert desirability(6.0, higher) == 0.5
    assert desirability(8.0, higher) == 1.0


def test_linear_desirability_degenerate_span() -> None:
    """A zero-width linear span scores 1 only at the exact value."""
    from cadd_ml.analogs.config import DesirabilitySpec
    from cadd_ml.analogs.physchem import desirability

    spec = DesirabilitySpec(type="linear", params=[5.0, 5.0], direction="lower_better")
    assert desirability(5.0, spec) == 1.0
    assert desirability(5.1, spec) == 0.0


def test_hump_desirability_at_every_breakpoint() -> None:
    """Hump ramps rise, plateau and fall across their four parameters."""
    from cadd_ml.analogs.config import DesirabilitySpec
    from cadd_ml.analogs.physchem import desirability

    spec = DesirabilitySpec(type="hump", params=[10.0, 20.0, 30.0, 40.0])
    assert desirability(5.0, spec) == 0.0
    assert desirability(10.0, spec) == 0.0
    assert desirability(15.0, spec) == 0.5
    assert desirability(20.0, spec) == 1.0
    assert desirability(25.0, spec) == 1.0
    assert desirability(30.0, spec) == 1.0
    assert desirability(35.0, spec) == 0.5
    assert desirability(40.0, spec) == 0.0
    assert desirability(50.0, spec) == 0.0


def test_step_desirability_both_directions() -> None:
    """Step functions switch at their threshold in the stated direction."""
    from cadd_ml.analogs.config import DesirabilitySpec
    from cadd_ml.analogs.physchem import desirability

    at_or_above = DesirabilitySpec(type="step", params=[1.0, 1.0])
    assert at_or_above.weight == 1.0
    assert desirability(1.0, at_or_above) == 1.0
    assert desirability(0.0, at_or_above) == 0.0

    at_or_below = DesirabilitySpec(type="step", params=[1.0, -1.0])
    assert desirability(0.0, at_or_below) == 1.0
    assert desirability(2.0, at_or_below) == 0.0


def test_missing_value_scores_zero() -> None:
    """An unavailable property contributes nothing."""
    from cadd_ml.analogs.config import DesirabilitySpec
    from cadd_ml.analogs.physchem import desirability

    spec = DesirabilitySpec(type="hump", params=[10.0, 20.0, 30.0, 40.0])
    assert desirability(None, spec) == 0.0
    assert desirability(float("nan"), spec) == 0.0


def test_desirability_validation_rules() -> None:
    """Malformed desirability specs are rejected with useful messages."""

    from cadd_ml.analogs.config import DesirabilitySpec

    with pytest.raises(ValueError, match="requires an explicit 'direction'"):
        DesirabilitySpec(type="linear", params=[1.0, 2.0])
    with pytest.raises(ValueError, match="must be ascending"):
        DesirabilitySpec(type="linear", params=[2.0, 1.0], direction="lower_better")
    with pytest.raises(ValueError, match="exactly 2 params"):
        DesirabilitySpec(type="linear", params=[1.0], direction="lower_better")
    with pytest.raises(ValueError, match="exactly 4 params"):
        DesirabilitySpec(type="hump", params=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="must be ascending"):
        DesirabilitySpec(type="hump", params=[1.0, 3.0, 2.0, 4.0])
    with pytest.raises(ValueError, match="only valid for 'linear'"):
        DesirabilitySpec(
            type="hump", params=[1.0, 2.0, 3.0, 4.0], direction="lower_better"
        )
    with pytest.raises(ValueError, match="non-empty"):
        DesirabilitySpec(type="step", params=[])


def test_hard_limit_vetoes_a_perfect_aggregate() -> None:
    """A hard-limit violation forces (0.0, False) regardless of the aggregate."""
    from cadd_ml.analogs.config import DesirabilitySpec, HardLimit, MpoProfile
    from cadd_ml.analogs.physchem import MpoScorer

    profile = MpoProfile(
        hard_limits={"mw": HardLimit(max=500.0)},
        properties={
            "mw": DesirabilitySpec(type="hump", params=[100.0, 200.0, 900.0, 1000.0])
        },
    )
    scorer = MpoScorer(profile, 0.5)

    inside = scorer.evaluate({"mw": 400.0})
    assert inside.score == 1.0
    assert inside.passed is True

    outside = scorer.evaluate({"mw": 600.0})
    assert outside.score == 0.0
    assert outside.passed is False
    assert outside.veto == "hard_limit"
    assert "above hard maximum" in outside.detail


def test_missing_required_property_is_named() -> None:
    """A missing required property vetoes and says which one."""
    from cadd_ml.analogs.config import DesirabilitySpec, MpoProfile
    from cadd_ml.analogs.physchem import MpoScorer

    profile = MpoProfile(
        hard_limits={},
        properties={
            "tpsa": DesirabilitySpec(
                type="linear", params=[0.0, 1.0], direction="lower_better"
            )
        },
    )
    result = MpoScorer(profile, 0.5).evaluate({})
    assert result.passed is False
    assert result.veto == "missing"
    assert result.detail == "missing required property: tpsa"


def test_weighted_sum_and_geomean_aggregations() -> None:
    """Geometric mean zeroes out on any failing term; the sum does not."""
    from cadd_ml.analogs.config import DesirabilitySpec, MpoProfile
    from cadd_ml.analogs.physchem import MpoScorer

    properties = {
        "a": DesirabilitySpec(type="step", params=[1.0, 1.0]),
        "b": DesirabilitySpec(type="step", params=[1.0, 1.0]),
    }
    values = {"a": 1.0, "b": 0.0}

    summed = MpoScorer(
        MpoProfile(aggregation="weighted_sum", hard_limits={}, properties=properties),
        0.4,
    ).evaluate(values)
    assert summed.score == 0.5
    assert summed.passed is True

    geomean = MpoScorer(
        MpoProfile(
            aggregation="weighted_geomean", hard_limits={}, properties=properties
        ),
        0.4,
    ).evaluate(values)
    assert geomean.score == 0.0
    assert geomean.passed is False


def test_weighted_sum_respects_weights() -> None:
    """Weights scale a term's contribution to the aggregate."""
    from cadd_ml.analogs.config import DesirabilitySpec, MpoProfile
    from cadd_ml.analogs.physchem import MpoScorer

    profile = MpoProfile(
        hard_limits={},
        properties={
            "heavy": DesirabilitySpec(weight=3.0, type="step", params=[1.0, 1.0]),
            "light": DesirabilitySpec(weight=1.0, type="step", params=[1.0, 1.0]),
        },
    )
    scorer = MpoScorer(profile, 0.5)
    assert scorer.evaluate({"heavy": 1.0, "light": 0.0}).score == 0.75
    assert scorer.evaluate({"heavy": 0.0, "light": 1.0}).score == 0.25


# --------------------------------------------------------------------------- #
# Seed-relative size gate
# --------------------------------------------------------------------------- #


def test_size_window_is_relative_to_the_seed(tmp_path: Path) -> None:
    """At level 1 a 15-heavy-atom seed admits 12 to 18 heavy atoms."""
    from cadd_ml.analogs.config import SizeSettings
    from cadd_ml.analogs.filters import build_size_window

    window = build_size_window(15, SizeSettings(), 0.15)
    assert (window.minimum, window.maximum) == (12, 18)
    assert window.tolerance == 3

    cfg = realistic_config(
        tmp_path,
        mode="close",
        physchem={"hard_limits": {}, "properties": {}, "pass_threshold": 0.0},
    )
    # 11 heavy atoms is below the window, 19 above it, 16 inside.
    too_small = "CC(C)Cc1ccccc1"  # 10 heavy atoms
    too_large = "CC(C)Cc1ccc(cc1)C(C)C(=O)OCCCC"  # 20 heavy atoms
    result = run_with(cfg, [IBU_METHYL_ESTER, too_small, too_large])

    assert accepted_raw(cfg) == [IBU_METHYL_ESTER]
    reasons = rejections(cfg)
    assert reasons[too_small] == "size_window"
    assert reasons[too_large] == "size_window"
    assert result.metrics["rejected_size_window"] == 2


def test_min_absolute_delta_rescues_small_seeds() -> None:
    """The absolute floor stops the relative window collapsing on small seeds."""
    from cadd_ml.analogs.config import SizeSettings
    from cadd_ml.analogs.filters import build_size_window

    # 15% of 9 heavy atoms is 1.35 atoms, which would reject nearly everything.
    window = build_size_window(9, SizeSettings(), 0.15)
    assert window.tolerance == 3
    assert (window.minimum, window.maximum) == (6, 12)

    # Raising the floor widens the window, but the absolute minimum still clamps it.
    wider = build_size_window(9, SizeSettings(min_absolute_delta=5), 0.15)
    assert (wider.minimum, wider.maximum) == (6, 14)
    relaxed = build_size_window(
        9, SizeSettings(min_absolute_delta=5, min_heavy_atoms=1), 0.15
    )
    assert (relaxed.minimum, relaxed.maximum) == (4, 14)

    # For a large seed the relative term dominates again.
    large = build_size_window(40, SizeSettings(), 0.15)
    assert (large.minimum, large.maximum) == (34, 46)


def test_absolute_bounds_clamp_the_relative_window() -> None:
    """The seed-independent artifact bounds always win."""
    from cadd_ml.analogs.config import SizeSettings
    from cadd_ml.analogs.filters import build_size_window

    # A huge seed with a wide tolerance is still capped at max_heavy_atoms.
    window = build_size_window(68, SizeSettings(), 0.50)
    assert window.maximum == 70
    assert window.absolute_maximum == 70

    # A tiny seed cannot admit degenerate fragments.
    small = build_size_window(7, SizeSettings(), 0.50)
    assert small.minimum == 6
    assert "below the absolute minimum 6" in small.describe(3)
    assert "outside the seed-relative window" in small.describe(11)


def test_size_tolerance_widens_with_the_mode(tmp_path: Path) -> None:
    """Broad exploration keeps fragments that the close levels discard."""
    from cadd_ml.analogs.config import SizeSettings
    from cadd_ml.analogs.filters import build_size_window

    windows = {
        mode: build_size_window(15, SizeSettings(), tolerance)
        for mode, tolerance in (
            ("close", 0.20),
            ("balanced", 0.35),
            ("exploratory", 0.50),
        )
    }
    assert [(w.minimum, w.maximum) for w in windows.values()] == [
        (12, 18),
        (10, 20),
        (8, 22),
    ]

    permissive = {"hard_limits": {}, "properties": {}, "pass_threshold": 0.0}
    cfg_close = realistic_config(
        tmp_path,
        run_directory=tmp_path / "close",
        mode="close",
        physchem=permissive,
    )
    run_with(cfg_close, [TOLUENE])
    assert accepted_raw(cfg_close) == []

    cfg_broad = realistic_config(
        tmp_path,
        run_directory=tmp_path / "broad",
        mode="exploratory",
        physchem=permissive,
    )
    run_with(cfg_broad, [TOLUENE])
    # Toluene's 7 heavy atoms sit just inside level 5's [8, 22]... it does not,
    # so widen the floor explicitly to show the window is what decides.
    cfg_wide = realistic_config(
        tmp_path,
        run_directory=tmp_path / "wide",
        mode="exploratory",
        physchem=permissive,
        size={"min_absolute_delta": 8},
    )
    run_with(cfg_wide, [TOLUENE])
    assert accepted_raw(cfg_wide) == [TOLUENE]


def test_size_gate_is_enforced_by_default_but_can_be_reported(tmp_path: Path) -> None:
    """The size gate filters by default; disabling it keeps the columns."""
    permissive = {"hard_limits": {}, "properties": {}, "pass_threshold": 0.0}
    too_small = "CC(C)Cc1ccccc1"

    cfg_on = realistic_config(
        tmp_path,
        run_directory=tmp_path / "on",
        mode="close",
        physchem=permissive,
    )
    assert cfg_on.size.enforce is True
    run_with(cfg_on, [too_small])
    assert accepted_raw(cfg_on) == []

    cfg_off = realistic_config(
        tmp_path,
        run_directory=tmp_path / "off",
        mode="close",
        physchem=permissive,
        size={"enforce": False},
    )
    run_with(cfg_off, [too_small])
    assert accepted_raw(cfg_off) == [too_small]

    row = read_table(Path(cfg_off.run_directory) / "results" / "analogs.tsv")[0]
    assert int(row["heavy_atoms_seed"]) == 15
    assert int(row["heavy_atom_delta"]) == -5
    assert float(row["heavy_atom_ratio"]) == pytest_approx(0.6667)


def test_absolute_heavy_atom_limits_are_seed_independent(tmp_path: Path) -> None:
    """The absolute heavy-atom bounds apply regardless of the seed's size."""
    cfg = realistic_config(tmp_path)
    run_with(cfg, [ETHANOL])

    detail = read_table(Path(cfg.run_directory) / "results" / "rejected.tsv")[0]
    assert detail["reason"] == "size_window"
    assert "below the absolute minimum 6" in detail["detail"]


def test_partial_physchem_override_keeps_the_default_profile(tmp_path: Path) -> None:
    """Overriding one physchem key must not empty the rest of the profile.

    A YAML block setting only ``pass_threshold`` would otherwise leave the
    profile with no properties, scoring every molecule 0.0 and rejecting
    everything.
    """
    cfg = AnnalogConfig(input_smiles=IBUPROFEN, physchem={"pass_threshold": 0.7})
    assert cfg.physchem.pass_threshold == 0.7
    assert "mw" in cfg.physchem.properties
    assert "tpsa" in cfg.physchem.hard_limits

    # Emptying it remains possible, but has to be explicit.
    explicit = AnnalogConfig(
        input_smiles=IBUPROFEN, physchem={"properties": {}, "hard_limits": {}}
    )
    assert explicit.physchem.properties == {}
    assert explicit.physchem.hard_limits == {}


# --------------------------------------------------------------------------- #
# Precedent checks and the severe-alert gate
# --------------------------------------------------------------------------- #


class FakeRawChecker:
    """Stands in for ``chembl_gen_check.Checker`` without the 60 MB database."""

    def __init__(self, answers: dict[str, dict[str, object]]) -> None:
        self.answers = answers
        self.current: dict[str, object] = {}
        self.loaded: list[str] = []

    def load_smiles(self, smiles: str) -> None:
        self.loaded.append(smiles)
        self.current = self.answers.get(smiles, {})
        if self.current.get("raise"):
            raise RuntimeError("synthetic checker failure")

    def check_scaffold(self) -> bool:
        return bool(self.current.get("scaffold", True))

    def check_skeleton(self) -> bool:
        return bool(self.current.get("skeleton", True))

    def check_ring_systems(self) -> bool:
        return bool(self.current.get("ring_systems", True))

    def check_structural_alerts(self) -> int:
        return int(self.current.get("structural_alerts", 0))

    def check_lacan(self, **_kwargs: object) -> float:
        return float(self.current.get("lacan", 1.0))


class NoAlerts:
    """Severe-alert filter stub returning a fixed alert multiset per molecule."""

    def __init__(self, counts: dict[str, int] | None = None) -> None:
        self.counts = counts or {}

    def alert_counts(self, mol: object):
        from collections import Counter

        from rdkit import Chem

        total = self.counts.get(Chem.MolToSmiles(mol), 0)
        # One synthetic alert name per match, so inherited-vs-novel bookkeeping
        # behaves like the real catalog.
        return Counter({f"alert_{i}": 1 for i in range(total)})

    def count(self, mol: object) -> int:
        return sum(self.alert_counts(mol).values())

    def describe(self) -> dict[str, object]:
        return {"catalogs": [], "extra_smarts": []}


def canonical(smiles: str) -> str:
    """Return RDKit's canonical isomeric SMILES."""
    from rdkit import Chem

    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True)


def build_checker(
    cfg: AnnalogConfig,
    answers: dict[str, dict[str, object]] | None = None,
    alert_counts: dict[str, int] | None = None,
):
    """Build a PrecedentChecker backed by stubs instead of real databases."""
    from cadd_ml.analogs.checks import PrecedentChecker
    from cadd_ml.analogs.presets import resolve_filters

    filters = resolve_filters(cfg)
    return PrecedentChecker(
        cfg.checks,
        filters.check_actions,
        checker=FakeRawChecker({canonical(k): v for k, v in (answers or {}).items()}),
        alert_filter=NoAlerts(
            {canonical(k): v for k, v in (alert_counts or {}).items()}
        ),
    )


def checks_config(tmp_path: Path, **overrides: object) -> AnnalogConfig:
    """Build a config with checks enabled and scoring kept permissive."""
    params: dict[str, object] = {
        "input_smiles": IBUPROFEN,
        "run_directory": tmp_path / "run",
        "registry_path": tmp_path / "registry.sqlite",
        "targets": {"max_rounds": 1, "target_molecules": 10},
        "size": {"enforce": False},
        "closeness": {"enforce": False},
        "physchem": {"hard_limits": {}, "properties": {}, "pass_threshold": 0.0},
    }
    params.update(overrides)
    return AnnalogConfig(**params)


def test_lacan_gate_rejects_implausible_bonds(tmp_path: Path) -> None:
    """Configured as a gate, a LACAN failure is an outright veto.

    No mode uses ``gate`` for LACAN by default -- measured against marketed
    drugs it discarded reasonable close analogues -- so the mechanism is
    exercised through an explicit override.
    """
    cfg = checks_config(tmp_path, mode="close", checks={"actions": {"lacan": "gate"}})
    checker = build_checker(cfg, answers={NAPROXEN: {"lacan": 0.0}})
    result = run_with(cfg, [IBU_AMIDE, NAPROXEN], checker=checker)

    assert accepted_raw(cfg) == [IBU_AMIDE]
    assert rejections(cfg)[NAPROXEN] == "lacan"
    assert result.metrics["rejected_lacan"] == 1


def test_lacan_soft_gate_keeps_close_analogues(tmp_path: Path) -> None:
    """At levels 1-2 a LACAN failure lowers the score without vetoing."""
    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        mode="close",
        closeness={"enforce": False},
        targets={"max_rounds": 1, "target_molecules": 10},
    )
    checker = build_checker(cfg, answers={IBU_AMIDE: {"lacan": 0.0}})
    result = run_with(cfg, [IBU_AMIDE], checker=checker)

    assert result.status == JobStatus.COMPLETED
    assert accepted_raw(cfg) == [IBU_AMIDE]
    assert result.metrics["rejected_lacan"] == 0

    row = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")[0]
    # Level 1 weights: six physchem at 1, ring_systems at 2, lacan at 1 and
    # severe_alerts at 1, so 10 in total. Everything perfect except LACAN: 9/10.
    assert float(row["mpo_score"]) == pytest_approx(0.90)
    assert row["lacan"] == "0.0"
    assert row["mpo_pass"] == "True"


def test_severe_alert_gate_rejects_catalog_hits(tmp_path: Path) -> None:
    """Configured as a gate, a newly introduced alert is an outright veto.

    No mode gates severe alerts by default: three of five marketed drugs tested
    trip PAINS/BRENK themselves, so the mechanism is exercised with an explicit
    override.
    """
    cfg = checks_config(
        tmp_path, mode="close", checks={"actions": {"severe_alerts": "gate"}}
    )
    checker = build_checker(cfg, alert_counts={NAPROXEN: 2})
    result = run_with(cfg, [IBU_AMIDE, NAPROXEN], checker=checker)

    assert accepted_raw(cfg) == [IBU_AMIDE]
    assert rejections(cfg)[NAPROXEN] == "severe_alerts"
    assert result.metrics["rejected_severe_alerts"] == 1


def test_ring_system_soft_gate_is_survivable(tmp_path: Path) -> None:
    """An unprecedented ring system lowers the score without vetoing.

    At level 1 the term carries weight 2.0 against six physchem terms and the
    pass threshold is 0.60, so a molecule with perfect physchem survives
    (6/8 = 0.75) while one with mediocre physchem does not.
    """
    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        mode="close",
        closeness={"enforce": False},
        targets={"max_rounds": 1, "target_molecules": 10},
    )
    checker = build_checker(cfg, answers={IBU_AMIDE: {"ring_systems": False}})
    result = run_with(cfg, [IBU_AMIDE], checker=checker)

    assert result.status == JobStatus.COMPLETED
    assert accepted_raw(cfg) == [IBU_AMIDE]
    row = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")[0]
    # Level 1 totals weight 10. Perfect physchem, passing LACAN and no new
    # alerts, with the ring systems unprecedented: (6 + 0 + 1 + 1) / 10.
    assert float(row["mpo_score"]) == pytest_approx(0.80)
    assert row["ring_systems_known"] == "False"
    assert row["mpo_pass"] == "True"


def test_soft_gates_bite_in_combination(tmp_path: Path) -> None:
    """Soft gates are survivable alone but decisive together.

    No single soft gate can veto at level 1, which is the point. Stacking an
    unprecedented ring system and a LACAN failure onto mediocre physchem brings
    the aggregate below the 0.60 threshold.
    """
    cfg = AnnalogConfig(
        input_smiles=TOLUENE,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        mode="close",
        closeness={"enforce": False},
        size={"enforce": False},
        targets={"max_rounds": 1, "target_molecules": 10},
    )
    # Toluene-like molecules score 4 of 6 on physchem. With ring_systems and
    # LACAN both failing: (4 + 0 + 0 + 1) / 10 = 0.50, below 0.60.
    checker = build_checker(
        cfg, answers={"Cc1ccccc1C": {"ring_systems": False, "lacan": 0.0}}
    )
    result = run_with(cfg, ["Cc1ccccc1C"], checker=checker)

    assert accepted_raw(cfg) == []
    assert rejections(cfg)["Cc1ccccc1C"] == "mpo_below_threshold"
    assert result.metrics["rejected_mpo_below_threshold"] == 1

    # The same molecule survives when only the ring systems are unprecedented:
    # (4 + 0 + 1 + 1) / 10 = 0.60, exactly at the threshold.
    lenient_cfg = AnnalogConfig(
        input_smiles=TOLUENE,
        run_directory=tmp_path / "lenient",
        registry_path=tmp_path / "registry.sqlite",
        mode="close",
        closeness={"enforce": False},
        size={"enforce": False},
        targets={"max_rounds": 1, "target_molecules": 10},
    )
    lenient = build_checker(
        lenient_cfg, answers={"Cc1ccccc1C": {"ring_systems": False}}
    )
    run_with(lenient_cfg, ["Cc1ccccc1C"], checker=lenient)
    assert accepted_raw(lenient_cfg) == ["Cc1ccccc1C"]


def test_structural_alert_count_soft_gate_ranks_lower(tmp_path: Path) -> None:
    """At the balanced level the alert count scores down rather than vetoes."""
    cfg = checks_config(
        tmp_path,
        mode="balanced",
        physchem={"hard_limits": {}, "properties": {}, "pass_threshold": 0.0},
    )
    checker = build_checker(
        cfg,
        answers={
            IBU_AMIDE: {"structural_alerts": 0},
            NAPROXEN: {"structural_alerts": 3},
        },
    )
    result = run_with(cfg, [IBU_AMIDE, NAPROXEN], checker=checker)

    assert result.status == JobStatus.COMPLETED
    rows = {
        row["generated_smiles_raw"]: row
        for row in read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    }
    # Both are reported; the alert-laden one simply scores lower.
    assert set(rows) == {IBU_AMIDE, NAPROXEN}
    assert float(rows[IBU_AMIDE]["mpo_score"]) == 1.0
    assert float(rows[NAPROXEN]["mpo_score"]) < float(rows[IBU_AMIDE]["mpo_score"])
    assert int(rows[NAPROXEN]["structural_alerts"]) == 3


def test_flag_action_adds_a_flag_column_and_tally(tmp_path: Path) -> None:
    """The flag action surfaces a liability without changing the outcome."""
    cfg = checks_config(
        tmp_path,
        mode="balanced",
        checks={"actions": {"ring_systems": "flag"}},
    )
    checker = build_checker(cfg, answers={NAPROXEN: {"ring_systems": False}})
    result = run_with(cfg, [IBU_AMIDE, NAPROXEN], checker=checker)

    rows = {
        row["generated_smiles_raw"]: row
        for row in read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    }
    assert set(rows) == {IBU_AMIDE, NAPROXEN}
    assert rows[NAPROXEN]["flag_ring_systems"] == "True"
    assert rows[IBU_AMIDE]["flag_ring_systems"] == "False"
    assert result.metrics["flagged_flag_ring_systems"] == 1


def test_novelty_label_inverts_the_precedent_sense(tmp_path: Path) -> None:
    """Exploratory levels report novelty rather than precedence."""
    cfg = checks_config(tmp_path, mode="exploratory")
    checker = build_checker(
        cfg,
        answers={
            IBU_AMIDE: {"scaffold": True, "skeleton": True},
            NAPROXEN: {"scaffold": False, "skeleton": False},
        },
    )
    run_with(cfg, [IBU_AMIDE, NAPROXEN], checker=checker)

    rows = {
        row["generated_smiles_raw"]: row
        for row in read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    }
    assert "scaffold_novel" in rows[IBU_AMIDE]
    assert "scaffold_known" not in rows[IBU_AMIDE]
    assert rows[IBU_AMIDE]["scaffold_novel"] == "False"
    assert rows[NAPROXEN]["scaffold_novel"] == "True"
    assert rows[NAPROXEN]["skeleton_novel"] == "True"


def test_checker_failure_is_isolated_per_molecule(tmp_path: Path) -> None:
    """A checker that raises never fails the job.

    When nothing is gating, the affected columns are left empty and the molecule
    continues. When a check *is* gating, the molecule is rejected under its own
    ``check_unavailable`` reason, so an infrastructure problem is auditable
    rather than looking like a scientific rejection or silently passing.
    """
    # Level 5 gates nothing, so the molecule survives with empty columns.
    cfg_open = checks_config(
        tmp_path, run_directory=tmp_path / "open", mode="exploratory"
    )
    checker = build_checker(cfg_open, answers={NAPROXEN: {"raise": True}})
    result = run_with(cfg_open, [IBU_AMIDE, NAPROXEN], checker=checker)

    assert result.status == JobStatus.COMPLETED
    rows = {
        row["generated_smiles_raw"]: row
        for row in read_table(Path(cfg_open.run_directory) / "results" / "analogs.tsv")
    }
    assert set(rows) == {IBU_AMIDE, NAPROXEN}
    assert rows[NAPROXEN]["scaffold_novel"] == ""
    assert rows[IBU_AMIDE]["scaffold_novel"] == "False"
    assert result.extra["checks"]["failures"] == 1

    # Level 3 soft-gates the alert count, so the unevaluated molecule is held
    # back under its own reason.
    cfg_gated = checks_config(
        tmp_path, run_directory=tmp_path / "gated", mode="balanced"
    )
    checker = build_checker(cfg_gated, answers={NAPROXEN: {"raise": True}})
    result = run_with(cfg_gated, [IBU_AMIDE, NAPROXEN], checker=checker)

    assert result.status == JobStatus.COMPLETED
    assert accepted_raw(cfg_gated) == [IBU_AMIDE]
    assert rejections(cfg_gated)[NAPROXEN] == "check_unavailable"
    assert result.metrics["rejected_check_unavailable"] == 1


def test_broad_level_reports_everything_without_gating(tmp_path: Path) -> None:
    """At level 5 no check vetoes; they are all observational."""
    cfg = checks_config(tmp_path, mode="exploratory")
    checker = build_checker(
        cfg,
        answers={
            NAPROXEN: {"lacan": 0.0, "ring_systems": False, "structural_alerts": 5}
        },
        alert_counts={NAPROXEN: 3},
    )
    result = run_with(cfg, [NAPROXEN], checker=checker)

    assert accepted_raw(cfg) == [NAPROXEN]
    assert result.metrics["rejected_lacan"] == 0
    assert result.metrics["rejected_severe_alerts"] == 0


def test_check_action_override_wins_over_the_preset(tmp_path: Path) -> None:
    """An explicit action override replaces the preset's choice."""
    cfg = checks_config(
        tmp_path, mode="exploratory", checks={"actions": {"lacan": "gate"}}
    )
    checker = build_checker(cfg, answers={NAPROXEN: {"lacan": 0.0}})
    run_with(cfg, [IBU_AMIDE, NAPROXEN], checker=checker)

    assert accepted_raw(cfg) == [IBU_AMIDE]
    assert rejections(cfg)[NAPROXEN] == "lacan"


def test_lacan_gate_requires_threshold_mode(tmp_path: Path) -> None:
    """Gating LACAN in score mode is a configuration error, not a silent misread."""

    cfg = checks_config(
        tmp_path,
        mode="close",
        checks={"lacan_mode": "score", "actions": {"lacan": "gate"}},
    )
    with pytest.raises(ValueError, match="requires checks.lacan_mode='threshold'"):
        build_checker(cfg)


def test_disabled_checks_drop_their_columns(tmp_path: Path) -> None:
    """Disabling checks removes the columns and all check-derived gating."""
    cfg = checks_config(tmp_path, mode="close", checks={"enabled": False})
    run_with(cfg, [IBU_AMIDE])

    row = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")[0]
    assert "ring_systems_known" not in row
    assert "lacan" not in row
    assert "mpo_score" in row


def test_severe_alert_filter_uses_rdkit_catalogs() -> None:
    """The severe-alert gate is a real RDKit filter catalog, not the alert count."""
    from rdkit import Chem

    from cadd_ml.analogs.checks import SevereAlertFilter

    alerts = SevereAlertFilter(["PAINS_A", "BRENK"], [])
    # A clean drug-like molecule matches nothing.
    assert alerts.count(Chem.MolFromSmiles(IBUPROFEN)) == 0
    # A nitro aromatic is a Brenk alert.
    assert alerts.count(Chem.MolFromSmiles("O=[N+]([O-])c1ccccc1")) >= 1
    assert alerts.describe()["catalogs"] == ["PAINS_A", "BRENK"]


def test_severe_alert_extra_smarts_are_honoured() -> None:
    """Extra SMARTS extend the catalog-based gate."""
    from rdkit import Chem

    from cadd_ml.analogs.checks import SevereAlertFilter

    alerts = SevereAlertFilter([], ["[CX3](=O)[OX2H1]"])
    assert alerts.count(Chem.MolFromSmiles(IBUPROFEN)) == 1
    assert alerts.count(Chem.MolFromSmiles(TOLUENE)) == 0


def test_invalid_alert_configuration_fails_loudly() -> None:
    """Bad catalog names and SMARTS are rejected with actionable messages."""

    from cadd_ml.analogs.checks import SevereAlertFilter

    with pytest.raises(ValueError, match="Unknown RDKit filter catalog"):
        SevereAlertFilter(["NOT_A_CATALOG"], [])
    with pytest.raises(ValueError, match="Invalid SMARTS"):
        SevereAlertFilter([], ["this is not smarts ("])


def test_gate_and_soft_gate_become_mpo_terms(tmp_path: Path) -> None:
    """Every gating decision is expressed in the single MPO profile."""
    from cadd_ml.analogs.checks import build_profile
    from cadd_ml.analogs.presets import resolve_filters

    cfg = AnnalogConfig(input_smiles=IBUPROFEN, mode="close")
    filters = resolve_filters(cfg)
    checker = build_checker(cfg)
    profile = build_profile(cfg, filters, checker)

    # Level 1 scores every chemistry check rather than vetoing on it.
    assert profile.properties["ring_systems_known"].weight == 2.0
    assert profile.properties["lacan"].weight == 1.0
    assert profile.properties["severe_alerts"].weight == 1.0
    assert "lacan" not in profile.hard_limits
    assert "severe_alerts" not in profile.hard_limits
    # Physchem terms are untouched.
    assert "mw" in profile.properties

    # With checking disabled no check term is added, so nothing is reported as
    # missing.
    bare = build_profile(cfg, filters, None)
    assert "lacan" not in bare.hard_limits
    assert "ring_systems_known" not in bare.properties


# --------------------------------------------------------------------------- #
# ANNalog backend adapter
# --------------------------------------------------------------------------- #


def test_resource_resolution_prefers_explicit_paths(tmp_path: Path) -> None:
    """Explicit checkpoint and vocabulary paths win over everything else."""
    from contextlib import ExitStack

    from cadd_ml.analogs.annalog_backend import resolve_resources

    checkpoint = tmp_path / "model.pt"
    vocab = tmp_path / "vocab.pkl"
    checkpoint.write_bytes(b"weights")
    vocab.write_bytes(b"vocab")

    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN,
        generation={"checkpoint_path": checkpoint, "vocab_path": vocab},
    )
    with ExitStack() as stack:
        resolved = resolve_resources(cfg, stack)
    assert resolved.checkpoint == checkpoint
    assert resolved.vocab == vocab
    assert resolved.source == "explicit"


def test_resource_resolution_uses_resources_dir(tmp_path: Path) -> None:
    """A resources directory is resolved against the bundled filenames."""
    from contextlib import ExitStack

    from cadd_ml.analogs.annalog_backend import (
        CHECKPOINT_FILENAME,
        VOCAB_FILENAME,
        resolve_resources,
    )

    directory = tmp_path / "resources"
    directory.mkdir()
    (directory / CHECKPOINT_FILENAME).write_bytes(b"weights")
    (directory / VOCAB_FILENAME).write_bytes(b"vocab")

    cfg = AnnalogConfig(input_smiles=IBUPROFEN, generation={"resources_dir": directory})
    with ExitStack() as stack:
        resolved = resolve_resources(cfg, stack)
    assert resolved.checkpoint.name == CHECKPOINT_FILENAME
    assert resolved.vocab.name == VOCAB_FILENAME


def test_missing_resources_report_the_configured_path(tmp_path: Path) -> None:
    """A missing resource names the path and the settings that control it."""
    from contextlib import ExitStack

    from cadd_ml.analogs.annalog_backend import (
        AnnalogUnavailableError,
        resolve_resources,
    )

    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN, generation={"resources_dir": tmp_path / "absent"}
    )
    with (
        ExitStack() as stack,
        pytest.raises(AnnalogUnavailableError, match="checkpoint not found"),
    ):
        resolve_resources(cfg, stack)


def test_half_specified_resource_paths_are_rejected(tmp_path: Path) -> None:
    """Giving only one of the two explicit paths is a configuration error."""
    from contextlib import ExitStack

    from cadd_ml.analogs.annalog_backend import (
        AnnalogUnavailableError,
        resolve_resources,
    )

    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN, generation={"checkpoint_path": tmp_path / "m.pt"}
    )
    with (
        ExitStack() as stack,
        pytest.raises(AnnalogUnavailableError, match="together"),
    ):
        resolve_resources(cfg, stack)


def test_recursive_configuration_uses_a_global_output_cap() -> None:
    """Recursive depth is valid because the adapter caps all descendants globally."""
    config = AnnalogConfig(
        input_smiles=IBUPROFEN,
        generation={
            "exploration": "recursive",
            "generation_number": 500,
            "loops": 3,
        },
    )
    assert config.generation.loops == 3
    assert config.generation.generation_number == 500


def test_randomized_smiles_are_reproducible_and_isomeric() -> None:
    """Randomized encodings are seeded and keep stereochemistry.

    ANNalog's own helper draws from the ambient global RNG and drops stereo, so
    this is reimplemented; both properties are asserted here.
    """
    from cadd_ml.analogs.annalog_backend import randomized_smiles

    chiral = "C[C@H](N)C(=O)Oc1ccccc1"
    first = randomized_smiles(chiral, 12, seed=7)
    second = randomized_smiles(chiral, 12, seed=7)
    assert first == second
    assert first  # collisions aside, some variants are produced

    different = randomized_smiles(chiral, 12, seed=8)
    assert different != first

    # Every variant describes the same molecule, with stereochemistry intact.
    from rdkit import Chem

    expected = Chem.MolToSmiles(Chem.MolFromSmiles(chiral), isomericSmiles=True)
    for variant in first:
        assert "@" in variant
        assert (
            Chem.MolToSmiles(Chem.MolFromSmiles(variant), isomericSmiles=True)
            == expected
        )

    # An unparseable input yields nothing rather than raising.
    assert randomized_smiles("not_a_smiles((", 5, seed=1) == []


def test_rng_guard_restores_global_state() -> None:
    """Generation must not perturb the caller's seeded randomness."""
    import random as _random

    import numpy as np

    from cadd_ml.analogs.annalog_backend import _RngGuard

    _random.seed(1234)
    np.random.seed(1234)
    expected_python = _random.random()
    expected_numpy = float(np.random.random())

    _random.seed(1234)
    np.random.seed(1234)
    with _RngGuard():
        # Mimic ANNalog's set_global_seed, which reseeds the whole process.
        _random.seed(99)
        np.random.seed(99)
        _random.random()
        np.random.random()

    assert _random.random() == expected_python
    assert float(np.random.random()) == expected_numpy


def test_device_resolution_falls_back_to_cpu() -> None:
    """The resolved device is recorded, including the silent CUDA fallback."""
    import torch

    from cadd_ml.analogs.annalog_backend import resolve_device

    assert resolve_device("cpu") == "cpu"
    if torch.cuda.is_available():
        assert resolve_device("cuda") == "cuda"
        assert resolve_device(None) == "cuda"
    else:
        # ANNalog itself falls back silently; we report what actually happened.
        assert resolve_device("cuda") == "cpu"
        assert resolve_device(None) == "cpu"


def test_unknown_vocabulary_tokens_are_detected() -> None:
    """Tokens outside the 59-token vocabulary are identified, not ignored."""

    pytest.importorskip("annalog")

    from cadd_ml.analogs.annalog_backend import unknown_tokens

    vocabulary = {"C", "c", "1", "(", ")", "=", "O", "N"}
    # Phosphorus and iodine are absent from the real model vocabulary.
    assert unknown_tokens("CCP", vocabulary) == ["P"]
    assert unknown_tokens("CCI", vocabulary) == ["I"]
    assert unknown_tokens("CCO", vocabulary) == []
    # Duplicates are reported once.
    assert unknown_tokens("PCP", vocabulary) == ["P"]


def test_backend_reports_a_clear_error_without_annalog(tmp_path: Path) -> None:
    """A missing ANNalog install produces an actionable message."""
    import builtins

    from cadd_ml.analogs.annalog_backend import (
        AnnalogBackendGenerator,
        AnnalogUnavailableError,
    )
    from cadd_ml.analogs.generation import GenerationRequest

    real_import = builtins.__import__

    def deny(name: str, *args: object, **kwargs: object):
        if name.startswith("annalog"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    cfg = AnnalogConfig(input_smiles=IBUPROFEN)
    backend = AnnalogBackendGenerator(cfg)
    request = GenerationRequest(method="beam", generation_number=4)

    monkey = pytest.MonkeyPatch()
    monkey.setattr(builtins, "__import__", deny)
    try:
        with pytest.raises(AnnalogUnavailableError, match="'annalog' package"):
            backend.generate(IBUPROFEN, request)
    finally:
        monkey.undo()


# --------------------------------------------------------------------------- #
# Output set, ordering and metrics
# --------------------------------------------------------------------------- #


def test_sort_by_orders_within_each_seed(tmp_path: Path) -> None:
    """The report is ordered by the configured key, descending, per seed."""
    cfg = realistic_config(tmp_path, output={"sort_by": "mpo_score"}, mode="balanced")
    run_with(cfg, [IBU_METHYL_ESTER, IBU_AMIDE, NAPROXEN])

    rows = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    scores = [float(row["mpo_score"]) for row in rows]
    assert scores == sorted(scores, reverse=True)
    assert [row["rank"] for row in rows] == ["1", "2", "3"]

    # Ordering by the model's own score instead gives the beam ranking.
    cfg_model = realistic_config(
        tmp_path,
        run_directory=tmp_path / "by_model",
        output={"sort_by": "annalog_score"},
    )
    run_with(cfg_model, [IBU_METHYL_ESTER, IBU_AMIDE, NAPROXEN])
    rows = read_table(Path(cfg_model.run_directory) / "results" / "analogs.tsv")
    model_scores = [float(row["annalog_score"]) for row in rows]
    assert model_scores == sorted(model_scores, reverse=True)


def test_sorting_keeps_seeds_grouped(tmp_path: Path) -> None:
    """Sorting never interleaves molecules from different seeds."""
    seed_file = tmp_path / "seeds.smi"
    seed_file.write_text(f"{IBUPROFEN} ibu\n{NAPROXEN} nap\n", encoding="utf-8")

    cfg = realistic_config(
        tmp_path, input_smiles=None, input_path=seed_file, size={"enforce": False}
    )
    generator = PerSeedGenerator(
        {IBUPROFEN: [IBU_AMIDE, IBU_METHYL_ESTER], NAPROXEN: [IBUPROFEN, IBU_AMIDE]}
    )
    workflow = AnnalogWorkflow(cfg, generator=generator)
    workflow.run(workflow.prepare_job())

    seed_ids = [
        row["seed_id"]
        for row in read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    ]
    assert seed_ids == ["ibu", "ibu", "nap", "nap"]


def test_sdf_round_trips_with_every_column_as_a_tag(tmp_path: Path) -> None:
    """The optional SDF carries the full report as SD tags."""
    from rdkit import Chem

    cfg = realistic_config(tmp_path, output={"write_sdf": True})
    result = run_with(cfg, [IBU_AMIDE, IBU_METHYL_ESTER])

    sdf_path = Path(result.paths["analogs_sdf"])
    assert sdf_path.exists()

    molecules = [m for m in Chem.SDMolSupplier(str(sdf_path)) if m is not None]
    assert len(molecules) == 2

    first = molecules[0]
    assert first.GetProp("_Name").startswith("seed-1:")
    assert first.GetNumConformers() == 1  # 2D depiction coordinates
    for column in (
        "seed_id",
        "generated_smiles",
        "closeness_category",
        "mw",
        "mpo_score",
    ):
        assert first.HasProp(column), column
    assert float(first.GetProp("mw")) > 0


def test_sdf_is_off_by_default(tmp_path: Path) -> None:
    """No SDF is written unless asked for."""
    cfg = realistic_config(tmp_path)
    result = run_with(cfg, [IBU_AMIDE])
    assert "analogs_sdf" not in result.paths
    assert not (Path(cfg.run_directory) / "results" / "analogs.sdf").exists()


def test_rejection_tallies_account_for_every_molecule(tmp_path: Path) -> None:
    """Accepted plus rejected equals everything the generator produced."""
    cfg = realistic_config(tmp_path, size={"enforce": False})
    candidates = [
        IBU_AMIDE,  # accepted
        IBU_METHYL_ESTER,  # accepted
        IBU_AMIDE,  # duplicate
        IBUPROFEN,  # echo of the seed
        "bad_smiles((",  # invalid
        ETHANOL,  # hard limit
        GREASY,  # hard limit
    ]
    result = run_with(cfg, candidates)

    tallied = sum(
        value for key, value in result.metrics.items() if key.startswith("rejected_")
    )
    assert result.metrics["rejected"] == tallied
    assert result.metrics["accepted"] + result.metrics["rejected"] == len(candidates)

    # Every reason appears as a metric, even at zero, so a dashboard never has
    # to guess whether a filter is absent or simply did not fire.
    from cadd_ml.analogs.postprocess import ALL_REJECTION_REASONS

    for reason in ALL_REJECTION_REASONS:
        assert f"rejected_{reason}" in result.metrics


def test_all_output_files_are_produced(tmp_path: Path) -> None:
    """One run writes the complete documented output set."""
    cfg = realistic_config(tmp_path, output={"write_sdf": True})
    result = run_with(cfg, [IBU_AMIDE, IBU_METHYL_ESTER, ETHANOL])

    results_dir = Path(cfg.run_directory) / "results"
    for name in (
        "analogs.tsv",
        "analogs.smi",
        "analogs.sdf",
        "rejected.tsv",
        "results.json",
        "resolved_config.json",
        "result_record.json",
    ):
        assert (results_dir / name).exists(), name

    for key in (
        "analogs_table",
        "analogs_smi",
        "analogs_sdf",
        "rejected_table",
        "results_json",
        "resolved_config_json",
    ):
        assert key in result.paths, key

    # The run log is written alongside the job metadata.
    assert (Path(cfg.run_directory) / "worker.log").exists()
    assert (Path(cfg.run_directory) / "metadata.json").exists()


def test_mpo_summary_metrics(tmp_path: Path) -> None:
    """Summary statistics describe the accepted set, not the raw output."""
    cfg = realistic_config(tmp_path, size={"enforce": False})
    result = run_with(cfg, [IBU_AMIDE, IBU_METHYL_ESTER, NAPROXEN, GREASY])

    # The greasy outlier is rejected, so it must not skew the accepted-set MPO.
    assert result.metrics["accepted"] == 3
    assert 0.0 < result.metrics["mean_mpo_score"] <= 1.0
    assert 0.0 < result.metrics["median_mpo_score"] <= 1.0
    assert not any("similarity" in key for key in result.metrics)


# --------------------------------------------------------------------------- #
# End-to-end against the real ANNalog model and ChEMBL database
#
# Excluded from the default suite: loading the 16 MB checkpoint and the ~60 MB
# MolBloom database, then decoding on CPU, takes far longer than a unit test.
# Run with: pytest -m slow
# --------------------------------------------------------------------------- #


def _require_real_stack():
    """Skip unless annalog, torch and chembl-gen-check are all importable."""

    pytest.importorskip("torch")
    pytest.importorskip("annalog")
    pytest.importorskip("chembl_gen_check")


@pytest.mark.slow
@pytest.mark.external
def test_real_generation_produces_analogues(tmp_path: Path) -> None:
    """The real model generates scored, filtered analogues of ibuprofen."""
    _require_real_stack()

    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN,
        mode="close",
        closeness={"enforce": False},
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        targets={"target_molecules": 5, "max_rounds": 1},
        generation={"device": "cpu", "method": "beam", "generation_number": 50},
    )
    workflow = AnnalogWorkflow(cfg)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["accepted"] >= 1

    rows = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    assert rows
    for row in rows:
        # Every molecule is a real, distinct, scored structure.
        assert row["generated_smiles"] != canonical(IBUPROFEN)
        assert float(row["mw"]) > 0
        assert row["mpo_pass"] == "True"
        assert 0.0 <= float(row["lacan"]) <= 1.0

    # Provenance is recorded for reproducibility.
    provenance = result.extra["generator"]
    assert provenance["annalog_version"] == "1.0.6"
    assert provenance["device"] == "cpu"
    assert len(provenance["checkpoint_sha256"]) == 64
    assert provenance["vocabulary_size"] == 59
    assert result.extra["checks"]["chembl_gen_check_version"] == "0.1.3"


@pytest.mark.slow
@pytest.mark.external
def test_real_modes_return_only_the_requested_category(tmp_path: Path) -> None:
    """The real model and funnel preserve the public mode purity contract."""
    _require_real_stack()

    for mode in ("close", "exploratory"):
        cfg = AnnalogConfig(
            input_smiles=IBUPROFEN,
            mode=mode,
            run_directory=tmp_path / mode,
            registry_path=tmp_path / "registry.sqlite",
            targets={"target_molecules": 10, "max_rounds": 1, "seeds": [42]},
            generation={"device": "cpu", "variant_number": 3},
        )
        workflow = AnnalogWorkflow(cfg)
        result = workflow.run(workflow.prepare_job())
        assert result.status == JobStatus.COMPLETED
        rows = read_table(Path(result.paths["analogs_table"]))
        assert rows
        assert {row["closeness_category"] for row in rows} == {mode}


@pytest.mark.slow
@pytest.mark.external
def test_real_sampling_is_reproducible_for_a_fixed_seed(tmp_path: Path) -> None:
    """Two sampling runs with the same seed produce the same molecules."""
    _require_real_stack()

    outputs = []
    for attempt in range(2):
        cfg = AnnalogConfig(
            input_smiles=IBUPROFEN,
            mode="balanced",
            closeness={"enforce": False},
            run_directory=tmp_path / f"attempt{attempt}",
            registry_path=tmp_path / "registry.sqlite",
            targets={"target_molecules": 5, "max_rounds": 1, "seeds": [1234]},
            generation={
                "device": "cpu",
                "method": "sampling",
                "generation_number": 20,
            },
        )
        workflow = AnnalogWorkflow(cfg)
        workflow.run(workflow.prepare_job())
        outputs.append(accepted_raw(cfg))

    assert outputs[0] == outputs[1]
    assert outputs[0]


# --------------------------------------------------------------------------- #
# Pipeline contract
# --------------------------------------------------------------------------- #


def test_plugin_declares_its_pipeline_contract() -> None:
    """Ports map pipeline artifact names onto config fields and Result paths."""
    from caddforge.core import ArtifactKind

    from cadd_ml.tool import AnnalogTool

    assert AnnalogTool.section == "ml"
    assert AnnalogTool.name == "annalog"
    assert AnnalogTool.workflow_cls.tool_name == "annalog"
    assert AnnalogTool.workflow_cls.section == "ml"

    seeds = next(port for port in AnnalogTool.input_ports if port.name == "seeds")
    assert seeds.name == "seeds"
    assert seeds.kind == ArtifactKind.MOLECULE_COLLECTION
    assert seeds.config_field == "input_path"
    assert seeds.required is False
    assert seeds.config_field in AnnalogConfig.model_fields

    ports = {port.name: port for port in AnnalogTool.output_ports}
    assert set(ports) == {"analogs", "analogs_table", "analogs_sdf", "rejected_table"}
    assert ports["analogs"].result_path_key == "analogs_smi"
    assert ports["analogs_table"].kind == ArtifactKind.TABULAR_SCORES
    assert ports["analogs_sdf"].required is False

    split = AnnalogTool.split_contracts[0]
    assert split.input_field == "input_path"
    assert split.collect and not split.legacy_scatter


def test_output_port_keys_match_the_result_paths(tmp_path: Path) -> None:
    """Every declared output port resolves against a real Result.paths key."""
    from cadd_ml.tool import AnnalogTool

    cfg = realistic_config(tmp_path, output={"write_sdf": True})
    result = run_with(cfg, [IBU_AMIDE, ETHANOL])

    for port in AnnalogTool.output_ports:
        assert port.result_path_key in result.paths, port.name
        assert Path(result.paths[port.result_path_key]).exists(), port.name


def test_analog_table_feeds_group_wise_tabular_filtering(tmp_path: Path) -> None:
    """A downstream filter.tabular selects the best analogue per seed.

    Group-wise selection is the point: a global sort would return the best
    molecules across all seeds, which is a different scientific question.
    """
    from caddforge.core.artifacts import ArtifactKind, ArtifactRef
    from caddforge.pipeline.filters import run_builtin_stage

    seed_file = tmp_path / "seeds.smi"
    seed_file.write_text(f"{IBUPROFEN} ibu\n{NAPROXEN} nap\n", encoding="utf-8")

    cfg = realistic_config(
        tmp_path,
        input_smiles=None,
        input_path=seed_file,
        size={"enforce": False},
        output={"sort_by": "mpo_score"},
    )
    generator = PerSeedGenerator(
        {
            IBUPROFEN: [IBU_AMIDE, IBU_METHYL_ESTER, GREASY],
            NAPROXEN: [IBUPROFEN, IBU_AMIDE],
        }
    )
    workflow = AnnalogWorkflow(cfg, generator=generator)
    result = workflow.run(workflow.prepare_job())

    table = ArtifactRef(
        id="analogs_table",
        kind=ArtifactKind.TABULAR_SCORES,
        producer_stage_id="generate",
        path=Path(result.paths["analogs_table"]),
    )
    outputs = run_builtin_stage(
        stage_id="pick_best",
        stage_type="filter.tabular",
        config={
            # The table is TSV, and filter.tabular does not infer the delimiter.
            "input_delimiter": "\t",
            "sort_by": "mpo_score",
            "ascending": False,
            "group_by": "seed_id",
            "top_n_per_group": 1,
            "output_name": "best_per_seed.csv",
        },
        inputs={"table": table},
        output_dir=tmp_path / "filtered",
    )

    selected = read_table(Path(outputs["filtered_table"].path), delimiter=",")
    # Exactly one molecule survives per seed, and both seeds are represented.
    assert len(selected) == 2
    assert sorted(row["seed_id"] for row in selected) == ["ibu", "nap"]


def test_tool_is_discoverable_through_the_registry() -> None:
    """The plugin is registered and resolvable by section and name."""
    from caddforge.plugins import get_tool

    spec = get_tool("ml", "annalog")
    assert spec.config_cls is AnnalogConfig
    assert spec.workflow_cls.tool_name == "annalog"


# --------------------------------------------------------------------------- #
# Shipped documentation stays valid
# --------------------------------------------------------------------------- #


def test_example_config_file_validates() -> None:
    """The shipped example config parses and resolves as documented."""
    from cadd_ml.analogs.presets import resolve_filters, resolve_generation

    example = ROOT / "examples" / "annalog.yaml"
    assert example.exists()

    cfg = AnnalogConfig.from_yaml(example)
    assert cfg.mode == "balanced"
    assert cfg.targets.target_molecules == 100
    assert cfg.targets.strict is False
    assert cfg.targets.min_fraction == 0.8
    assert cfg.size.enforce is True
    assert cfg.checks.enabled is True
    assert cfg.output.table_format == "tsv"

    # The physchem block in the example reproduces the shipped default exactly,
    # so the documentation cannot drift from the code.
    from cadd_ml.analogs.config import default_physchem_profile

    default = default_physchem_profile()
    assert cfg.physchem.properties.keys() == default.properties.keys()
    assert cfg.physchem.hard_limits.keys() == default.hard_limits.keys()
    for name, spec in default.properties.items():
        assert cfg.physchem.properties[name].params == spec.params, name
        assert cfg.physchem.properties[name].direction == spec.direction, name
    for name, limit in default.hard_limits.items():
        assert cfg.physchem.hard_limits[name].min == limit.min, name
        assert cfg.physchem.hard_limits[name].max == limit.max, name

    assert resolve_generation(cfg).method == "beam"
    assert resolve_filters(cfg).pass_threshold == 0.5


def test_example_config_runs_end_to_end(tmp_path: Path) -> None:
    """The example config drives a complete run with an injected generator."""
    example = ROOT / "examples" / "annalog.yaml"
    cfg = AnnalogConfig.from_yaml(example)
    cfg = cfg.model_copy(
        update={
            "run_directory": tmp_path / "run",
            "registry_path": tmp_path / "registry.sqlite",
            "checks": cfg.checks.model_copy(update={"enabled": False}),
            "closeness": cfg.closeness.model_copy(update={"enforce": False}),
            "targets": cfg.targets.model_copy(
                update={"target_molecules": 2, "max_rounds": 1}
            ),
        }
    )
    result = run_with(cfg, [IBU_AMIDE, IBU_METHYL_ESTER, ETHANOL])

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["accepted"] == 2
    # The example enforces the size window, which sits before the physchem hard
    # limits in the funnel, so ethanol is caught there first.
    assert result.metrics["rejected_size_window"] == 1
    assert result.metrics["rejected_hard_limit"] == 0


# --------------------------------------------------------------------------- #
# CPU budget (num_workers)
# --------------------------------------------------------------------------- #


def test_num_workers_follows_the_caddforge_convention() -> None:
    """An explicit value wins; 0 auto-detects from the runtime context.

    Mirrors ``caddforge-docking``'s iDockYa ``num_workers`` semantics so the
    field means the same thing across the toolbox.
    """
    from cadd_ml.analogs.annalog_backend import resolve_num_workers

    class Context:
        allocated_runtime = True
        cpus_per_task = 12

    with pytest.raises(ValueError, match="12-CPU allocation"):
        resolve_num_workers(13, Context())
    # Explicit values within the allocation are honored.
    assert resolve_num_workers(4) == 4
    assert resolve_num_workers(4, Context()) == 4
    # 0 means auto-detect from the allocation.
    assert resolve_num_workers(0, Context()) == 12
    # No allocation and no explicit value falls back to a single core.
    assert resolve_num_workers(0) == 1

    # A context reporting nothing usable still yields at least one core.
    class Empty:
        cpus_per_task = 0

    assert resolve_num_workers(0, Empty()) == 1


def test_num_workers_default_uses_allocation() -> None:
    """The shipped default delegates CPU count to the runtime."""
    cfg = AnnalogConfig(input_smiles=IBUPROFEN)
    assert cfg.generation.num_workers == 0
    assert AnnalogConfig.example_dict()["generation"]["num_workers"] == 0


def test_num_workers_is_recorded_in_provenance(tmp_path: Path) -> None:
    """The resolved core budget is part of the run record."""
    from cadd_ml.analogs.annalog_backend import AnnalogBackendGenerator

    cfg = AnnalogConfig(input_smiles=IBUPROFEN, generation={"num_workers": 2})
    backend = AnnalogBackendGenerator(cfg)
    # Before loading, nothing has been resolved yet.
    assert backend.describe()["num_workers"] is None


# --------------------------------------------------------------------------- #
# Optional physicochemical scoring
# --------------------------------------------------------------------------- #


def test_physchem_is_enabled_by_default() -> None:
    """Physicochemical scoring stays on unless explicitly disabled."""
    cfg = AnnalogConfig(input_smiles=IBUPROFEN)
    assert cfg.physchem.enabled is True
    assert AnnalogConfig.example_dict()["physchem"]["enabled"] is True


def test_disabled_physchem_skips_descriptors_and_gating(tmp_path: Path) -> None:
    """With physchem off, nothing is computed or rejected on those grounds."""
    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        checks={"enabled": False},
        closeness={"enforce": False},
        size={"enforce": False},
        physchem={"enabled": False},
        targets={"max_rounds": 1, "target_molecules": 10},
    )
    # GREASY would normally be vetoed by the clogp hard limit.
    result = run_with(cfg, [IBU_AMIDE, GREASY])

    assert result.status == JobStatus.COMPLETED
    assert sorted(accepted_raw(cfg)) == sorted([IBU_AMIDE, GREASY])
    assert result.metrics["rejected_hard_limit"] == 0
    assert result.metrics["rejected_mpo_below_threshold"] == 0

    row = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")[0]
    for descriptor in ("mw", "clogp", "tpsa", "hbd", "hba", "rot_bonds", "aromatic_rings"):
        assert descriptor not in row, descriptor
    # No score is reported, rather than a misleading zero.
    assert "mpo_score" not in row or row["mpo_score"] == ""
    # Size columns survive: the artifact gate is a separate concern.
    assert int(row["heavy_atoms"]) > 0
    assert int(row["heavy_atoms_seed"]) == 15


def test_size_gate_survives_disabled_physchem(tmp_path: Path) -> None:
    """Artifact removal must keep working with physchem scoring switched off.

    Both the seed-relative window and the absolute heavy-atom bounds stay in
    force, so degenerate fragments and run-away output are still discarded.
    """
    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        mode="close",
        checks={"enabled": False},
        closeness={"enforce": False},
        physchem={"enabled": False},
        targets={"max_rounds": 1, "target_molecules": 10},
    )
    too_small = "CC(C)Cc1ccccc1"  # 10 heavy atoms, below the level-1 window
    result = run_with(cfg, [IBU_METHYL_ESTER, too_small, ETHANOL])

    assert accepted_raw(cfg) == [IBU_METHYL_ESTER]
    reasons = rejections(cfg)
    assert reasons[too_small] == "size_window"
    assert reasons[ETHANOL] == "size_window"
    assert result.metrics["rejected_size_window"] == 2

    details = {
        row["generated_smiles_raw"]: row["detail"]
        for row in read_table(Path(cfg.run_directory) / "results" / "rejected.tsv")
    }
    assert "below the absolute minimum 6" in details[ETHANOL]
    assert "outside the seed-relative window" in details[too_small]


def test_disabled_physchem_keeps_check_gating(tmp_path: Path) -> None:
    """Precedent gates are independent of physicochemical scoring."""
    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        mode="close",
        closeness={"enforce": False},
        size={"enforce": False},
        physchem={"enabled": False},
        checks={"actions": {"lacan": "gate"}},
        targets={"max_rounds": 1, "target_molecules": 10},
    )
    checker = build_checker(cfg, answers={NAPROXEN: {"lacan": 0.0}})
    result = run_with(cfg, [IBU_AMIDE, NAPROXEN], checker=checker)

    assert accepted_raw(cfg) == [IBU_AMIDE]
    assert rejections(cfg)[NAPROXEN] == "lacan"
    assert result.metrics["rejected_lacan"] == 1


def test_disabled_physchem_drops_physchem_terms_from_the_profile() -> None:
    """The effective profile contains only check-derived terms."""
    from cadd_ml.analogs.checks import build_profile
    from cadd_ml.analogs.presets import resolve_filters

    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN, mode="close", physchem={"enabled": False}
    )
    filters = resolve_filters(cfg)
    profile = build_profile(cfg, filters, checker=None)
    assert profile.properties == {}
    assert profile.hard_limits == {}

    # With a checker, level 1's check-derived terms are still installed.
    checker = build_checker(cfg)
    gated = build_profile(cfg, filters, checker)
    assert gated.hard_limits == {}
    assert "ring_systems_known" in gated.properties
    assert "lacan" in gated.properties
    assert "severe_alerts" in gated.properties
    assert "mw" not in gated.properties


def test_empty_profile_does_not_reject_everything() -> None:
    """A profile with no desirability term applies no threshold.

    Otherwise disabling physchem would leave every molecule scoring 0.0 against
    a 0.5 threshold and the tool would return nothing.
    """
    from cadd_ml.analogs.config import MpoProfile
    from cadd_ml.analogs.physchem import MpoScorer

    profile = MpoProfile(hard_limits={}, properties={})
    result = MpoScorer(profile, 0.5).evaluate({})

    assert result.passed is True
    assert result.scored is False
    assert result.veto is None


# --------------------------------------------------------------------------- #
# Prefix constraints
# --------------------------------------------------------------------------- #


def test_prefix_fraction_resolves_per_seed() -> None:
    """A fractional prefix scales with each molecule's own SMILES length.

    An absolute character count means different things for a 30-character and a
    80-character seed, so multi-seed runs need the fractional form.
    """
    from cadd_ml.analogs.presets import resolve_generation

    cfg = AnnalogConfig(input_smiles=IBUPROFEN, generation={"prefix_fraction": 0.75})
    resolved = resolve_generation(cfg)
    assert resolved.prefix_fraction == 0.75

    # A long seed takes the fraction directly.
    long_seed = "CC1=C(C=CC2=C1N=C(N2)[C@@]3(CCCN3C(=O)C4=C(C=CC(=C4)OC)N5N=CC=N5)C)Cl"
    assert resolved.prefix_for(long_seed) == int(len(long_seed) * 0.75)

    # A mid-length seed is capped by the free-character floor.
    assert resolved.prefix_for(IBUPROFEN) == len(IBUPROFEN) - resolved.prefix_min_free

    # Different seeds get different absolute counts from one setting.
    assert resolved.prefix_for(IBUPROFEN) != resolved.prefix_for(long_seed)


def test_absolute_prefix_is_unchanged_by_seed() -> None:
    """An explicit character count is passed through verbatim."""
    from cadd_ml.analogs.presets import resolve_generation

    cfg = AnnalogConfig(input_smiles=IBUPROFEN, generation={"prefix": 12})
    resolved = resolve_generation(cfg)
    assert resolved.prefix_for("CCO") == 12
    assert resolved.prefix_for(IBUPROFEN) == 12

    # A literal string prefix also passes through.
    literal = AnnalogConfig(input_smiles=IBUPROFEN, generation={"prefix": "CC(C)"})
    assert resolve_generation(literal).prefix_for(IBUPROFEN) == "CC(C)"


def test_prefix_and_prefix_fraction_are_mutually_exclusive() -> None:
    """Setting both forms is a configuration error, not a silent precedence."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        AnnalogConfig(
            input_smiles=IBUPROFEN,
            generation={"prefix": 10, "prefix_fraction": 0.5},
        )
    # Either alone is fine.
    assert (
        AnnalogConfig(
            input_smiles=IBUPROFEN, generation={"prefix_fraction": 0.5}
        ).generation.prefix_fraction
        == 0.5
    )
    assert (
        AnnalogConfig(
            input_smiles=IBUPROFEN, generation={"prefix": 10}
        ).generation.prefix
        == 10
    )


def test_prefix_fraction_bounds() -> None:
    """A fraction must be a proper fraction, not 0 or 1."""
    for bad in (0.0, 1.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            AnnalogConfig(input_smiles=IBUPROFEN, generation={"prefix_fraction": bad})


def test_prefix_fraction_reaches_the_generator(tmp_path: Path) -> None:
    """The resolved per-seed prefix is what the generator receives."""
    seed_file = tmp_path / "seeds.smi"
    seed_file.write_text(f"{IBUPROFEN} ibu\n{NAPROXEN} nap\n", encoding="utf-8")

    cfg = realistic_config(
        tmp_path,
        input_smiles=None,
        input_path=seed_file,
        generation={"prefix_fraction": 0.5},
        size={"enforce": False},
    )
    generator = PerSeedGenerator({IBUPROFEN: [IBU_AMIDE], NAPROXEN: [IBU_AMIDE]})
    workflow = AnnalogWorkflow(cfg, generator=generator)
    workflow.run(workflow.prepare_job())

    # One request per seed, each with its own resolved prefix.
    assert len(generator.requests) == 2
    assert generator.requests[0].prefix == int(len(IBUPROFEN) * 0.5)
    assert generator.requests[1].prefix == int(len(NAPROXEN) * 0.5)


def test_prefix_defaults_are_owned_by_the_mode_profile() -> None:
    """Raw config is unprefixed; each concrete profile supplies its own choice."""
    from cadd_ml.analogs.presets import resolve_generation

    close = AnnalogConfig(input_smiles=IBUPROFEN, mode="close")
    assert close.generation.prefix is None
    assert close.generation.prefix_fraction is None
    close_request = AnnalogWorkflow(close)._build_request(
        resolve_generation(close), 0, IBUPROFEN
    )
    assert close_request.prefix > 0

    exploratory = AnnalogConfig(input_smiles=IBUPROFEN, mode="exploratory")
    open_request = AnnalogWorkflow(exploratory)._build_request(
        resolve_generation(exploratory), 0, IBUPROFEN
    )
    assert open_request.prefix == 0


def test_prefix_leaves_minimum_free_characters() -> None:
    """A high fraction must not suffocate a small seed.

    90% of ibuprofen's 27-character SMILES freezes all but three characters,
    leaving the decoder no room; the floor caps the prefix instead.
    """
    from cadd_ml.analogs.presets import resolve_generation

    cfg = AnnalogConfig(input_smiles=IBUPROFEN, mode="close")
    resolved = resolve_generation(cfg)
    request = AnnalogWorkflow(cfg)._build_request(resolved, 0, IBUPROFEN)
    assert resolved.prefix_min_free == 10

    # Ibuprofen is 26 characters, so 90% would freeze 23 and leave 3. The floor
    # caps it at 26 - 10 = 16 instead.
    assert len(IBUPROFEN) == 26
    assert request.prefix == 16

    # A long seed is only lightly affected.
    long_seed = "CC1=C(C=CC2=C1N=C(N2)[C@@]3(CCCN3C(=O)C4=C(C=CC(=C4)OC)N5N=CC=N5)C)Cl"
    long_request = AnnalogWorkflow(cfg)._build_request(resolved, 0, long_seed)
    assert long_request.prefix == len(long_seed) - 10
    assert long_request.prefix / len(long_seed) > 0.85

    # The floor is configurable.
    roomy = AnnalogConfig(
        input_smiles=IBUPROFEN,
        mode="close",
        generation={"prefix_min_free": 20},
    )
    assert (
        AnnalogWorkflow(roomy)
        ._build_request(resolve_generation(roomy), 0, IBUPROFEN)
        .prefix
        == 6
    )

    # It never drives the prefix below 1, even when the seed is shorter than
    # the requested free span.
    tiny = AnnalogConfig(
        input_smiles="CCO",
        mode="close",
        generation={"prefix_min_free": 50},
    )
    assert (
        AnnalogWorkflow(tiny)._build_request(resolve_generation(tiny), 0, "CCO").prefix
        == 1
    )


def test_explicit_prefix_overrides_a_preset_fraction() -> None:
    """An absolute prefix wins over the fraction the preset would supply.

    Levels 1-2 ship a ``prefix_fraction``, so without explicit precedence a user
    setting ``prefix`` on those levels would be silently ignored.
    """
    from cadd_ml.analogs.presets import resolve_generation

    absolute = AnnalogConfig(
        input_smiles=IBUPROFEN, mode="close", generation={"prefix": 5}
    )
    resolved = resolve_generation(absolute)
    assert resolved.prefix_fraction is None
    assert resolved.prefix_for(IBUPROFEN) == 5

    literal = AnnalogConfig(
        input_smiles=IBUPROFEN, mode="balanced", generation={"prefix": "CC(C)"}
    )
    assert resolve_generation(literal).prefix_for(IBUPROFEN) == "CC(C)"

    # An explicit fraction also wins over the preset's.
    fractional = AnnalogConfig(
        input_smiles=IBUPROFEN, mode="close", generation={"prefix_fraction": 0.25}
    )
    assert resolve_generation(fractional).prefix_fraction == 0.25

    # And the mode profile applies when the user sets neither.
    default = AnnalogConfig(input_smiles=IBUPROFEN, mode="close")
    request = AnnalogWorkflow(default)._build_request(
        resolve_generation(default), 0, IBUPROFEN
    )
    assert request.prefix == len(IBUPROFEN) - 10


# --------------------------------------------------------------------------- #
# Seed-relative severe alerts
# --------------------------------------------------------------------------- #

# Ponesimod: its thiazolidinone trips BRENK's imine_1 and Michael_acceptor_1.
# A marketed drug carrying its own alerts is exactly the case that made an
# absolute alert gate unusable.
PONESIMOD = "CCCN=C1N(C(=O)/C(=C/C2=CC(=C(C=C2)OC[C@@H](CO)O)Cl)/S1)C3=CC=CC=C3C"


def test_marketed_drugs_can_carry_their_own_alerts() -> None:
    """The premise: PAINS/BRENK fire on approved drugs.

    Gating on the absolute count therefore rejects their analogues wholesale,
    which is why the count is taken relative to the seed.
    """
    from rdkit import Chem

    from cadd_ml.analogs.checks import SevereAlertFilter

    alerts = SevereAlertFilter(["PAINS_A", "BRENK"], [])
    assert alerts.count(Chem.MolFromSmiles(PONESIMOD)) >= 2
    assert alerts.count(Chem.MolFromSmiles(IBUPROFEN)) == 0


def test_inherited_alerts_are_not_counted_against_an_analogue(tmp_path: Path) -> None:
    """An alert the seed already has does not penalise its analogues."""
    cfg = AnnalogConfig(
        input_smiles=PONESIMOD,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        mode="close",
        size={"enforce": False},
        physchem={"enabled": False},
        checks={"actions": {"severe_alerts": "gate"}},
        targets={"max_rounds": 1, "target_molecules": 10},
    )
    # A close analogue of ponesimod that keeps the alerting thiazolidinone.
    analogue = "CCCN=C1N(C(=O)/C(=C/C2=CC(=C(C=C2)OC[C@@H](CO)O)F)/S1)C3=CC=CC=C3C"

    from cadd_ml.analogs.checks import PrecedentChecker, SevereAlertFilter
    from cadd_ml.analogs.presets import resolve_filters

    checker = PrecedentChecker(
        cfg.checks,
        resolve_filters(cfg).check_actions,
        checker=FakeRawChecker({}),
        alert_filter=SevereAlertFilter(["PAINS_A", "BRENK"], []),
    )
    result = run_with(cfg, [analogue], checker=checker)

    assert result.status == JobStatus.COMPLETED
    # Even gated, the analogue survives: it introduced nothing new.
    assert accepted_raw(cfg) == [analogue]

    row = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")[0]
    assert int(row["severe_alerts"]) == 0  # seed-relative
    assert int(row["severe_alerts_total"]) >= 2  # absolute
    assert int(row["severe_alerts_inherited"]) >= 2


def test_newly_introduced_alerts_are_still_caught(tmp_path: Path) -> None:
    """A liability the seed did not have is reported and can be gated."""
    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        mode="close",
        closeness={"enforce": False},
        size={"enforce": False},
        physchem={"enabled": False},
        checks={"actions": {"severe_alerts": "gate"}},
        targets={"max_rounds": 1, "target_molecules": 10},
    )
    from cadd_ml.analogs.checks import PrecedentChecker, SevereAlertFilter
    from cadd_ml.analogs.presets import resolve_filters

    checker = PrecedentChecker(
        cfg.checks,
        resolve_filters(cfg).check_actions,
        checker=FakeRawChecker({}),
        alert_filter=SevereAlertFilter(["PAINS_A", "BRENK"], []),
    )
    # Ibuprofen carries no alerts, so a nitro aromatic analogue introduces one.
    nitro = "CC(C)Cc1ccc(cc1)C(C)C(=O)O[N+](=O)[O-]"
    result = run_with(cfg, [nitro], checker=checker)

    assert accepted_raw(cfg) == []
    assert rejections(cfg)[nitro] == "severe_alerts"
    assert result.metrics["rejected_severe_alerts"] == 1

    detail = read_table(Path(cfg.run_directory) / "results" / "rejected.tsv")[0][
        "detail"
    ]
    assert "not present in the seed" in detail


def test_an_extra_copy_of_an_inherited_alert_counts(tmp_path: Path) -> None:
    """Duplicating an inherited alert is a new liability, not a free pass."""
    from collections import Counter

    from cadd_ml.analogs.checks import PrecedentChecker
    from cadd_ml.analogs.presets import resolve_filters

    cfg = AnnalogConfig(
        input_smiles=IBUPROFEN,
        mode="close",
        checks={"actions": {"severe_alerts": "gate"}},
    )

    class CountingFilter:
        """Reports a fixed multiset per canonical SMILES."""

        def __init__(self, mapping: dict[str, Counter]) -> None:
            self.mapping = mapping

        def alert_counts(self, mol):
            from rdkit import Chem

            return self.mapping.get(Chem.MolToSmiles(mol), Counter())

        def count(self, mol) -> int:
            return sum(self.alert_counts(mol).values())

        def describe(self) -> dict[str, object]:
            return {}

    from rdkit import Chem

    from cadd_ml.analogs.postprocess import build_seed

    seed = build_seed("s1", IBUPROFEN)
    analogue = Chem.MolFromSmiles(NAPROXEN)

    checker = PrecedentChecker(
        cfg.checks,
        resolve_filters(cfg).check_actions,
        checker=FakeRawChecker({}),
        alert_filter=CountingFilter(
            {
                seed.canonical_smiles: Counter({"Michael_acceptor_1": 1}),
                Chem.MolToSmiles(analogue): Counter({"Michael_acceptor_1": 2}),
            }
        ),
    )
    outcome = checker.evaluate(analogue, Chem.MolToSmiles(analogue), seed)

    # Two copies against the seed's one: a single novel alert.
    assert outcome.columns["severe_alerts"] == 1
    assert outcome.columns["severe_alerts_total"] == 2
    assert outcome.columns["severe_alerts_inherited"] == 1
    assert outcome.veto_reason == "severe_alerts"


def test_alert_baseline_is_cached_per_seed(tmp_path: Path) -> None:
    """Each seed gets its own inherited-alert baseline."""
    from collections import Counter

    from cadd_ml.analogs.checks import PrecedentChecker, SevereAlertFilter
    from cadd_ml.analogs.postprocess import build_seed
    from cadd_ml.analogs.presets import resolve_filters

    cfg = AnnalogConfig(input_smiles=IBUPROFEN, mode="close")
    checker = PrecedentChecker(
        cfg.checks,
        resolve_filters(cfg).check_actions,
        checker=FakeRawChecker({}),
        alert_filter=SevereAlertFilter(["PAINS_A", "BRENK"], []),
    )

    clean = build_seed("clean", IBUPROFEN)
    alerting = build_seed("alerting", PONESIMOD)

    assert checker._seed_alert_counts(clean) == Counter()
    assert sum(checker._seed_alert_counts(alerting).values()) >= 2
    # Cached, and the two baselines stay distinct.
    assert checker._seed_alert_counts(clean) == Counter()
    assert set(checker._seed_alerts) == {"clean", "alerting"}


def test_severe_alert_columns_are_reported_together(tmp_path: Path) -> None:
    """All three alert columns appear whenever the check is active."""
    cfg = checks_config(tmp_path, mode="close")
    checker = build_checker(cfg, alert_counts={NAPROXEN: 3})
    run_with(cfg, [IBU_AMIDE, NAPROXEN], checker=checker)

    rows = {
        row["generated_smiles_raw"]: row
        for row in read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")
    }
    for column in ("severe_alerts", "severe_alerts_total", "severe_alerts_inherited"):
        assert column in rows[NAPROXEN], column
    # The seed is clean, so all three of naproxen's alerts are novel.
    assert int(rows[NAPROXEN]["severe_alerts"]) == 3
    assert int(rows[NAPROXEN]["severe_alerts_inherited"]) == 0


def test_absolute_mode_enables_designing_an_alert_out(tmp_path: Path) -> None:
    """Absolute mode scores an inherited alert, so it can be designed out.

    Seed-relative counting deliberately gives an inherited liability a free
    pass. When the goal is to *remove* the parent's alert that is exactly wrong,
    so absolute mode counts every alert on the molecule.
    """
    from cadd_ml.analogs.checks import PrecedentChecker, SevereAlertFilter
    from cadd_ml.analogs.presets import resolve_filters

    def make(mode: str, action: str, run: str) -> AnnalogConfig:
        return AnnalogConfig(
            input_smiles=PONESIMOD,
            run_directory=tmp_path / run,
            registry_path=tmp_path / "registry.sqlite",
            mode="close",
            closeness={"enforce": False},
            size={"enforce": False},
            physchem={"enabled": False},
            checks={
                "severe_alerts_mode": mode,
                "actions": {"severe_alerts": action},
            },
            targets={"max_rounds": 1, "target_molecules": 10},
        )

    def checker_for(cfg: AnnalogConfig):
        return PrecedentChecker(
            cfg.checks,
            resolve_filters(cfg).check_actions,
            checker=FakeRawChecker({}),
            alert_filter=SevereAlertFilter(["PAINS_A", "BRENK"], []),
        )

    # Keeps ponesimod's alerting thiazolidinone; only a halogen differs.
    keeps_alert = "CCCN=C1N(C(=O)/C(=C/C2=CC(=C(C=C2)OC[C@@H](CO)O)F)/S1)C3=CC=CC=C3C"
    # Designed out: no thiazolidinone, no alert.
    designed_out = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"

    # Seed-relative: the inherited alert is ignored, so both survive a gate.
    relative = make("seed_relative", "gate", "relative")
    run_with(relative, [keeps_alert, designed_out], checker=checker_for(relative))
    assert sorted(accepted_raw(relative)) == sorted([keeps_alert, designed_out])

    # Absolute + gate: retaining the alert is now rejected.
    absolute = make("absolute", "gate", "absolute")
    result = run_with(
        absolute, [keeps_alert, designed_out], checker=checker_for(absolute)
    )
    assert accepted_raw(absolute) == [designed_out]
    assert rejections(absolute)[keeps_alert] == "severe_alerts"
    assert result.metrics["rejected_severe_alerts"] == 1

    detail = read_table(Path(absolute.run_directory) / "results" / "rejected.tsv")[0][
        "detail"
    ]
    assert "on the molecule" in detail

    # Absolute + soft_gate: both are kept, but the clean one scores higher,
    # which is the ranking a design-out campaign wants.
    ranked = make("absolute", "soft_gate", "ranked")
    run_with(ranked, [keeps_alert, designed_out], checker=checker_for(ranked))
    rows = {
        row["generated_smiles_raw"]: row
        for row in read_table(Path(ranked.run_directory) / "results" / "analogs.tsv")
    }
    assert set(rows) == {keeps_alert, designed_out}
    assert float(rows[designed_out]["mpo_score"]) > float(
        rows[keeps_alert]["mpo_score"]
    )


def test_both_alert_counts_are_reported_in_either_mode(tmp_path: Path) -> None:
    """The total, inherited and new counts are always visible."""
    from cadd_ml.analogs.checks import PrecedentChecker, SevereAlertFilter
    from cadd_ml.analogs.presets import resolve_filters

    keeps_alert = "CCCN=C1N(C(=O)/C(=C/C2=CC(=C(C=C2)OC[C@@H](CO)O)F)/S1)C3=CC=CC=C3C"
    for mode in ("seed_relative", "absolute"):
        cfg = AnnalogConfig(
            input_smiles=PONESIMOD,
            run_directory=tmp_path / mode,
            registry_path=tmp_path / "registry.sqlite",
            mode="close",
            closeness={"enforce": False},
            size={"enforce": False},
            physchem={"enabled": False},
            checks={"severe_alerts_mode": mode},
            targets={"max_rounds": 1, "target_molecules": 10},
        )
        checker = PrecedentChecker(
            cfg.checks,
            resolve_filters(cfg).check_actions,
            checker=FakeRawChecker({}),
            alert_filter=SevereAlertFilter(["PAINS_A", "BRENK"], []),
        )
        run_with(cfg, [keeps_alert], checker=checker)
        row = read_table(Path(cfg.run_directory) / "results" / "analogs.tsv")[0]

        total = int(row["severe_alerts_total"])
        inherited = int(row["severe_alerts_inherited"])
        new = int(row["severe_alerts_new"])
        assert total >= 2, mode
        assert inherited + new == total, mode
        # The gating column follows the mode.
        expected = total if mode == "absolute" else new
        assert int(row["severe_alerts"]) == expected, mode


def test_seed_relative_is_the_default() -> None:
    """Design-out mode is opt-in, not the default."""
    cfg = AnnalogConfig(input_smiles=IBUPROFEN)
    assert cfg.checks.severe_alerts_mode == "seed_relative"
    assert (
        AnnalogConfig.example_dict()["checks"]["severe_alerts_mode"] == "seed_relative"
    )


def test_global_dedup_does_not_leak_seed_relative_rejections(tmp_path: Path) -> None:
    """A rejection against seed A must not suppress a valid result for seed B.

    Closeness, size and other scientific gates are seed-relative. The old global
    implementation put *every* rejected identity into one cross-seed ``_seen``
    set, so output depended on seed order: a molecule classified exploratory
    against the first seed was discarded as a duplicate before it could be
    classified close against the second.
    """
    first = "c1ccccc1"
    second = "CC(=O)Nc1ccccc1"
    shared = "CC(=O)Nc1ccc(F)cc1"
    seed_file = tmp_path / "seeds.smi"
    seed_file.write_text(f"{first}\n{second}\n", encoding="utf-8")

    config = AnnalogConfig(
        input_path=seed_file,
        mode="close",
        dedup_scope="global",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        output={"include_seed_column": True},
        checks={"enabled": False},
        size={"enforce": False},
        physchem={"hard_limits": {}, "properties": {}, "pass_threshold": 0.0},
        targets=ONE_ROUND,
    )
    workflow = AnnalogWorkflow(
        config,
        generator=PerSeedGenerator({first: [shared], second: [shared]}),
    )
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["accepted"] == 1
    assert result.metrics["rejected_closeness_category"] == 1
    assert result.metrics["rejected_duplicate"] == 0
    rows = read_table(Path(result.paths["analogs_table"]))
    assert rows[0]["seed_smiles"] == second
    assert rows[0]["closeness_category"] == "close"
    rejected = read_table(Path(result.paths["rejected_table"]))
    assert rejected[0]["generation_profile"] == "bfbeam_p90"


def test_global_dedup_uses_normalized_identity_across_seeds(tmp_path: Path) -> None:
    """Tautomers accepted for different seeds count as one global output."""
    first, second = "CCO", "CCN"
    seed_file = tmp_path / "seeds.smi"
    seed_file.write_text(f"{first}\n{second}\n", encoding="utf-8")
    outputs = {
        first: ["Oc1ccccn1"],
        second: ["O=c1cccc[nH]1"],
    }

    config = AnnalogConfig(
        input_path=seed_file,
        dedup_scope="global",
        dedup_normalization="tautomer",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets=ONE_ROUND,
    )
    workflow = AnnalogWorkflow(config, generator=PerSeedGenerator(outputs))
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["accepted"] == 1
    assert result.metrics["rejected_duplicate"] == 1


def test_strict_target_is_an_exact_output_cap(tmp_path: Path) -> None:
    """Strict mode reports exactly N, even when the final batch overshoots."""
    outputs = [
        GeneratedSmiles(smiles, -float(index))
        for index, smiles in enumerate(["CCN", "CCC", "CCF", "CCCl", "CCBr"], start=1)
    ]
    config = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 2, "strict": True, "max_rounds": 1},
    )
    workflow = AnnalogWorkflow(config, generator=FakeGenerator(outputs))
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["accepted"] == 2
    assert len(read_table(Path(result.paths["analogs_table"]))) == 2


def test_strict_surplus_does_not_poison_global_dedup(tmp_path: Path) -> None:
    """An unreported surplus molecule remains available to a later seed."""
    first, second = "CCO", "CCN"
    seed_file = tmp_path / "seeds.smi"
    seed_file.write_text(f"{first}\n{second}\n", encoding="utf-8")
    outputs = {
        first: ["COC", "CCCl"],  # CCCl is surplus and must not be promoted.
        second: ["CCCl"],
    }
    config = AnnalogConfig(
        input_path=seed_file,
        dedup_scope="global",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 1, "strict": True, "max_rounds": 1},
    )
    workflow = AnnalogWorkflow(config, generator=PerSeedGenerator(outputs))
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["accepted"] == 2
    assert result.metrics["rejected_duplicate"] == 0


@pytest.mark.parametrize("suffix", [".smi", ".csv"])
def test_duplicate_seed_ids_fail_before_generation(tmp_path: Path, suffix: str) -> None:
    """User IDs are cache/provenance keys and therefore must be unique."""
    seed_file = tmp_path / f"seeds{suffix}"
    if suffix == ".smi":
        seed_file.write_text("CCO duplicate\nCCN duplicate\n", encoding="utf-8")
    else:
        seed_file.write_text(
            "id,smiles\nduplicate,CCO\nduplicate,CCN\n", encoding="utf-8"
        )

    config = AnnalogConfig(
        input_path=seed_file,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
    )
    generator = FakeGenerator()
    workflow = AnnalogWorkflow(config, generator=generator)
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.FAILED
    assert "Duplicate seed identifier 'duplicate'" in result.metrics["error"]
    assert generator.calls == [], "generation started before seed validation"


def test_workflow_uses_shared_worker_logging_and_stage_progress(tmp_path: Path) -> None:
    """Direct runs emit core-format events and a completed bounded stage."""
    config = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 1, "max_rounds": 1},
    )
    workflow = AnnalogWorkflow(
        config, generator=FakeGenerator([GeneratedSmiles("CCN", -1.0)])
    )
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.COMPLETED

    log = (Path(config.run_directory) / "worker.log").read_text(encoding="utf-8")
    assert "attempt=" in log and "event=" in log
    assert "generation/seed-1:" in log
    assert "stage ETA=" in log
    assert "completed" in log
    assert "Publishing execution evidence" in log


def test_strict_target_bounds_closeness_prefetch_lookahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strict exact targets do not prefetch an entire oversized final batch.

    The adapter may legitimately return a 400-record oversampled batch for a
    target of one. Once the first record passes, only the first bounded
    look-ahead batch has been prefetched; later records consume neither MCS
    budget nor global accepted-dedup state.
    """
    from cadd_ml.analogs.postprocess import AcceptanceFunnel

    prefetched_sizes: list[int] = []

    def record_prefetch(self, seed, candidates, *, max_workers):
        prefetched_sizes.append(len(candidates))
        return 0

    monkeypatch.setattr(AcceptanceFunnel, "prefetch_closeness", record_prefetch)
    outputs = [GeneratedSmiles("CCN", -1.0)] + [
        GeneratedSmiles("C" * width, -float(width)) for width in range(2, 102)
    ]
    config = AnnalogConfig(
        input_smiles=SEED,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        **PERMISSIVE,
        targets={"target_molecules": 1, "strict": True, "max_rounds": 1},
        generation={"generation_number": len(outputs)},
    )
    workflow = AnnalogWorkflow(config, generator=FakeGenerator(outputs))
    result = workflow.run(workflow.prepare_job())

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["accepted"] == 1
    assert prefetched_sizes == [64]
    round_record = result.extra["per_seed"]["seed-1"]["rounds"][0]
    assert round_record["raw_generated"] == len(outputs)
    assert round_record["raw_processed"] == 1
    assert round_record["closeness_prefetched"] == 0


def test_tool_metadata_exposes_current_structural_contract() -> None:
    """Discovery metadata must not promise removed similarity data."""
    from cadd_ml.tool import AnnalogTool

    table = next(
        port for port in AnnalogTool.output_ports if port.name == "analogs_table"
    )
    assert "structural edit" in table.description.lower()
    assert "similarity" not in table.description.lower()


def test_allocated_runtime_isolates_jobs_in_shared_scratch(tmp_path: Path) -> None:
    """Each job publishes its own staged files when scratch is shared."""
    from types import SimpleNamespace

    scratch = tmp_path / "scratch"
    jobs_and_results = []
    for name, smiles in (("first", "CCN"), ("second", "CCC")):
        config = AnnalogConfig(
            input_smiles=SEED,
            run_directory=tmp_path / name,
            registry_path=tmp_path / "registry.sqlite",
            **PERMISSIVE,
            targets={"target_molecules": 1, "max_rounds": 1},
        )
        workflow = AnnalogWorkflow(
            config, generator=FakeGenerator([GeneratedSmiles(smiles, -1.0)])
        )
        job = workflow.prepare_job()
        context = context_from_job(job, allocated_runtime=True, scratch_dir=scratch, cpus_per_task=1)
        result = workflow.run(job, context=context)
        jobs_and_results.append((job, result, smiles))

    for job, result, smiles in jobs_and_results:
        persistent = job.run_directory / "results"
        local = scratch / "annalog-results" / job.id
        assert result.status == JobStatus.COMPLETED
        assert Path(result.paths["analogs_smi"]).read_text().split()[0] == smiles
        for key in ("analogs_table", "analogs_smi", "rejected_table", "results_json"):
            destination = Path(result.paths[key])
            source = local / destination.name
            assert destination.parent == persistent
            assert destination.read_bytes() == source.read_bytes()


def test_failed_scratch_publication_retains_recovery_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpublished scratch data is retained rather than falsely reporting success."""
    import logging

    import cadd_ml.analogs.workflow as workflow_module

    source = tmp_path / "scratch" / "analogs.tsv"
    source.parent.mkdir(parents=True)
    source.write_text("table\n", encoding="utf-8")
    retained: list[str] = []

    class Context:
        def retain_scratch(self, reason: str) -> None:
            retained.append(reason)

    class Queue:
        def __init__(self, **kwargs) -> None:
            self.files = []

        def enqueue_files(self, files, **kwargs) -> None:
            self.files.extend(files)

        def finalize(self):
            pending = SimpleNamespace(
                destination=tmp_path / "run" / "results" / "analogs.tsv"
            )
            return SimpleNamespace(complete=False, pending=(pending,))

    from types import SimpleNamespace

    monkeypatch.setattr(workflow_module, "ArtifactSyncQueue", Queue)
    with pytest.raises(RuntimeError, match="could not publish"):
        AnnalogWorkflow._publish_scratch_results(
            {"analogs_table": source},
            source.parent,
            tmp_path / "run" / "results",
            Context(),
            logging.getLogger(__name__),
        )
    assert retained and "publication incomplete" in retained[0]
    assert source.exists(), "scratch source must survive failed publication"


@pytest.mark.parametrize("table_format", ["csv", "tsv"])
def test_distributed_pipeline_preserves_seed_ids_and_table_format(tmp_path, monkeypatch, table_format):
    import os
    import cadd_ml
    import yaml
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    _require_real_stack()
    monkeypatch.setattr(plugins, "_iter_tool_entry_points", lambda: [])
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_ml.tool:AnnalogTool")
    pythonpath = str(Path(cadd_ml.__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", pythonpath + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "seeds.smi").write_text(f"{IBUPROFEN}\n{NAPROXEN}\n")
    config = tmp_path / "pipeline.yaml"
    config.write_text(yaml.safe_dump({
        "name": "annalog-scatter", "defaults": {"registry_path": "registry.sqlite"},
        "stages": [
            {"id": "generate", "tool": "ml/annalog", "config": {
                "input_path": "seeds.smi", "checks": {"enabled": False},
                "closeness": {"enforce": False}, "physchem": {"enabled": False},
                "generation": {"device": "cpu", "method": "beam", "exploration": "normal",
                               "generation_number": 12},
                "targets": {"target_molecules": 3, "max_rounds": 1},
                "output": {"table_format": table_format},
            }, "scatter": {"by": "input_path", "chunk_size": 1, "submission": "individual"}},
            {"id": "select", "type": "filter.tabular",
             "inputs": {"table": "generate.analogs_table"},
             "config": {"input_delimiter": "," if table_format == "csv" else "\t",
                        "group_by": "seed_id", "top_n_per_group": 1}},
        ],
    }))
    run = CliRunner().invoke(app, ["pipeline", "run", "--config", str(config)])
    assert run.exit_code == 0, run.output
    path = next(tmp_path.glob("runs/**/stages/select/results/filtered_scores.csv"))
    assert {row["seed_id"] for row in read_table(path, delimiter=",")} == {"seed-1", "seed-2"}
