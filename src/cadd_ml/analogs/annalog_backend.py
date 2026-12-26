"""ANNalog-backed implementation of the :class:`AnalogGenerator` protocol.

This module is the only place that imports ANNalog or torch. Everything else in
the tool works against the protocol in :mod:`cadd_ml.analogs.generation`, which
keeps the fast test suite free of heavy dependencies and leaves a clean seam for
a future allocated-worker backend.

Several behaviours here exist to work around specifics of the upstream package:

* ``SMILESGenerator.generate_smiles`` defaults ``generation_method`` to
  ``'C-beam'``, which the decoder itself rejects, so the method is always passed
  explicitly.
* ANNalog's sampling decoder seeds the process-global ``random``, ``numpy`` and
  ``torch`` generators. Every call is wrapped so that global RNG state is
  restored afterwards and the workflow does not leak randomness into its caller.
* ``generate_variants`` draws from the ambient global ``random`` state and emits
  non-isomeric SMILES, so randomized encodings are reimplemented here with a
  dedicated ``random.Random`` and stereochemistry preserved.
* ``recursive_generation_with_beam`` is broken upstream (it forwards a
  ``tokenizer`` keyword the callee does not accept), so recursion is implemented
  here.
* The model vocabulary holds 59 tokens and silently maps anything unknown to
  ``<unk>``; seeds are therefore checked up front.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AnnalogConfig
from .generation import GeneratedSmiles, GenerationRequest

logger = logging.getLogger(__name__)

#: Filenames of the checkpoint and vocabulary bundled with ``annalog``.
CHECKPOINT_FILENAME = "Lev_extended.pt"
VOCAB_FILENAME = "stereo_experiment_vocab_ttf.pkl"

#: Directory inside the installed ``annalog`` package holding both resources.
RESOURCE_PACKAGE = "annalog"
RESOURCE_DIRECTORY = "ckpt_and_vocab"


class AnnalogUnavailableError(RuntimeError):
    """Raised when ANNalog or its resources cannot be loaded."""


@dataclass(frozen=True)
class ResolvedResources:
    """Concrete filesystem locations of the model resources."""

    checkpoint: Path
    vocab: Path
    source: str


def resolve_resources(config: AnnalogConfig, stack: ExitStack) -> ResolvedResources:
    """Locate the model checkpoint and vocabulary.

    Explicit paths win, then ``resources_dir``, then the files bundled with the
    installed ``annalog`` distribution. Bundled resources are materialized
    through ``importlib.resources`` inside ``stack``, so they stay valid for as
    long as the backend lives.

    Args:
        config: Tool configuration.
        stack: Exit stack owning any temporary extraction.

    Returns:
        ResolvedResources: Existing checkpoint and vocabulary paths.

    Raises:
        AnnalogUnavailableError: If a configured path is missing or the bundled
            resources cannot be located.
    """
    settings = config.generation

    if settings.checkpoint_path is not None and settings.vocab_path is not None:
        checkpoint = Path(settings.checkpoint_path)
        vocab = Path(settings.vocab_path)
        source = "explicit"
    elif settings.resources_dir is not None:
        directory = Path(settings.resources_dir)
        checkpoint = Path(settings.checkpoint_path or directory / CHECKPOINT_FILENAME)
        vocab = Path(settings.vocab_path or directory / VOCAB_FILENAME)
        source = f"resources_dir:{directory}"
    elif settings.checkpoint_path is not None or settings.vocab_path is not None:
        raise AnnalogUnavailableError(
            "Set generation.checkpoint_path and generation.vocab_path together, "
            "or use generation.resources_dir, or leave both unset to use the "
            "files bundled with the installed annalog package."
        )
    else:
        from importlib.resources import as_file, files

        try:
            resource_root = files(RESOURCE_PACKAGE) / RESOURCE_DIRECTORY
            checkpoint = stack.enter_context(
                as_file(resource_root / CHECKPOINT_FILENAME)
            )
            vocab = stack.enter_context(as_file(resource_root / VOCAB_FILENAME))
        except (ImportError, ModuleNotFoundError, FileNotFoundError) as exc:
            raise AnnalogUnavailableError(
                "Could not locate the ANNalog model resources. Install the "
                "'annalog' package, or point generation.resources_dir at a "
                f"directory containing {CHECKPOINT_FILENAME} and {VOCAB_FILENAME}."
            ) from exc
        source = "bundled"

    for label, path in (("checkpoint", checkpoint), ("vocabulary", vocab)):
        if not path.exists():
            raise AnnalogUnavailableError(
                f"ANNalog {label} not found at {path}. Check "
                "generation.resources_dir / generation.checkpoint_path / "
                "generation.vocab_path."
            )
    return ResolvedResources(checkpoint=checkpoint, vocab=vocab, source=source)


def verify_bundled(resources: ResolvedResources) -> None:
    """Verify the pair shipped in the supported ANNalog 1.0.6 wheel."""
    if (resources.source != "bundled" or
            checksum(resources.checkpoint) != "9e22e755b5d47da3c678bc19073e4f4af12ae061c91a7e5382cea67e30fad97b" or
            checksum(resources.vocab) != "4e0330ab3a7e17a99296c69b0cde6132d589ed8d7ce644ea86839705bf00d6ea"):
        raise AnnalogUnavailableError("Install the original ANNalog 1.0.6 checkpoint and vocabulary")


def resolve_device(requested: str | None) -> str:
    """Resolve the torch device actually used.

    ANNalog silently falls back to CPU when CUDA is requested but unavailable,
    so the resolved value is computed here and recorded in the run metadata
    rather than assumed.

    Args:
        requested: ``"cpu"``, ``"cuda"`` or ``None`` for automatic selection.

    Returns:
        str: ``"cpu"`` or ``"cuda"``.
    """
    import torch

    available = bool(torch.cuda.is_available())
    if requested is None:
        return "cuda" if available else "cpu"
    if requested == "cuda" and not available:
        logger.warning(
            "generation.device='cuda' requested but CUDA is unavailable; using CPU"
        )
        return "cpu"
    return requested


def checksum(path: Path) -> str:
    """Return the SHA-256 of a file, for provenance.

    Args:
        path: File to hash.

    Returns:
        str: Hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _RngGuard:
    """Context manager restoring process-global RNG state on exit.

    ANNalog's sampling decoder calls ``set_global_seed``, which reseeds the
    ``random``, ``numpy`` and ``torch`` generators for the whole process. Without
    this guard a generation call would silently perturb any other seeded
    randomness in the same process.
    """

    def __enter__(self) -> _RngGuard:  # noqa: PYI034 -- Python 3.10 has no typing.Self
        import numpy as np
        import torch

        self._python = random.getstate()
        self._numpy = np.random.get_state()
        self._torch = torch.get_rng_state()
        self._cuda = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        return self

    def __exit__(self, *_exc: object) -> None:
        import numpy as np
        import torch

        random.setstate(self._python)
        np.random.set_state(self._numpy)
        torch.set_rng_state(self._torch)
        if self._cuda is not None:
            torch.cuda.set_rng_state_all(self._cuda)


def randomized_smiles(smiles: str, count: int, seed: int) -> list[str]:
    """Build randomized SMILES encodings of one molecule.

    Reimplemented rather than reusing ``generate_variants`` because the upstream
    helper draws from the ambient global ``random`` state (so it is not
    reproducible) and writes non-isomeric SMILES (so stereochemistry is lost,
    even though the model's vocabulary contains stereo tokens).

    Encoding collisions are possible, so fewer than ``count`` variants may be
    returned.

    Args:
        smiles: The molecule to re-encode.
        count: Number of attempts.
        seed: Seed for the dedicated RNG, making the set reproducible.

    Returns:
        list[str]: Distinct encodings, excluding the input spelling.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    rng = random.Random(seed)
    indices = list(range(mol.GetNumAtoms()))
    seen: dict[str, None] = {}
    for _ in range(count):
        rng.shuffle(indices)
        renumbered = Chem.rdmolops.RenumberAtoms(mol, indices)
        variant = Chem.MolToSmiles(renumbered, canonical=False, isomericSmiles=True)
        if variant and variant != smiles:
            seen.setdefault(variant, None)
    return list(seen)


def unknown_tokens(smiles: str, vocabulary: Iterable[str]) -> list[str]:
    """Return the tokens of ``smiles`` that the model vocabulary lacks.

    Args:
        smiles: A SMILES string.
        vocabulary: Known token strings.

    Returns:
        list[str]: Distinct unknown tokens, in order of first appearance.
    """
    from annalog.model_files import vocabulary as annalog_vocabulary

    known = set(vocabulary)
    tokens = annalog_vocabulary.SMILESTokenizer().tokenize(smiles)
    missing: dict[str, None] = {}
    for token in tokens:
        if token not in known:
            missing.setdefault(token, None)
    return list(missing)


def resolve_num_workers(configured: int, context: Any | None = None) -> int:
    """Resolve the CPU budget for generation.

    Mirrors the ``num_workers`` convention used elsewhere in CADDForge
    (``caddforge-docking``'s iDockYa workflow): an explicit positive value wins,
    ``0`` auto-detects from the allocated runtime's ``cpus_per_task``, and a bare
    local run falls back to one core.

    Args:
        configured: The configured ``num_workers`` value.
        context: Optional backend runtime context.

    Returns:
        int: The number of cores this job may use, at least 1.
    """
    if context is not None and getattr(context, "allocated_runtime", False):
        allocation = max(1, int(context.cpus_per_task))
        if configured > allocation:
            raise ValueError(f"ANNalog requested {configured} workers for a {allocation}-CPU allocation")
        return configured or allocation
    return configured or 1


class _CpuBudgetGuard:
    """Temporarily apply a job CPU budget and restore mutable process state.

    Torch's inter-op pool is process-global and cannot be reliably reset after
    initialization. This guard intentionally does not alter it; it constrains
    Torch intra-op work plus the BLAS/OpenMP environment, all of which can be
    restored when the job-owned backend closes.
    """

    _VARIABLES = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )

    def __init__(self, num_workers: int) -> None:
        self.budget = max(1, int(num_workers))
        self._environment: dict[str, str | None] = {}
        self._torch: Any | None = None
        self._torch_threads: int | None = None
        self._torch_interop_threads: int | None = None
        self._applied = False

    @property
    def torch_threads(self) -> int | None:
        """Torch intra-op threads after application."""
        return self.budget if self._applied else None

    @property
    def torch_interop_threads(self) -> int | None:
        """Inherited Torch inter-op thread count; never mutated by this guard."""
        return self._torch_interop_threads

    def apply(self) -> int:
        """Apply the budget and return the resolved worker count."""
        if self._applied:
            return self.budget

        import torch

        self._environment = {
            variable: os.environ.get(variable) for variable in self._VARIABLES
        }
        self._torch = torch
        self._torch_threads = torch.get_num_threads()
        self._torch_interop_threads = torch.get_num_interop_threads()
        for variable in self._VARIABLES:
            os.environ[variable] = str(self.budget)
        torch.set_num_threads(self.budget)
        self._applied = True
        return self.budget

    def close(self) -> None:
        """Restore environment variables and Torch intra-op threads exactly once."""
        if not self._applied:
            return
        for variable, previous in self._environment.items():
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
        if self._torch is not None and self._torch_threads is not None:
            try:
                self._torch.set_num_threads(self._torch_threads)
            except RuntimeError as exc:  # pragma: no cover - Torch runtime state
                logger.warning("Could not restore Torch intra-op thread count: %s", exc)
        self._applied = False


def _allocate_budget(total: int, branches: int) -> list[int]:
    """Split a non-negative total exactly across ordered branches.

    The returned values sum to ``total``. Zero-budget branches are deliberately
    retained in the result so callers can preserve deterministic input ordering
    while skipping their decoder calls.
    """
    if total < 0:
        raise ValueError("total generation budget must be non-negative")
    if branches < 1:
        raise ValueError("at least one generation branch is required")
    base, remainder = divmod(total, branches)
    return [base + (1 if index < remainder else 0) for index in range(branches)]


def _validate_request(seed_smiles: str, request: GenerationRequest) -> None:
    """Reject unsupported request combinations before loading the model.

    A literal prefix names characters in the original input string. Randomized
    and recursive inputs have different spellings, so forwarding that literal
    makes upstream ANNalog fail its own prefix-start validation. An integer
    prefix remains valid because it means an input-local character count.
    """
    if request.generation_number < 1:
        raise ValueError("generation_number must be at least 1")
    if request.loops < 1:
        raise ValueError("loops must be at least 1")
    if isinstance(request.prefix, bool) or (
        isinstance(request.prefix, int) and request.prefix < 0
    ):
        raise ValueError(
            "generation.prefix must be a non-negative integer, string, or 0"
        )
    if isinstance(request.prefix, str) and request.prefix:
        if not seed_smiles.startswith(request.prefix):
            raise ValueError(
                f"Literal generation.prefix {request.prefix!r} does not match "
                "the beginning of the seed SMILES."
            )
        if request.exploration != "normal":
            raise ValueError(
                "A literal generation.prefix is only supported with "
                "generation.exploration='normal'. Randomized or recursive "
                "SMILES have a different spelling; use an integer prefix or set "
                "exploration: normal."
            )


class AnnalogBackendGenerator:
    """Generate analogues with the installed ANNalog model.

    The handler loads a 16 MB checkpoint and builds the transformer eagerly, so
    one instance is created per job and reused across every seed and round.
    """

    def __init__(self, config: AnnalogConfig, context: Any | None = None) -> None:
        """Initialize the backend.

        Args:
            config: Tool configuration.
            context: Optional backend runtime context, used to auto-detect the
                CPU budget when ``generation.num_workers`` is 0.
        """
        self.config = config
        self._context = context
        self._stack = ExitStack()
        self._cpu_budget: _CpuBudgetGuard | None = None
        self._closed = False
        self._resources: ResolvedResources | None = None
        self._generator: Any | None = None
        self._device: str | None = None
        self._num_workers: int | None = None
        self._vocabulary: set[str] = set()
        self._checked_seeds: set[str] = set()

    @property
    def num_workers(self) -> int:
        """Resolved CPU budget for this job.

        Exposed so downstream stages can share the same budget rather than
        re-deriving it. Returns 1 until the generator has been loaded.
        """
        return self._num_workers or 1

    def _ensure_loaded(self) -> Any:
        """Build and cache the ANNalog generator.

        Returns:
            Any: A ``SMILESGenerator`` bound to the loaded model.

        Raises:
            AnnalogUnavailableError: If ANNalog or torch cannot be imported.
        """
        if self._generator is not None:
            return self._generator
        if self._closed:
            raise RuntimeError("ANNalog backend is closed and cannot be reused")

        self._cpu_budget = _CpuBudgetGuard(
            resolve_num_workers(self.config.generation.num_workers, self._context)
        )
        try:
            # Applied before the model is built so the thread pools are created
            # inside the job budget rather than resized afterwards.
            self._num_workers = self._cpu_budget.apply()
            from annalog.model_handler import SMILESModelHandler
            from annalog.SMILES_generator import SMILESGenerator

            self._resources = resolve_resources(self.config, self._stack)
            if self._resources.source == "bundled":
                verify_bundled(self._resources)
            self._device = resolve_device(self.config.generation.device)
            logger.info(
                "Loading ANNalog model from %s on %s with %s core(s)",
                self._resources.checkpoint,
                self._device,
                self._num_workers,
            )
            handler = SMILESModelHandler(
                src_vocab_path=str(self._resources.vocab),
                trg_vocab_path=str(self._resources.vocab),
                model_path=str(self._resources.checkpoint),
                device=self._device,
                max_length=self.config.generation.max_length,
            )
            self._vocabulary = set(handler.SRC.vocab.itos)
            self._generator = SMILESGenerator(handler)
            return self._generator
        except ImportError as exc:
            self.close()
            raise AnnalogUnavailableError(
                "The 'annalog' package (and its torch dependency) is required to "
                "generate analogues. Install caddforge-ml[annalog], or pass "
                "an explicit generator to AnnalogWorkflow."
            ) from exc
        except Exception:
            self.close()
            raise

    def _preflight(self, seed_smiles: str) -> None:
        """Warn about, or reject, seeds the vocabulary cannot represent.

        The vocabulary has 59 tokens and no entries for phosphorus, iodine or
        boron; unknown tokens are silently mapped to ``<unk>``, which degrades
        generation without any error. A seed whose every token is unknown cannot
        produce meaningful output at all.

        Args:
            seed_smiles: The seed SMILES.

        Raises:
            ValueError: If no token of the seed is in the vocabulary.
        """
        if seed_smiles in self._checked_seeds:
            return
        self._checked_seeds.add(seed_smiles)

        missing = unknown_tokens(seed_smiles, self._vocabulary)
        if not missing:
            return

        from annalog.model_files import vocabulary as annalog_vocabulary

        total = len(annalog_vocabulary.SMILESTokenizer().tokenize(seed_smiles))
        if len(missing) >= total:
            raise ValueError(
                f"Seed {seed_smiles!r} contains no token the ANNalog vocabulary "
                f"knows (unknown: {', '.join(missing)}). The model cannot "
                "represent this molecule."
            )
        logger.warning(
            "Seed %s contains %s token(s) outside the ANNalog vocabulary (%s); "
            "these are mapped to <unk> and will degrade generation quality",
            seed_smiles,
            len(missing),
            ", ".join(missing),
        )

    def generate(
        self, seed_smiles: str, request: GenerationRequest
    ) -> list[GeneratedSmiles]:
        """Generate raw analogues for one seed.

        Args:
            seed_smiles: Seed SMILES.
            request: Resolved generation parameters.

        Returns:
            list[GeneratedSmiles]: Raw generator output, un-canonicalized and
                un-deduplicated.
        """
        _validate_request(seed_smiles, request)
        generator = self._ensure_loaded()
        self._preflight(seed_smiles)

        if request.exploration == "variants":
            return self._generate_variants(generator, seed_smiles, request)
        if request.exploration == "recursive":
            return self._generate_recursive(generator, seed_smiles, request)
        return self._generate_once(generator, seed_smiles, request, encoding="seed")

    def _generate_once(
        self,
        generator: Any,
        smiles: str,
        request: GenerationRequest,
        encoding: str,
    ) -> list[GeneratedSmiles]:
        """Run a single decode pass, isolating global RNG state."""
        with _RngGuard():
            raw = generator.generate_smiles(
                input_smiles=smiles,
                generation_number=request.generation_number,
                generation_method=request.method,
                temperature=request.temperature,
                prefix=request.prefix,
                filter_invalid=request.filter_invalid,
                seed=request.seed,
            )
        # ANNalog normally respects generation_number, but this boundary is the
        # contract owner. Defensively truncate a future/upstream over-return.
        return [
            GeneratedSmiles(
                smiles=str(item[0]), score=float(item[1]), source_encoding=encoding
            )
            for item in list(raw)[: request.generation_number]
        ]

    def _generate_variants(
        self, generator: Any, seed_smiles: str, request: GenerationRequest
    ) -> list[GeneratedSmiles]:
        """Generate from randomized encodings without exceeding the total cap."""
        encodings = [seed_smiles]
        encodings.extend(
            randomized_smiles(seed_smiles, request.variant_number, request.seed)
        )
        results: list[GeneratedSmiles] = []
        for index, (encoding, budget) in enumerate(
            zip(encodings, _allocate_budget(request.generation_number, len(encodings)))
        ):
            if budget == 0:
                continue
            scoped = GenerationRequest(
                method=request.method,
                generation_number=budget,
                temperature=request.temperature,
                seed=request.seed + index,
                prefix=request.prefix,
                filter_invalid=request.filter_invalid,
                max_length=request.max_length,
                exploration="normal",
                variant_number=request.variant_number,
                loops=1,
                profile_name=request.profile_name,
            )
            label = "seed" if index == 0 else f"variant-{index}"
            results.extend(self._generate_once(generator, encoding, scoped, label))
        return results[: request.generation_number]

    def _generate_recursive(
        self, generator: Any, seed_smiles: str, request: GenerationRequest
    ) -> list[GeneratedSmiles]:
        """Explore recursive descendants within one exact total output budget."""
        remaining = request.generation_number
        frontier = [seed_smiles]
        results: list[GeneratedSmiles] = []

        for depth in range(request.loops):
            if not frontier or remaining == 0:
                break
            # Reserve a fair share for subsequent recursion depths. Any unused
            # share from a short decoder response remains available later.
            depths_left = request.loops - depth
            depth_budget = (remaining + depths_left - 1) // depths_left
            next_frontier: list[str] = []
            allocations = _allocate_budget(depth_budget, len(frontier))
            for index, (parent, budget) in enumerate(zip(frontier, allocations)):
                if budget == 0 or remaining == 0:
                    continue
                scoped = GenerationRequest(
                    method=request.method,
                    generation_number=budget,
                    temperature=request.temperature,
                    seed=request.seed + depth * 1000 + index,
                    prefix=request.prefix,
                    filter_invalid=request.filter_invalid,
                    max_length=request.max_length,
                    exploration="normal",
                    variant_number=request.variant_number,
                    loops=1,
                    profile_name=request.profile_name,
                )
                label = "seed" if depth == 0 else f"recursion-{depth}"
                produced = self._generate_once(generator, parent, scoped, label)
                # _generate_once has the same defensive cap, but slice again at
                # this fan-out boundary so monkeypatched/custom implementations
                # cannot violate the parent request contract.
                produced = produced[: min(budget, remaining)]
                results.extend(produced)
                remaining -= len(produced)
                next_frontier.extend(item.smiles for item in produced)
            frontier = next_frontier
        return results[: request.generation_number]

    def describe(self) -> dict[str, object]:
        """Return provenance for ``metadata.json`` and the run record."""
        from importlib.metadata import PackageNotFoundError, version

        payload: dict[str, object] = {"backend": "annalog"}
        try:
            payload["annalog_version"] = version("annalog")
        except PackageNotFoundError:
            payload["annalog_version"] = None
        try:
            import torch

            payload["torch_version"] = torch.__version__
        except ImportError:
            payload["torch_version"] = None

        payload["device"] = self._device
        payload["num_workers"] = self._num_workers
        if self._cpu_budget is not None:
            payload["torch_num_threads"] = self._cpu_budget.torch_threads
            payload["torch_interop_threads"] = self._cpu_budget.torch_interop_threads
        if self._resources is not None:
            payload["checkpoint"] = str(self._resources.checkpoint)
            payload["vocab"] = str(self._resources.vocab)
            payload["resource_source"] = self._resources.source
            try:
                payload["checkpoint_sha256"] = checksum(self._resources.checkpoint)
                payload["vocabulary_sha256"] = checksum(self._resources.vocab)
            except OSError:  # pragma: no cover - provenance is best-effort
                payload["checkpoint_sha256"] = None
        payload["vocabulary_size"] = len(self._vocabulary) or None
        return payload

    def close(self) -> None:
        """Release job-owned resources and restore mutable process state.

        Cleanup is idempotent and warnings do not invalidate scientific output:
        a result already verified and written remains valid if a temporary-file
        deletion fails.
        """
        if self._closed:
            return
        self._closed = True
        self._generator = None
        self._resources = None
        self._vocabulary.clear()
        try:
            self._stack.close()
        except OSError as exc:  # pragma: no cover - platform cleanup failure
            logger.warning("ANNalog resource cleanup failed: %s", exc)
        finally:
            if self._cpu_budget is not None:
                self._cpu_budget.close()
                self._cpu_budget = None
