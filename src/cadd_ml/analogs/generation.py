"""Generator seam for analogue generation.

The workflow talks to ANNalog only through :class:`AnalogGenerator`. Keeping the
heavy implementation behind a protocol means:

* the fast test suite can drive the full funnel with a canned generator, without
  importing torch or loading the 16 MB checkpoint;
* a later migration to an allocated Slurm/GPU worker replaces the implementation
  without touching the round loop or the acceptance funnel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

#: Generation methods accepted by the ANNalog engine.
#:
#: ANNalog's ``SMILESGenerator.generate_smiles`` defaults to ``'C-beam'``, which
#: the engine itself rejects with ``ValueError``; callers must always pass the
#: method explicitly.
GenerationMethod = str

#: Exploration strategies. ``normal`` generates straight from the seed,
#: ``variants`` first builds randomized-SMILES encodings of the seed, and
#: ``recursive`` feeds each round's output back in as the next round's input.
ExplorationMode = str

#: Methods that contain no randomness. Repeating a round with identical
#: parameters reproduces byte-identical output, so convergence requires
#: escalation rather than repetition.
DETERMINISTIC_METHODS: frozenset[str] = frozenset({"beam", "BF-beam"})


@dataclass(frozen=True)
class GenerationRequest:
    """One concrete call into the generator.

    Attributes:
        method: ``beam``, ``BF-beam`` or ``sampling``.
        generation_number: Beam width or sample count. ANNalog also truncates its
            output to this many molecules, so it doubles as an output cap.
        temperature: Sampling temperature; ignored by the beam methods.
        seed: RNG seed; only affects ``sampling``.
        prefix: ``0`` disables prefixing; an ``int`` keeps that many leading
            characters of the seed SMILES; a ``str`` is a literal prefix that
            must match the start of the seed.
        filter_invalid: Drop partially invalid sequences inside the decoder.
        max_length: Decoder length cap; also sizes the positional embeddings.
        exploration: ``normal``, ``variants`` or ``recursive``.
        variant_number: Number of randomized-SMILES encodings for ``variants``.
        loops: Number of rounds for ``recursive``.
        profile_name: Mode-portfolio profile that produced this request, or
            ``None`` when the request has no portfolio profile.
    """

    method: GenerationMethod
    generation_number: int
    temperature: float = 1.2
    seed: int = 42
    prefix: int | str = 0
    filter_invalid: bool = True
    max_length: int = 102
    exploration: ExplorationMode = "normal"
    variant_number: int = 10
    loops: int = 1
    profile_name: str | None = None

    @property
    def is_deterministic(self) -> bool:
        """Whether this request's method ignores the RNG seed."""
        return self.method in DETERMINISTIC_METHODS


@dataclass(frozen=True)
class GeneratedSmiles:
    """One raw generation, exactly as ANNalog produced it.

    ANNalog does not canonicalize, deduplicate structurally, or remove echoes of
    its input; ``smiles`` is therefore the unprocessed decoder output.

    Attributes:
        smiles: Raw generated SMILES.
        score: Cumulative log-probability reported by the decoder. Higher is
            more probable under the model.
        source_encoding: Which encoding of the seed produced this molecule --
            ``seed`` for the seed itself, or the randomized-SMILES variant used.
    """

    smiles: str
    score: float
    source_encoding: str = "seed"


@runtime_checkable
class AnalogGenerator(Protocol):
    """Protocol implemented by anything that can produce analogues."""

    def generate(
        self, seed_smiles: str, request: GenerationRequest
    ) -> list[GeneratedSmiles]:
        """Generate raw analogues for one seed.

        Args:
            seed_smiles: The seed SMILES to generate from.
            request: Resolved generation parameters for this round.

        Returns:
            list[GeneratedSmiles]: Raw, un-canonicalized, un-deduplicated output.
        """
        ...

    def describe(self) -> dict[str, object]:
        """Return provenance for ``metadata.json`` (versions, device, checksums)."""
        ...
