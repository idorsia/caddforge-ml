"""RDKit physicochemical descriptors and multi-parameter (MPO) scoring.

This is a self-contained, RDKit-only implementation. The configuration schema
deliberately mirrors the desirability/hard-limit/profile shape used elsewhere in
the CADD tooling so profiles remain interchangeable, but nothing here depends on
OpenChemLib, a JVM, or an idcode round-trip.

Scoring guarantees
------------------
* every desirability is in ``[0, 1]`` and the aggregate is clamped to ``[0, 1]``;
* a hard-limit violation forces ``(0.0, False)``;
* a missing required property forces ``(0.0, False)`` and names the property;
* ``weighted_sum`` is the weight-normalized sum of desirabilities;
* ``weighted_geomean`` is the weighted geometric mean and scores 0 when any term
  is 0, making each term effectively mandatory;
* the pass flag is true only when no veto applied and the score reaches the
  profile's threshold.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from .config import DesirabilitySpec, MpoProfile

logger = logging.getLogger(__name__)

#: Descriptor names computed for every accepted molecule, in report order.
DESCRIPTOR_NAMES: tuple[str, ...] = (
    "mw",
    "clogp",
    "tpsa",
    "hbd",
    "hba",
    "rot_bonds",
    "heavy_atoms",
    "aromatic_rings",
)


def compute_descriptors(mol: Any) -> dict[str, float]:
    """Compute the physicochemical descriptor set for one molecule.

    Args:
        mol: An RDKit molecule.

    Returns:
        dict[str, float]: Descriptor values keyed by the names in
            :data:`DESCRIPTOR_NAMES`.
    """
    return {
        "mw": float(Descriptors.MolWt(mol)),  # type: ignore[attr-defined]
        "clogp": float(Crippen.MolLogP(mol)),  # type: ignore[attr-defined]
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": float(rdMolDescriptors.CalcNumHBA(mol)),
        "rot_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
    }


def desirability(value: float | None, spec: DesirabilitySpec) -> float:
    """Map one property value onto a desirability in ``[0, 1]``.

    Args:
        value: The property value, or ``None`` when unavailable.
        spec: The desirability specification.

    Returns:
        float: Desirability in ``[0, 1]``; ``None`` and ``NaN`` map to 0.

    Raises:
        ValueError: If the spec type is unknown.
    """
    if value is None:
        return 0.0
    if isinstance(value, float) and math.isnan(value):
        return 0.0

    params = spec.params

    if spec.type == "linear":
        x0, x1 = params[0], params[1]
        if x0 == x1:
            return 1.0 if value == x0 else 0.0
        fraction = (value - x0) / (x1 - x0)
        if spec.direction == "higher_better":
            return float(min(1.0, max(0.0, fraction)))
        return float(min(1.0, max(0.0, 1.0 - fraction)))

    if spec.type == "hump":
        a, b, c, d = params[0], params[1], params[2], params[3]
        if value <= a or value >= d:
            return 0.0
        if b <= value <= c:
            return 1.0
        if a < value < b:
            return float((value - a) / (b - a)) if b != a else 1.0
        return float((d - value) / (d - c)) if d != c else 1.0

    if spec.type == "step":
        threshold = params[0]
        direction = params[1] if len(params) > 1 else 1.0
        good = value >= threshold if direction >= 0 else value <= threshold
        return 1.0 if good else 0.0

    raise ValueError(f"Unknown desirability type {spec.type!r}")


@dataclass(frozen=True)
class ScoreResult:
    """Outcome of scoring one molecule against a profile.

    Attributes:
        score: Aggregate desirability in ``[0, 1]``; 0 when vetoed.
        passed: Whether the molecule may be reported.
        veto: ``None`` when no veto applied, otherwise a short reason code.
        detail: Human-readable explanation, empty when nothing is wrong.
        desirabilities: Per-property desirability, for diagnostics.
    """

    score: float
    passed: bool
    veto: str | None = None
    detail: str = ""
    desirabilities: Mapping[str, float] = field(default_factory=dict)
    scored: bool = True
    """Whether an aggregate was actually computed.

    False when the profile defines no desirability term at all -- for instance
    with physicochemical scoring disabled and no check configured as a gate. In
    that case there is nothing to score, so no threshold is applied and no
    misleading number is reported.
    """


class MpoScorer:
    """Scores molecules against a single :class:`MpoProfile`."""

    def __init__(self, profile: MpoProfile, pass_threshold: float) -> None:
        """Initialize the scorer.

        Args:
            profile: The scoring profile.
            pass_threshold: Resolved threshold, since the profile's own value may
                be left unset for the selected mode to fill.
        """
        self.profile = profile
        self.pass_threshold = pass_threshold

    def evaluate(self, properties: Mapping[str, float | None]) -> ScoreResult:
        """Score one molecule.

        Args:
            properties: Property values keyed by name.

        Returns:
            ScoreResult: The score, pass flag and any veto.
        """
        veto = self.check_hard_limits(properties)
        if veto is not None:
            return veto

        if not self.profile.properties:
            # No desirability term is configured, so there is nothing to score
            # and nothing to gate on.
            return ScoreResult(score=0.0, passed=True, scored=False)

        desirabilities: dict[str, float] = {}
        weights: list[float] = []
        values: list[float] = []
        for name, spec in self.profile.properties.items():
            value = desirability(properties.get(name), spec)
            desirabilities[name] = value
            weights.append(spec.weight)
            values.append(value)

        score = _aggregate(self.profile.aggregation, values, weights)
        passed = score >= self.pass_threshold
        detail = (
            ""
            if passed
            else f"mpo_score {score:.3f} below pass_threshold {self.pass_threshold:.3f}"
        )
        return ScoreResult(
            score=score,
            passed=passed,
            veto=None if passed else "threshold",
            detail=detail,
            desirabilities=desirabilities,
        )

    def check_hard_limits(
        self,
        properties: Mapping[str, float | None],
        names: Iterable[str] | None = None,
    ) -> ScoreResult | None:
        """Check hard limits and required-property presence.

        Checking is scoped so the funnel can veto on cheap descriptors before
        running the expensive precedent checks, and still veto on check-derived
        limits afterwards.

        Args:
            properties: Property values keyed by name.
            names: Restrict checking to these property names. ``None`` checks
                every property the profile references.

        Returns:
            ScoreResult | None: A veto result, or ``None`` when nothing failed.
        """
        if names is None:
            scope = self.profile.required_properties()
        else:
            scope = set(names) & self.profile.required_properties()

        missing = sorted(
            name
            for name in scope
            if name in self.profile.required_properties()
            and properties.get(name) is None
        )
        if missing:
            noun = "property" if len(missing) == 1 else "properties"
            return ScoreResult(
                score=0.0,
                passed=False,
                veto="missing",
                detail=f"missing required {noun}: {', '.join(missing)}",
            )

        for name in sorted(scope & set(self.profile.hard_limits)):
            limit = self.profile.hard_limits[name]
            value = properties.get(name)
            if value is None:
                return ScoreResult(
                    score=0.0,
                    passed=False,
                    veto="hard_limit",
                    detail=f"{name} is unavailable but hard-limited",
                )
            if limit.min is not None and value < limit.min:
                return ScoreResult(
                    score=0.0,
                    passed=False,
                    veto="hard_limit",
                    detail=f"{name}={_fmt(value)} below hard minimum {_fmt(limit.min)}",
                )
            if limit.max is not None and value > limit.max:
                return ScoreResult(
                    score=0.0,
                    passed=False,
                    veto="hard_limit",
                    detail=f"{name}={_fmt(value)} above hard maximum {_fmt(limit.max)}",
                )
        return None


def _aggregate(mode: str, values: list[float], weights: list[float]) -> float:
    """Combine weighted desirabilities into a single clamped score."""
    if not values:
        return 0.0
    total_weight = sum(weights)
    if total_weight <= 0:
        return 0.0
    if mode == "weighted_sum":
        score = sum(w * d for w, d in zip(weights, values)) / total_weight
    else:  # weighted_geomean
        if any(d <= 0 for d in values):
            return 0.0
        log_sum = sum(w * math.log(d) for w, d in zip(weights, values))
        score = math.exp(log_sum / total_weight)
    return float(min(1.0, max(0.0, score)))


def _fmt(value: float) -> str:
    """Format a numeric bound compactly for error messages."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.4g}"
