"""Precedent checks, the severe-alert gate, and their translation into MPO terms.

Two independent signals are combined here.

``chembl-gen-check`` answers whether a structure's Murcko scaffold, generic
skeleton and ring systems already appear in ChEMBL (literature medicinal
chemistry) or SureChEMBL (patent literature), counts ChEMBL structural alerts,
and runs LACAN to flag bonds whose atom environments are essentially unseen in
the reference database. Note the polarity: ``True`` means *already present*, so
it reads as precedent for close-analogue work and as a lack of novelty for
exploratory work.

Its ``check_structural_alerts`` returns only a count, which cannot express
*which* alerts fired. The severe-alert gate is therefore a separate RDKit
``FilterCatalog`` with a configurable catalog selection plus extra SMARTS, while
the count stays available as a reported or softly scored column.

Every gating decision ends up as a term in the single MPO profile rather than as
bespoke branching: ``gate`` becomes a hard limit, ``soft_gate`` becomes a
weighted desirability term that can push a molecule below the pass threshold.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .config import (
    AnnalogConfig,
    CheckSettings,
    DesirabilitySpec,
    HardLimit,
    MpoProfile,
)
from .postprocess import RejectionReason
from .presets import ResolvedFilters

logger = logging.getLogger(__name__)

#: Checks whose boolean result means "has precedent in the reference database".
PRECEDENT_CHECKS: tuple[str, ...] = ("scaffold", "skeleton", "ring_systems")

#: Extra report columns contributed by the severe-alert check.
#:
#: ``severe_alerts`` is the value that gates and scores; which count it carries
#: depends on ``checks.severe_alerts_mode``. In the default ``seed_relative``
#: mode it is the number of alerts the molecule has that its seed did not, so an
#: inherited liability does not penalise analogues. In ``absolute`` mode it is
#: every alert on the molecule, which is what designing an alert *out* requires.
#: The total, inherited and newly introduced counts are reported in both modes.
SEVERE_ALERT_COLUMNS: tuple[str, ...] = (
    "severe_alerts",
    "severe_alerts_total",
    "severe_alerts_inherited",
    "severe_alerts_new",
)

#: Property name used in the MPO namespace for each check.
PROPERTY_NAMES: dict[str, str] = {
    "scaffold": "scaffold_known",
    "skeleton": "skeleton_known",
    "ring_systems": "ring_systems_known",
    "structural_alerts": "structural_alerts",
    "severe_alerts": "severe_alerts",
    "lacan": "lacan",
}

#: Rejection reason raised when a check's ``gate`` action vetoes a molecule.
VETO_REASONS: dict[str, str] = {
    "scaffold": RejectionReason.RING_SYSTEMS,
    "skeleton": RejectionReason.RING_SYSTEMS,
    "ring_systems": RejectionReason.RING_SYSTEMS,
    "structural_alerts": RejectionReason.SEVERE_ALERTS,
    "severe_alerts": RejectionReason.SEVERE_ALERTS,
    "lacan": RejectionReason.LACAN,
}

#: Hard limits applied by a ``gate`` action, keyed by check name.
_GATE_LIMITS: dict[str, HardLimit] = {
    "scaffold": HardLimit(min=1.0),
    "skeleton": HardLimit(min=1.0),
    "ring_systems": HardLimit(min=1.0),
    "structural_alerts": HardLimit(max=0.0),
    "severe_alerts": HardLimit(max=0.0),
    "lacan": HardLimit(min=1.0),
}

#: Desirability terms applied by a ``soft_gate`` action, keyed by check name.
#:
#: ``ring_systems`` carries weight 2.0 against the six physchem terms at weight
#: 1.0. With the level-1 pass threshold of 0.60 this is a genuine soft gate: an
#: unprecedented ring system survives when everything else is perfect
#: (6/8 = 0.75) but not when combined with mediocre physchem (4/8 = 0.50).
_SOFT_GATE_SPECS: dict[str, DesirabilitySpec] = {
    "scaffold": DesirabilitySpec(weight=2.0, type="step", params=[1.0, 1.0]),
    "skeleton": DesirabilitySpec(weight=2.0, type="step", params=[1.0, 1.0]),
    "ring_systems": DesirabilitySpec(weight=2.0, type="step", params=[1.0, 1.0]),
    "structural_alerts": DesirabilitySpec(
        weight=1.0, type="linear", params=[0.0, 3.0], direction="lower_better"
    ),
    "severe_alerts": DesirabilitySpec(
        weight=1.0, type="linear", params=[0.0, 2.0], direction="lower_better"
    ),
    "lacan": DesirabilitySpec(weight=1.0, type="step", params=[1.0, 1.0]),
}


@dataclass
class CheckOutcome:
    """Per-molecule check results and any veto they imply."""

    columns: dict[str, Any] = field(default_factory=dict)
    properties: dict[str, float] = field(default_factory=dict)
    veto_reason: str | None = None
    veto_detail: str = ""


@runtime_checkable
class MoleculeChecker(Protocol):
    """Protocol for anything that evaluates precedent checks."""

    def evaluate(
        self, mol: Any, canonical_smiles: str, seed: Any | None = None
    ) -> CheckOutcome:
        """Evaluate one molecule, optionally relative to its seed."""
        ...

    def column_names(self) -> list[str]:
        """Return the report columns this checker contributes, in order."""
        ...

    def flag_names(self) -> list[str]:
        """Return the flag columns this checker contributes."""
        ...

    def describe(self) -> dict[str, Any]:
        """Return provenance for the run record."""
        ...


class SevereAlertFilter:
    """Counts severe structural alerts using RDKit filter catalogs."""

    def __init__(self, catalogs: list[str], extra_smarts: list[str]) -> None:
        """Build the filter.

        Args:
            catalogs: RDKit ``FilterCatalogs`` names.
            extra_smarts: Additional SMARTS treated as severe alerts.

        Raises:
            ValueError: If a catalog name or SMARTS pattern is invalid.
        """
        from rdkit import Chem
        from rdkit.Chem import FilterCatalog

        available = {
            name
            for name in dir(FilterCatalog.FilterCatalogParams.FilterCatalogs)
            if name.isupper() or name.startswith(("PAINS", "CHEMBL"))
        }
        params = FilterCatalog.FilterCatalogParams()
        for name in catalogs:
            if name not in available:
                raise ValueError(
                    f"Unknown RDKit filter catalog {name!r}. Available: "
                    + ", ".join(sorted(available))
                )
            params.AddCatalog(
                getattr(FilterCatalog.FilterCatalogParams.FilterCatalogs, name)
            )
        self._catalog = FilterCatalog.FilterCatalog(params) if catalogs else None
        self._catalog_names = list(catalogs)

        self._patterns = []
        for smarts in extra_smarts:
            pattern = Chem.MolFromSmarts(smarts)
            if pattern is None:
                raise ValueError(
                    f"Invalid SMARTS in checks.severe_alert_smarts: {smarts!r}"
                )
            self._patterns.append((smarts, pattern))

    def alert_counts(self, mol: Any) -> Counter[str]:
        """Return a count of matched alerts keyed by alert name.

        Counting per name rather than in total lets a caller distinguish an
        alert a molecule inherited from its seed from one it introduced, and
        also catches a second copy of an inherited alert.

        Args:
            mol: An RDKit molecule.

        Returns:
            Counter[str]: Alert name to number of matches.
        """
        counts: Counter[str] = Counter()
        if self._catalog is not None:
            for match in self._catalog.GetMatches(mol):
                counts[match.GetDescription()] += 1
        for smarts, pattern in self._patterns:
            hits = len(mol.GetSubstructMatches(pattern))
            if hits:
                counts[f"smarts:{smarts}"] += hits
        return counts

    def count(self, mol: Any) -> int:
        """Return the total number of severe alerts matched.

        Args:
            mol: An RDKit molecule.

        Returns:
            int: Total matches across catalogs and extra SMARTS.
        """
        return sum(self.alert_counts(mol).values())

    def describe(self) -> dict[str, Any]:
        """Return the active catalogs and extra patterns."""
        return {
            "catalogs": self._catalog_names,
            "extra_smarts": [smarts for smarts, _ in self._patterns],
        }


class PrecedentChecker:
    """Runs ``chembl-gen-check`` plus the severe-alert filter for one job.

    Both the MolBloom database and the filter catalogs are expensive to build,
    so one instance is created per job and reused across every molecule. A
    failure on a single molecule is isolated into empty columns and a warning
    rather than failing the job, mirroring ANNalog's own behaviour.
    """

    def __init__(
        self,
        settings: CheckSettings,
        actions: dict[str, str],
        *,
        checker: Any | None = None,
        alert_filter: SevereAlertFilter | None = None,
    ) -> None:
        """Initialize the checker.

        Args:
            settings: Check configuration.
            actions: Resolved per-check actions.
            checker: Optional pre-built ``chembl_gen_check.Checker``.
            alert_filter: Optional pre-built severe-alert filter.

        Raises:
            ValueError: If LACAN is gated while running in score mode.
            ImportError: If ``chembl-gen-check`` is unavailable.
        """
        self.settings = settings
        self.actions = actions

        if actions.get("lacan") == "gate" and settings.lacan_mode == "score":
            raise ValueError(
                "checks.actions.lacan='gate' requires checks.lacan_mode='threshold', "
                "because score mode returns a continuous value rather than a "
                "pass/fail. Either switch to threshold mode or use 'soft_gate'."
            )

        self._alerts = alert_filter or SevereAlertFilter(
            settings.severe_alert_catalogs, settings.severe_alert_smarts
        )
        self._checker = checker if checker is not None else self._build_checker()
        self._failures = 0
        self._seed_alerts: dict[str, Counter[str]] = {}

    def _build_checker(self) -> Any:
        """Construct the ``chembl-gen-check`` checker.

        Returns:
            Any: A ``Checker`` bound to the configured database.

        Raises:
            ImportError: If the package is not installed.
        """
        try:
            from chembl_gen_check import Checker
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "checks.enabled=true requires the 'chembl-gen-check' package. "
                "Install it, or set checks.enabled=false to skip precedent checking."
            ) from exc
        logger.info("Loading chembl-gen-check database %r", self.settings.database)
        return Checker(self.settings.database)

    def _raw(self, canonical_smiles: str) -> dict[str, float] | None:
        """Run the five raw checks for one molecule.

        Returns:
            dict[str, float] | None: Raw values, or ``None`` when the checker
                failed for this molecule.
        """
        try:
            self._checker.load_smiles(canonical_smiles)
            lacan_kwargs: dict[str, Any] = {"mode": self.settings.lacan_mode}
            if self.settings.lacan_mode == "threshold":
                lacan_kwargs["t"] = self.settings.lacan_threshold
            try:
                lacan = float(self._checker.check_lacan(**lacan_kwargs))
            except TypeError:
                # Older releases expose check_lacan() without keyword arguments.
                lacan = float(self._checker.check_lacan())
            return {
                "scaffold_known": float(bool(self._checker.check_scaffold())),
                "skeleton_known": float(bool(self._checker.check_skeleton())),
                "ring_systems_known": float(bool(self._checker.check_ring_systems())),
                "structural_alerts": float(self._checker.check_structural_alerts()),
                "lacan": lacan,
            }
        except Exception as exc:  # noqa: BLE001 - isolate per-molecule failures
            self._failures += 1
            logger.warning("chembl-gen-check failed for %s: %s", canonical_smiles, exc)
            return None

    def evaluate(
        self, mol: Any, canonical_smiles: str, seed: Any | None = None
    ) -> CheckOutcome:
        """Evaluate one molecule and apply the configured actions.

        Severe alerts are assessed **relative to the seed**. An analogue
        generator should ask "did we introduce a liability the seed did not
        already have?", not "is this molecule flagged?" -- three of five
        marketed drugs tested here trip PAINS/BRENK themselves, and with a
        prefix constraint holding most of the molecule fixed every close
        analogue inherits that alert. Gating on the absolute count emptied the
        output entirely while saying nothing about the analogue.

        A per-seed alert multiset is therefore subtracted, so a genuinely new
        Michael acceptor is still caught while an inherited one is not
        penalised, and a *second* copy of an inherited alert still counts.

        A per-molecule checker failure never fails the job. When no check is
        gating, the affected columns are simply left empty and the molecule
        continues. When a check *is* gating, the molecule is rejected with the
        dedicated ``check_unavailable`` reason rather than being silently scored
        as if it had passed, or mislabelled as a scientific rejection.

        Args:
            mol: An RDKit molecule.
            canonical_smiles: Its canonical SMILES.
            seed: The seed this molecule was generated from, used to establish
                the inherited alert baseline. Without it every alert counts as
                novel.

        Returns:
            CheckOutcome: Columns, MPO properties and any veto.
        """
        outcome = CheckOutcome()
        raw = self._raw(canonical_smiles)

        seed_alerts = self._seed_alert_counts(seed)
        alerts = self._alerts.alert_counts(mol)
        total_alerts = sum(alerts.values())
        novel_names: list[str] = []
        novel_alerts = 0
        for name, count in alerts.items():
            extra = count - seed_alerts.get(name, 0)
            if extra > 0:
                novel_alerts += extra
                novel_names.append(name)

        absolute_mode = self.settings.severe_alerts_mode == "absolute"
        alert_value = total_alerts if absolute_mode else novel_alerts
        alert_names = sorted(alerts) if absolute_mode else sorted(novel_names)

        values: dict[str, float | None] = {
            "scaffold": None if raw is None else raw["scaffold_known"],
            "skeleton": None if raw is None else raw["skeleton_known"],
            "ring_systems": None if raw is None else raw["ring_systems_known"],
            "structural_alerts": None if raw is None else raw["structural_alerts"],
            "severe_alerts": float(alert_value),
            "lacan": None if raw is None else raw["lacan"],
        }

        for name, action in self.actions.items():
            if name not in PROPERTY_NAMES:
                continue
            value = values.get(name)
            property_name = PROPERTY_NAMES[name]

            if action == "novelty_label":
                column = f"{name}_novel"
                outcome.columns[column] = "" if value is None else bool(value < 0.5)
            else:
                outcome.columns[self._column_name(name)] = (
                    "" if value is None else _render(name, value)
                )

            if name == "severe_alerts":
                # The scored value depends on the mode, but all three counts are
                # always reported so a reviewer can see the whole picture.
                outcome.columns["severe_alerts_total"] = total_alerts
                outcome.columns["severe_alerts_inherited"] = total_alerts - novel_alerts
                outcome.columns["severe_alerts_new"] = novel_alerts

            if action == "flag":
                outcome.columns[f"flag_{name}"] = (
                    "" if value is None else bool(self._is_liability(name, value))
                )

            if action not in {"soft_gate", "gate"}:
                continue

            if value is None:
                # The value this gate depends on could not be computed.
                if outcome.veto_reason is None:
                    outcome.veto_reason = RejectionReason.CHECK_UNAVAILABLE
                    outcome.veto_detail = (
                        f"{name} is configured as '{action}' but could not be "
                        f"evaluated against {self.settings.database}; the molecule "
                        "was neither confirmed nor cleared"
                    )
                continue

            outcome.properties[property_name] = value

            if action == "gate":
                limit = _GATE_LIMITS[name]
                if limit.min is not None and value < limit.min:
                    outcome.veto_reason = VETO_REASONS[name]
                    outcome.veto_detail = (
                        f"{name} gate: {property_name}={_render(name, value)} "
                        f"has no precedent in {self.settings.database}"
                    )
                elif limit.max is not None and value > limit.max:
                    outcome.veto_reason = VETO_REASONS[name]
                    if name == "severe_alerts":
                        qualifier = (
                            "on the molecule"
                            if absolute_mode
                            else "not present in the seed"
                        )
                        outcome.veto_detail = (
                            f"severe_alerts gate: {int(value)} alert(s) {qualifier} "
                            f"({', '.join(alert_names)})"
                        )
                    else:
                        outcome.veto_detail = (
                            f"{name} gate: {_render(name, value)} alert(s) matched"
                        )

        return outcome

    def _seed_alert_counts(self, seed: Any | None) -> Counter[str]:
        """Return (and cache) the seed's own severe-alert multiset.

        Args:
            seed: A seed object exposing ``seed_id`` and ``mol``, or ``None``.

        Returns:
            Counter[str]: The seed's alerts, empty when no seed is supplied.
        """
        if seed is None:
            return Counter()
        key = getattr(seed, "seed_id", None) or str(id(seed))
        if key not in self._seed_alerts:
            mol = getattr(seed, "mol", None)
            self._seed_alerts[key] = (
                self._alerts.alert_counts(mol) if mol is not None else Counter()
            )
            if self._seed_alerts[key]:
                logger.info(
                    "Seed %s carries %s severe alert(s) of its own (%s); these are "
                    "treated as inherited and not held against its analogues",
                    key,
                    sum(self._seed_alerts[key].values()),
                    ", ".join(sorted(self._seed_alerts[key])),
                )
        return self._seed_alerts[key]

    @staticmethod
    def _column_name(name: str) -> str:
        """Return the report column name for a check."""
        if name in PRECEDENT_CHECKS:
            return f"{name}_known"
        return name

    @staticmethod
    def _is_liability(name: str, value: float) -> bool:
        """Whether a value represents a liability worth flagging."""
        if name in PRECEDENT_CHECKS:
            return value < 0.5
        if name == "lacan":
            return value < 1.0
        return value > 0.0

    def column_names(self) -> list[str]:
        """Return the report columns contributed, in a stable order."""
        columns: list[str] = []
        for name in PROPERTY_NAMES:
            action = self.actions.get(name)
            if action is None:
                continue
            if action == "novelty_label":
                columns.append(f"{name}_novel")
            else:
                columns.append(self._column_name(name))
            if name == "severe_alerts":
                columns.extend(
                    column for column in SEVERE_ALERT_COLUMNS if column not in columns
                )
            if action == "flag":
                columns.append(f"flag_{name}")
        return columns

    def flag_names(self) -> list[str]:
        """Return the flag columns contributed."""
        return [
            f"flag_{name}"
            for name, action in self.actions.items()
            if action == "flag" and name in PROPERTY_NAMES
        ]

    def describe(self) -> dict[str, Any]:
        """Return provenance for the run record."""
        payload: dict[str, Any] = {
            "database": self.settings.database,
            "lacan_mode": self.settings.lacan_mode,
            "lacan_threshold": self.settings.lacan_threshold,
            "actions": dict(self.actions),
            "severe_alerts": self._alerts.describe(),
            "failures": self._failures,
        }
        try:
            from importlib.metadata import version

            payload["chembl_gen_check_version"] = version("chembl-gen-check")
        except Exception:  # noqa: BLE001 - provenance is best-effort
            payload["chembl_gen_check_version"] = None
        return payload


def build_profile(
    config: AnnalogConfig,
    filters: ResolvedFilters,
    checker: MoleculeChecker | None,
) -> MpoProfile:
    """Compose the effective MPO profile from physchem and check terms.

    The physicochemical profile is taken verbatim from the configuration unless
    ``physchem.enabled`` is false, in which case it contributes nothing. The
    resolved check actions then add their own hard limits and desirability terms.
    Keeping everything in one profile means ``mpo_score`` reflects every soft
    consideration and a single precedence rule governs all vetoes.

    Args:
        config: Tool configuration.
        filters: Resolved filter settings carrying the check actions.
        checker: Active checker, or ``None`` when checking is disabled.

    Returns:
        MpoProfile: The effective profile, possibly with no terms at all.
    """
    if config.physchem.enabled:
        profile = config.physchem.model_copy(deep=True)
    else:
        # Keep the aggregation rule and threshold, drop every physchem term.
        profile = config.physchem.model_copy(
            deep=True, update={"hard_limits": {}, "properties": {}}
        )

    if checker is None:
        return profile

    for name, action in filters.check_actions.items():
        if name not in PROPERTY_NAMES:
            continue
        property_name = PROPERTY_NAMES[name]
        if action == "gate":
            profile.hard_limits[property_name] = _GATE_LIMITS[name].model_copy()
        elif action == "soft_gate":
            profile.properties[property_name] = _SOFT_GATE_SPECS[name].model_copy()
    return profile


def _render(name: str, value: float) -> Any:
    """Render a raw check value for the report."""
    if name in PRECEDENT_CHECKS:
        return bool(value >= 0.5)
    if name in {"structural_alerts", "severe_alerts"}:
        return int(value)
    return round(float(value), 4)
