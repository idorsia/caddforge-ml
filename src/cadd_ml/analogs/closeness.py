"""Classify structural edits between a generated analogue and its seed.

A bounded RDKit maximum common substructure search establishes correspondence.
Structural edit regions and retention determine the mapped category. The
optional LOMAP strategies use the same correspondence to score the pair.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdFMCS, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from . import mapped_closeness as mapped
from .config import ClosenessSettings
from .ionization import IonizationPredictionError, predict_ionization

logger = logging.getLogger(__name__)

#: Ordered report columns contributed by this stage.
CLOSENESS_COLUMNS: tuple[str, ...] = (
    "closeness_category",
    "closeness_distance",
    "conserved_heavy_atom_fraction",
    "f_parent_retained",
    "f_child_retained",
    "net_heavy_atoms",
    "net_heavy_atoms_excl_halogen",
    "net_charge_change",
    "predicted_charge_seed",
    "predicted_charge_analogue",
    "atoms_added",
    "atoms_deleted",
    "atoms_substituted",
    "attachment_sites_changed",
    "in_ring_substitution",
    "in_ring_substitution_aromatic",
    "bond_order_changes",
    "ring_count_delta",
    "ring_event",
    "ring_topology_same",
    "scaffold_changed",
    "mcs_evaluated",
    "closeness_detail",
    "closeness_strategy",
    "lomap_score",
    "edit_regions",
    "ring_edit_groups",
    "acyclic_growth",
    "transformation_types",
    "closeness_eligibility_reason",
    "mapping_seconds",
    "lomap_seconds",
)

#: Valid category names, ordered from closest to most distant.
CATEGORIES: tuple[str, ...] = ("close", "balanced", "exploratory")

#: Sentinel category for a pair that could not be evaluated within budget.
UNAVAILABLE = "unavailable"

HALOGENS = frozenset({9, 17, 35, 53})
HETERO_SWAP = frozenset({6, 7, 8, 16})

COST_TERMINAL_ATOM = 1.0
COST_HETERO_SUB = 0.875
COST_HALOGEN_SUB = 0.5
COST_OTHER_SUB = 1.0
COST_BOND_ORDER = 1.0
COST_EXTRA_SITE = 1.5
COST_CHARGE_CHANGE = 2.5

#: Additive costs for ring events. Reported for ranking; the category is set by
#: the categorical override, not by these numbers.
RING_COST: dict[str, float] = {
    "pendant_ring_added": 3.0,
    "ring_system_replaced": 3.0,
    "ring_opening": 5.0,
    "ring_closure": 5.0,
    "ring_size_change": 5.0,
    "ring_fusion_change": 6.0,
}

MAX_MCS_MATCHES = 500


@dataclass(frozen=True)
class RingDescriptors:
    """Cheap ring-level descriptors for one molecule."""

    n_rings: int
    sizes: tuple[int, ...]
    systems: int
    bridgeheads: int
    spiro: int
    generic_scaffold: str
    murcko_scaffold: str
    heavy_atoms: int
    formal_charge: int = 0
    predicted_charge: int | None = None
    elements: dict[int, int] = field(default_factory=dict)

    @property
    def non_halogen_heavy_atoms(self) -> int:
        """Heavy atoms excluding halogens.

        Halogens are peripheral decoration rather than molecular framework, so
        they are discounted from the growth budget: adding a trifluoromethyl is
        a single-point substituent change, not a four-atom extension.
        """
        return sum(count for z, count in self.elements.items() if z not in HALOGENS)


@dataclass
class ClosenessProfile:
    """Structural edit profile between a seed and one analogue."""

    category: str = UNAVAILABLE
    distance: float = 0.0
    conserved_heavy_atom_fraction: float = 0.0
    f_parent_retained: float = 0.0
    f_child_retained: float = 0.0
    net_heavy_atoms: int = 0
    net_heavy_atoms_excl_halogen: int = 0
    formal_charge_seed: int = 0
    formal_charge_analogue: int = 0
    predicted_charge_seed: int | None = None
    predicted_charge_analogue: int | None = None
    net_charge_change: int = 0
    atoms_added: int = 0
    atoms_deleted: int = 0
    atoms_substituted: int = 0
    attachment_sites_changed: int = 0
    in_ring_substitution: int = 0
    in_ring_substitution_aromatic: int = 0
    bond_order_changes: int = 0
    ring_count_delta: int = 0
    pendant_ring_added: bool = False
    ring_system_replaced: bool = False
    ring_opening: bool = False
    ring_closure: bool = False
    ring_size_change: bool = False
    ring_fusion_change: bool = False
    ring_topology_same: bool = True
    scaffold_changed: bool = False
    mcs_evaluated: bool = False
    mcs_timed_out: bool = False
    mcs_seconds: float = 0.0
    detail: str = ""
    strategy: str = "mapped"
    lomap_score: float | None = None
    edit_regions: int | None = None
    ring_edit_groups: int | None = None
    acyclic_growth: int | None = None
    transformation_types: tuple[str, ...] = ()
    eligibility_reason: str | None = None
    mapping_seconds: float | None = None
    lomap_seconds: float | None = None

    @property
    def ring_event(self) -> str:
        """Comma-separated list of fired ring events, or an empty string."""
        fired = [name for name in RING_COST if getattr(self, name)]
        return ",".join(fired)

    def to_columns(self) -> dict[str, Any]:
        """Return report columns without presenting uncomputed edits as zero.

        Ring, charge and net-size fields can be known before mapping. Edit
        counts and retained fractions are blank when the mapping is unavailable.
        """

        def mcs_value(value: Any) -> Any:
            return value if self.edit_regions is not None else ""

        return {
            "closeness_category": self.category,
            "closeness_distance": round(self.distance, 3),
            "conserved_heavy_atom_fraction": (
                mcs_value(round(self.conserved_heavy_atom_fraction, 4))
            ),
            "f_parent_retained": (
                mcs_value(round(self.f_parent_retained, 4))
            ),
            "f_child_retained": (
                mcs_value(round(self.f_child_retained, 4))
            ),
            "net_heavy_atoms": self.net_heavy_atoms,
            "net_heavy_atoms_excl_halogen": self.net_heavy_atoms_excl_halogen,
            "net_charge_change": self.net_charge_change,
            "predicted_charge_seed": self.predicted_charge_seed,
            "predicted_charge_analogue": self.predicted_charge_analogue,
            "atoms_added": mcs_value(self.atoms_added),
            "atoms_deleted": mcs_value(self.atoms_deleted),
            "atoms_substituted": mcs_value(self.atoms_substituted),
            "attachment_sites_changed": mcs_value(self.attachment_sites_changed),
            "in_ring_substitution": mcs_value(self.in_ring_substitution),
            "in_ring_substitution_aromatic": mcs_value(
                self.in_ring_substitution_aromatic
            ),
            "bond_order_changes": mcs_value(self.bond_order_changes),
            "ring_count_delta": self.ring_count_delta,
            "ring_event": self.ring_event,
            "ring_topology_same": self.ring_topology_same,
            "scaffold_changed": self.scaffold_changed,
            "mcs_evaluated": self.mcs_evaluated,
            "closeness_detail": self.detail,
            "closeness_strategy": self.strategy,
            "lomap_score": self.lomap_score,
            "edit_regions": self.edit_regions,
            "ring_edit_groups": self.ring_edit_groups,
            "acyclic_growth": self.acyclic_growth,
            "transformation_types": ",".join(self.transformation_types),
            "closeness_eligibility_reason": self.eligibility_reason,
            "mapping_seconds": self.mapping_seconds,
            "lomap_seconds": self.lomap_seconds,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping of every field."""
        return asdict(self)


def ring_descriptors(mol: Any) -> RingDescriptors:
    """Compute cheap ring descriptors used for topology event detection.

    Ring systems are connected components over *ring bonds*, not ring atoms. A
    pendant cyclopropyl is directly bonded to its benzene, so both rings share a
    bonded atom pair but no ring bond. Counting over atoms merges them and
    misreports the pendant addition as a ring closure of the existing core.

    Args:
        mol: An RDKit molecule.

    Returns:
        RingDescriptors: Ring counts, sizes, system count and scaffolds.
    """
    info = mol.GetRingInfo()
    sizes = tuple(sorted(len(ring) for ring in info.AtomRings()))
    elements: dict[int, int] = {}
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z > 1:
            elements[z] = elements.get(z, 0) + 1

    roots: dict[int, int] = {}

    def find(node: int) -> int:
        root = node
        while roots.setdefault(root, root) != root:
            root = roots[root]
        # Path compression, written without chained assignment: `x = d[x] = y`
        # rebinds x before indexing d and silently corrupts the structure.
        while roots[node] != root:
            roots[node], node = root, roots[node]
        return root

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            roots[a] = b

    for bond in mol.GetBonds():
        if bond.IsInRing():
            union(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    systems = len({find(node) for node in list(roots)}) if roots else 0

    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        murcko = Chem.MolToSmiles(core) if core.GetNumAtoms() else ""
        generic = (
            Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core))
            if core.GetNumAtoms()
            else ""
        )
    except (RuntimeError, ValueError):  # pragma: no cover - rare RDKit failure
        murcko, generic = "", ""

    try:
        ionization = predict_ionization(mol)
        predicted_charge = ionization.net_charge
    except (IonizationPredictionError, ImportError):
        predicted_charge = None

    return RingDescriptors(
        n_rings=info.NumRings(),
        sizes=sizes,
        systems=systems,
        bridgeheads=rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
        spiro=rdMolDescriptors.CalcNumSpiroAtoms(mol),
        generic_scaffold=generic,
        murcko_scaffold=murcko,
        heavy_atoms=mol.GetNumHeavyAtoms(),
        formal_charge=Chem.GetFormalCharge(mol),
        predicted_charge=predicted_charge,
        elements=elements,
    )


def _substitution_cost(z_parent: int, z_child: int) -> float:
    """Cost of replacing one element by another."""
    if z_parent in HALOGENS and z_child in HALOGENS:
        return COST_HALOGEN_SUB
    if z_parent in HETERO_SWAP and z_child in HETERO_SWAP:
        return COST_HETERO_SUB
    return COST_OTHER_SUB


def _detect_ring_events(
    profile: ClosenessProfile, parent: RingDescriptors, child: RingDescriptors
) -> None:
    """Populate the ring-topology event flags on a profile in place."""
    profile.ring_count_delta = child.n_rings - parent.n_rings
    profile.ring_topology_same = bool(
        (parent.n_rings == 0 and child.n_rings == 0)
        or (
            parent.generic_scaffold
            and parent.generic_scaffold == child.generic_scaffold
        )
    )
    profile.scaffold_changed = parent.murcko_scaffold != child.murcko_scaffold
    same_sizes = parent.sizes == child.sizes

    if child.n_rings < parent.n_rings:
        profile.ring_opening = True
    elif child.n_rings > parent.n_rings:
        if child.systems > parent.systems:
            profile.pendant_ring_added = True
        else:
            profile.ring_closure = True
    elif not same_sizes:
        profile.ring_size_change = True

    if parent.bridgeheads != child.bridgeheads or parent.spiro != child.spiro:
        profile.ring_fusion_change = True
    if (
        parent.n_rings > 0
        and same_sizes
        and not profile.ring_topology_same
        and child.n_rings == parent.n_rings
    ):
        profile.ring_system_replaced = True


def _count_sites(
    parent: Any,
    child: Any,
    p_map: Sequence[int],
    c_map: Sequence[int],
) -> int:
    """Count distinct changed attachment sites.

    Every change is anchored on a conserved atom. A substituent swap such as
    chlorine to nitrile deletes atoms and adds atoms at the same position; both
    sides anchor on the same conserved atom and the swap counts as one site, not
    two.
    """
    p_index = {atom: pos for pos, atom in enumerate(p_map)}
    c_index = {atom: pos for pos, atom in enumerate(c_map)}
    anchors: set[int] = set()

    for a, b in zip(p_map, c_map):
        if (
            parent.GetAtomWithIdx(a).GetAtomicNum()
            != child.GetAtomWithIdx(b).GetAtomicNum()
        ):
            anchors.add(p_index[a])

    for mol, index in ((parent, p_index), (child, c_index)):
        visited: set[int] = set()
        for atom in mol.GetAtoms():
            start = atom.GetIdx()
            if start in index or start in visited:
                continue
            stack, fragment = [start], set()
            while stack:
                current = stack.pop()
                if current in fragment:
                    continue
                fragment.add(current)
                for neighbour in mol.GetAtomWithIdx(current).GetNeighbors():
                    nb = neighbour.GetIdx()
                    if nb in index:
                        anchors.add(index[nb])
                    elif nb not in fragment:
                        stack.append(nb)
            visited |= fragment
    return len(anchors)


def _mapped_correspondence(
    parent: Chem.Mol,
    child: Chem.Mol,
    query: Chem.Mol,
    settings: ClosenessSettings,
    parent_heavy: int,
    child_heavy: int,
) -> dict[int, int]:
    hits = [
        mol.GetSubstructMatches(query, uniquify=False, maxMatches=MAX_MCS_MATCHES + 1)
        for mol in (parent, child)
    ]
    if any(not match or len(match) > MAX_MCS_MATCHES for match in hits):
        raise ValueError("missing correspondence or embedding enumeration exceeded its bound")
    p_elements = [atom.GetAtomicNum() for atom in parent.GetAtoms()]
    c_elements = [atom.GetAtomicNum() for atom in child.GetAtoms()]
    p_bonds, c_bonds = (_indexed_bonds(mol) for mol in (parent, child))
    candidates: set[tuple[tuple[int, int], ...]] = set()
    best_rank = (float("inf"), float("inf"))
    for left in hits[0]:
        for right in hits[1]:
            pairs = tuple(sorted(zip(left, right)))
            element_cost = sum(
                _substitution_cost(p_elements[a], c_elements[b])
                for a, b in pairs if p_elements[a] != c_elements[b]
            )
            if element_cost > best_rank[0]:
                continue
            correspondence = dict(pairs)
            reverse = {b: a for a, b in pairs}
            bond_cost = _bond_mismatches(p_bonds, c_bonds, correspondence)
            bond_cost += _bond_mismatches(c_bonds, p_bonds, reverse)
            rank = (element_cost, bond_cost)
            if rank < best_rank:
                candidates.clear()
                best_rank = rank
            if rank == best_rank:
                candidates.add(pairs)
    if not candidates:
        raise ValueError("MCS embeddings do not define a correspondence")
    chosen = min(candidates)
    first = dict(chosen)
    _verify_tied_correspondences(
        parent, child, chosen, candidates, settings,
        parent_heavy, child_heavy,
    )
    return first


def _verify_tied_correspondences(
    parent: Chem.Mol,
    child: Chem.Mol,
    chosen: tuple[tuple[int, int], ...],
    candidates: set[tuple[tuple[int, int], ...]],
    settings: ClosenessSettings,
    parent_heavy: int,
    child_heavy: int,
) -> None:
    """Fail closed only when tied MCS embeddings could change the verdict.

    Symmetric molecules can yield several equally ranked MCS embeddings.
    The deterministically smallest mapping stands whenever every tied
    mapping implies the same final closeness verdict: the same category,
    the same veto reason and the same zero-score veto. Symmetric
    relabelling of descriptive evidence -- for instance whether a changed
    group is reported as a peripheral fragment edit or a small decoration,
    or whether one edit region merges into another -- does not change the
    verdict, so it is accepted. Only genuine disagreement on the verdict
    itself fails.

    For score-driven strategies the verdict also depends on the LOMAP
    score of the chosen correspondence, which is itself mapping
    dependent. The per-candidate LOMAP score is therefore part of the
    compared verdict, but only for candidates whose evidence is
    score-sensitive; score-independent evidence (decorations, category
    floor two and peripheral-ring edits) needs no extra scoring.
    """
    if len(candidates) < 2:
        return
    chosen_edits = mapped.analyze(parent, child, dict(chosen))
    verdict = _tie_verdict(
        parent, child, chosen, settings, parent_heavy, child_heavy, chosen_edits
    )
    for pairs in candidates:
        if pairs == chosen:
            continue
        edits = mapped.analyze(parent, child, dict(pairs))
        # Identical evidence settles the verdict without resoring, except
        # when the evidence is score-sensitive: the LOMAP score is itself
        # mapping dependent even for identical edit evidence.
        if edits == chosen_edits and not _tie_requires_scores(edits, settings):
            continue
        other = _tie_verdict(parent, child, pairs, settings, parent_heavy, child_heavy, edits)
        if other != verdict:
            raise ValueError("equally ranked mappings disagree on the closeness verdict")
    logger.debug(
        "Tied MCS embeddings produced verdict-equivalent evidence; "
        "kept the smallest mapping"
    )


def _tie_verdict(
    parent: Chem.Mol,
    child: Chem.Mol,
    pairs: tuple[tuple[int, int], ...],
    settings: ClosenessSettings,
    parent_heavy: int,
    child_heavy: int,
    edits: mapped.MappedEdits,
) -> tuple[str, str | None, bool]:
    """The full closeness verdict one tied correspondence implies.

    This reuses the real classification and veto logic instead of
    approximating it, so a tie is rejected only when the mapping choice
    would actually change what the funnel reports or gates on. The veto
    probe carries exactly the profile fields ``_mapped_veto`` reads; the
    remaining profile quantities are either mapping-invariant or purely
    descriptive.
    """
    if _tie_requires_scores(edits, settings):
        score: float | None = mapped.standard_score(parent, child, dict(pairs))
    elif settings.strategy == "mapped":
        score = None
    else:
        # Score-independent evidence: any score yields the same category,
        # and the sentinel keeps classify_edits off its None shortcut.
        score = 0.0
    category = CATEGORIES[mapped.classify_edits(edits, settings, score)]
    probe = ClosenessProfile(
        category=category,
        atoms_added=child_heavy - len(pairs),
        f_parent_retained=edits.retained / parent_heavy,
        f_child_retained=edits.retained / child_heavy,
    )
    veto = _mapped_veto(probe, edits, settings)
    zero_veto = settings.strategy == "lomap" and score == 0
    return category, veto, zero_veto


def _tie_requires_scores(edits: mapped.MappedEdits, settings: ClosenessSettings) -> bool:
    """Whether the closeness verdict of this evidence depends on the score."""
    if settings.strategy == "lomap":
        return True
    if settings.strategy == "lomap_hybrid":
        return not (
            edits.decoration
            or edits.category_floor == 2
            or "peripheral_ring_edit" in edits.types
        )
    return False


def _indexed_bonds(mol: Chem.Mol) -> dict[tuple[int, int], tuple[Any, ...]]:
    return {
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))):
        (bond.IsInRing(), bond.GetBondType(), bond.GetStereo())
        for bond in mol.GetBonds()
    }


def _bond_mismatches(
    left: dict[tuple[int, int], tuple[Any, ...]],
    right: dict[tuple[int, int], tuple[Any, ...]],
    mapping: dict[int, int],
) -> int:
    return sum(
        signature != right.get(tuple(sorted((mapping[a], mapping[b]))))
        for (a, b), signature in left.items() if a in mapping and b in mapping
    )


def _mapped_veto(
    profile: ClosenessProfile, edits: mapped.MappedEdits, settings: ClosenessSettings
) -> str | None:
    limits = getattr(settings, f"{profile.category}_limits")
    if edits.ring_replacements > limits.max_ring_replacements:
        return "closeness_excessive_ring_changes"
    if (
        edits.regions > limits.max_regions
        or edits.acyclic_growth > limits.max_acyclic_growth
        or profile.atoms_added > settings.max_added_atoms
    ):
        return "closeness_exceeds_cap"
    if CATEGORIES.index(profile.category) < edits.category_floor:
        return "closeness_unsupported_edit"
    if not (edits.decoration or edits.local_growth) and (
        profile.f_parent_retained < max(
            limits.min_parent_retained, 1 - settings.max_parent_deleted_fraction
        )
        or profile.f_child_retained < limits.min_child_retained
    ):
        return "closeness_insufficient_retention"
    return None


def score_pair(
    seed_mol: Chem.Mol,
    mol: Chem.Mol,
    settings: ClosenessSettings,
    seed_rings: RingDescriptors | None = None,
    timeout_seconds: int | None = None,
) -> ClosenessProfile:
    """Map one analogue to its seed and apply the selected closeness strategy."""
    profile = ClosenessProfile(strategy=settings.strategy)
    started = time.monotonic()
    try:
        seed_key, seed_mol = mapped.normalized_mol(seed_mol)
        child_key, child_mol = mapped.normalized_mol(mol)
        reversed_order = seed_key > child_key
        parent, child = (child_mol, seed_mol) if reversed_order else (seed_mol, child_mol)
        p_desc = seed_rings or ring_descriptors(seed_mol)
        c_desc = ring_descriptors(child_mol)
        _detect_ring_events(profile, p_desc, c_desc)
        profile.formal_charge_seed = p_desc.formal_charge
        profile.formal_charge_analogue = c_desc.formal_charge
        profile.predicted_charge_seed = p_desc.predicted_charge
        profile.predicted_charge_analogue = c_desc.predicted_charge
        profile.net_charge_change = c_desc.formal_charge - p_desc.formal_charge
        profile.net_heavy_atoms = c_desc.heavy_atoms - p_desc.heavy_atoms
        profile.net_heavy_atoms_excl_halogen = (
            c_desc.non_halogen_heavy_atoms - p_desc.non_halogen_heavy_atoms
        )
        if seed_key == child_key:
            mapping = {idx: idx for idx in range(parent.GetNumAtoms())}
        else:
            timeout = timeout_seconds or settings.mcs_timeout_seconds
            mcs_started = time.monotonic()
            try:
                skeleton = rdFMCS.FindMCS(
                    [parent, child],
                    timeout=max(timeout, 1),
                    atomCompare=rdFMCS.AtomCompare.CompareAny,
                    bondCompare=rdFMCS.BondCompare.CompareAny,
                    ringMatchesRingOnly=True,
                )
            finally:
                profile.mcs_seconds = time.monotonic() - mcs_started
            if skeleton.canceled:
                profile.mcs_timed_out = True
                raise ValueError(f"MCS did not converge within {timeout:g}s")
            query = Chem.MolFromSmarts(skeleton.smartsString)
            if query is None or not skeleton.numAtoms:
                raise ValueError("no connected common heavy-atom substructure")
            mapping = _mapped_correspondence(
                parent, child, query, settings, p_desc.heavy_atoms, c_desc.heavy_atoms
            )
            mapping = mapped.recover_remote_ring(parent, child, mapping)
            profile.mcs_evaluated = True
        edits = mapped.analyze(parent, child, mapping)
        profile.mapping_seconds = time.monotonic() - started
        profile.edit_regions = edits.regions
        profile.ring_edit_groups = edits.ring_replacements
        profile.acyclic_growth = edits.acyclic_growth
        profile.transformation_types = edits.types
        profile.atoms_added = c_desc.heavy_atoms - len(mapping)
        profile.atoms_deleted = p_desc.heavy_atoms - len(mapping)
        profile.atoms_substituted = len(mapping) - edits.retained
        profile.f_parent_retained = edits.retained / p_desc.heavy_atoms
        profile.f_child_retained = edits.retained / c_desc.heavy_atoms
        profile.conserved_heavy_atom_fraction = edits.retained / max(
            p_desc.heavy_atoms, c_desc.heavy_atoms
        )
        canonical_mapping = mapping
        if reversed_order:
            mapping = {b: a for a, b in mapping.items()}
        p_map, c_map = tuple(mapping), tuple(mapping.values())
        profile.attachment_sites_changed = _count_sites(seed_mol, child_mol, p_map, c_map)
        profile.bond_order_changes = _count_bond_order_changes(
            seed_mol, child_mol, p_map, c_map
        )
        substitution_cost = 0.0
        for a, b in mapping.items():
            left, right = seed_mol.GetAtomWithIdx(a), child_mol.GetAtomWithIdx(b)
            za, zb = left.GetAtomicNum(), right.GetAtomicNum()
            if za != zb:
                substitution_cost += _substitution_cost(za, zb)
                if left.IsInRing() and right.IsInRing():
                    profile.in_ring_substitution += 1
                    profile.in_ring_substitution_aromatic += (
                        left.GetIsAromatic() and right.GetIsAromatic()
                    )
        # Report a common distance scale across strategies.
        profile.distance = (
            COST_TERMINAL_ATOM * (profile.atoms_added + profile.atoms_deleted)
            + COST_BOND_ORDER * profile.bond_order_changes
            + COST_EXTRA_SITE * max(profile.attachment_sites_changed - 1, 0)
            + substitution_cost
            + sum(cost for name, cost in RING_COST.items() if getattr(profile, name))
            + (COST_CHARGE_CHANGE if profile.net_charge_change else 0.0)
        )
        if settings.strategy in ("lomap", "lomap_hybrid"):
            scoring_started = time.monotonic()
            try:
                profile.lomap_score = mapped.standard_score(parent, child, canonical_mapping)
            except Exception as exc:
                raise ValueError(f"LOMAP scoring failed ({type(exc).__name__}): {exc}") from exc
            finally:
                profile.lomap_seconds = time.monotonic() - scoring_started
        profile.category = CATEGORIES[mapped.classify_edits(edits, settings, profile.lomap_score)]
        if settings.strategy == "lomap":
            if profile.lomap_score == 0:
                profile.eligibility_reason = "closeness_lomap_zero_score"
        else:
            profile.eligibility_reason = _mapped_veto(profile, edits, settings)
    except (ValueError, RuntimeError, ImportError, OSError, AttributeError, TypeError) as exc:
        profile.category = UNAVAILABLE
        if profile.mapping_seconds is None:
            profile.mapping_seconds = time.monotonic() - started
        profile.detail = f"{type(exc).__name__}: {exc}"
    return profile


def _count_bond_order_changes(
    parent: Any, child: Any, p_map: Sequence[int], c_map: Sequence[int]
) -> int:
    """Count non-aromatic bond-order changes inside the common core."""
    position = {atom: pos for pos, atom in enumerate(p_map)}
    changes = 0
    for bond in parent.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if begin not in position or end not in position or bond.GetIsAromatic():
            continue
        counterpart = child.GetBondBetweenAtoms(
            c_map[position[begin]], c_map[position[end]]
        )
        if counterpart is None or counterpart.GetIsAromatic():
            continue
        if bond.GetBondTypeAsDouble() != counterpart.GetBondTypeAsDouble():
            changes += 1
    return changes


@dataclass
class ClosenessOutcome:
    """Result of the closeness stage for one molecule."""

    columns: dict[str, Any] = field(default_factory=dict)
    properties: dict[str, float] = field(default_factory=dict)
    category: str = UNAVAILABLE
    veto_reason: str | None = None
    veto_detail: str = ""


class ClosenessScorer:
    """Stateful closeness stage with per-seed caching and a compute budget.

    The budget exists because MCS cost is data-dependent: a pair of large fused
    systems can take orders of magnitude longer than a pair of small monocycles.
    Rather than let one pathological seed consume an entire job, the scorer
    stops attempting MCS once the cumulative budget is spent and reports the
    remaining pairs as unavailable, which the funnel turns into an explicit
    rejection reason instead of a silent pass.
    """

    def __init__(
        self,
        settings: ClosenessSettings,
        target_category: str,
        enforce: bool | None = None,
        max_total_seconds: float | None = None,
    ) -> None:
        """Initialize the scorer.

        Args:
            settings: Resolved closeness settings.
            target_category: The single mode category that passes the gate.
            enforce: Whether to gate. Defaults to ``settings.enforce``; the
                caller passes the value resolved against the selected mode,
                which turns the gate on without the user restating it.
            max_total_seconds: Cumulative budget, overriding the setting. The
                caller derives it from the requested molecule count, because a
                fixed budget throttles large runs and over-permits small ones.
        """
        self.settings = settings
        if target_category not in CATEGORIES:
            raise ValueError(
                f"Unknown target category {target_category!r}; expected one of "
                f"{list(CATEGORIES)}"
            )
        self.target_category = target_category
        self.enforce = settings.enforce if enforce is None else bool(enforce)
        self.max_total_seconds = (
            settings.max_total_seconds
            if max_total_seconds is None
            else max_total_seconds
        )
        self._rings: dict[str, RingDescriptors] = {}
        self._profiles: dict[tuple[str, str], ClosenessProfile] = {}
        self._scoring_wall_seconds = 0.0
        self._mcs_sum_seconds = 0.0
        self._mcs_calls = 0
        self._timeouts = 0
        self._budget_exhausted = False
        self._budget_start = 0.0
        self._any_budget_exhausted = False

    def begin_independent_seed(self) -> None:
        """Reset the wall-time limit while retaining aggregate timing counters."""
        self._budget_start = self._scoring_wall_seconds
        self._budget_exhausted = False
        self._profiles.clear()
        self._rings.clear()

    def column_names(self) -> tuple[str, ...]:
        """Return the report columns contributed by this stage."""
        return CLOSENESS_COLUMNS

    @property
    def metrics(self) -> dict[str, Any]:
        """Return timing and availability metrics for the run record."""
        return {
            "closeness_mcs_calls": self._mcs_calls,
            # Wall time is the quantity controlled by the budget. Summed MCS
            # time can exceed wall time under parallel execution and is exposed
            # separately rather than mixing two units under one metric name.
            "closeness_scoring_wall_seconds": round(self._scoring_wall_seconds, 2),
            "closeness_mcs_sum_seconds": round(self._mcs_sum_seconds, 2),
            "closeness_mcs_timeouts": self._timeouts,
            "closeness_budget_exhausted": self._any_budget_exhausted,
        }

    def seed_rings(self, seed_id: str, seed_mol: Any) -> RingDescriptors:
        """Return cached ring descriptors for a seed."""
        if seed_id not in self._rings:
            self._rings[seed_id] = ring_descriptors(seed_mol)
        return self._rings[seed_id]

    def prefetch(
        self,
        seed_id: str,
        seed_mol: Any,
        mols: Sequence[Any],
        max_workers: int = 1,
    ) -> int:
        """Score a batch of candidates in parallel and cache the results.

        The maximum common substructure search is the dominant cost of this
        stage and RDKit releases the GIL inside it, so a thread pool is enough:
        measured 3.7x at eight threads on real analogue pairs averaging 850 ms
        each. Processes are unnecessary and would mean pickling molecules.

        The funnel remains a sequential single pass; it simply finds these
        results already cached. Candidates are deduplicated by canonical SMILES
        before scoring, which is where most of the redundancy is - the beam
        decoders do not deduplicate at all.

        Args:
            seed_id: Seed identifier.
            seed_mol: The seed molecule.
            mols: Candidate molecules for this round.
            max_workers: Thread budget; 1 scores serially.

        Returns:
            int: Number of candidates actually scored.
        """
        if self._budget_exhausted or not mols:
            return 0
        rings = self.seed_rings(seed_id, seed_mol)

        pending: dict[str, Any] = {}
        for mol in mols:
            if mol is None:
                continue
            key = Chem.MolToSmiles(mol)
            if (seed_id, key) in self._profiles or key in pending:
                continue
            pending[key] = mol
        if not pending:
            return 0

        def score(item: tuple[str, Any]) -> tuple[str, ClosenessProfile]:
            key, mol = item
            return key, score_pair(seed_mol, mol, self.settings, seed_rings=rings)

        workers = max(1, int(max_workers))
        items = list(pending.items())
        scored = 0
        pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            # Submit at most one wave at a time. Checking the budget only after
            # submitting every pending molecule made an explicit 5 s budget
            # meaningless for a 10,000-molecule prefetch: all work completed
            # before the exhausted flag was set. A wave can overshoot by at most
            # one per-pair timeout, rather than by the whole input batch.
            for offset in range(0, len(items), workers):
                if self._budget_exhausted:
                    break
                chunk = items[offset : offset + workers]
                started = time.monotonic()
                if pool is None:
                    results = [score(item) for item in chunk]
                else:
                    results = list(pool.map(score, chunk))
                self._scoring_wall_seconds += time.monotonic() - started

                for key, profile in results:
                    self._profiles[(seed_id, key)] = profile
                    self._record_profile(profile)
                scored += len(results)
                self._check_budget()
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        return scored

    def _record_profile(self, profile: ClosenessProfile) -> None:
        """Accumulate one profile's MCS counters without mixing wall time."""
        if profile.mcs_evaluated or profile.mcs_timed_out or profile.mcs_seconds > 0:
            self._mcs_calls += 1
            self._mcs_sum_seconds += profile.mcs_seconds
        if profile.mcs_timed_out:
            self._timeouts += 1

    def _check_budget(self) -> None:
        """Mark the wall-time budget exhausted once its limit is reached."""
        budget = self.max_total_seconds
        if (
            budget is not None
            and self._scoring_wall_seconds - self._budget_start >= budget
            and not self._budget_exhausted
        ):
            self._budget_exhausted = True
            self._any_budget_exhausted = True
            logger.warning(
                "Closeness MCS budget of %.0fs exhausted after %d call(s); "
                "remaining molecules will be reported as unavailable",
                budget,
                self._mcs_calls,
            )

    def evaluate(self, seed_id: str, seed_mol: Any, mol: Any) -> ClosenessOutcome:
        """Classify one analogue and decide whether it passes the gate.

        Args:
            seed_id: Seed identifier, used as the ring-descriptor cache key.
            seed_mol: The seed molecule.
            mol: The generated analogue.

        Returns:
            ClosenessOutcome: Columns plus an optional veto.
        """
        rings = self.seed_rings(seed_id, seed_mol)
        cached = self._profiles.get((seed_id, Chem.MolToSmiles(mol)))
        if cached is not None:
            profile = cached
        elif self._budget_exhausted:
            profile = ClosenessProfile(
                category=UNAVAILABLE, strategy=self.settings.strategy,
                detail="closeness compute budget exhausted"
            )
        else:
            started = time.monotonic()
            profile = score_pair(seed_mol, mol, self.settings, seed_rings=rings)
            spent = time.monotonic() - started
            self._scoring_wall_seconds += spent
            self._record_profile(profile)
            self._check_budget()

        outcome = ClosenessOutcome(
            columns=profile.to_columns(),
            category=profile.category,
            properties={"closeness_distance": float(profile.distance)},
        )
        if not self.enforce:
            return outcome
        if profile.category == UNAVAILABLE:
            outcome.veto_reason = "check_unavailable"
            outcome.veto_detail = profile.detail or "closeness could not be evaluated"
        elif profile.eligibility_reason == "closeness_lomap_zero_score":
            outcome.veto_reason = profile.eligibility_reason
            outcome.veto_detail = "the standard LOMAP score is zero"
        elif profile.eligibility_reason:
            outcome.veto_reason = profile.eligibility_reason
            outcome.veto_detail = (
                f"{profile.edit_regions} edit regions, {profile.ring_edit_groups} ring edits, "
                f"retention {profile.f_parent_retained:.2f}/{profile.f_child_retained:.2f}"
            )
        elif profile.category != self.target_category:
            outcome.veto_reason = "closeness_category"
            outcome.veto_detail = (
                f"category {profile.category!r} does not match requested mode "
                f"{self.target_category!r}"
                + (f" ({profile.detail})" if profile.detail else "")
            )
        return outcome


def score_many(
    pairs: Iterable[tuple[Any, Any]], settings: ClosenessSettings
) -> list[ClosenessProfile]:
    """Classify many pairs with no shared state.

    Pure and side-effect free, so callers may fan this out across processes for
    large libraries. Ring descriptors are not cached across calls; pass a single
    seed's pairs together to benefit from the per-call seed computation.

    Args:
        pairs: ``(seed_mol, mol)`` tuples.
        settings: Resolved closeness settings.

    Returns:
        list[ClosenessProfile]: One profile per input pair, in order.
    """
    profiles: list[ClosenessProfile] = []
    cache: dict[str, RingDescriptors] = {}
    for seed_mol, mol in pairs:
        # Keyed on canonical SMILES, not id(): a CPython address is reused after
        # collection, so an id() key can silently return another seed's ring
        # descriptors when the caller passes a generator that does not retain
        # its molecules.
        key = Chem.MolToSmiles(seed_mol)
        if key not in cache:
            cache[key] = ring_descriptors(seed_mol)
        profiles.append(score_pair(seed_mol, mol, settings, seed_rings=cache[key]))
    return profiles
