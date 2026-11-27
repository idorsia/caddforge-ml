"""Mapped heavy-atom edits and structural limits for ANNalog."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from rdkit import Chem

if TYPE_CHECKING:
    from .config import ClosenessSettings

HALOGENS = frozenset({9, 17, 35, 53})


@lru_cache(maxsize=1)
def lomap_bindings() -> tuple[Any, Any, Any]:
    """Load the optional GUFE scoring API without importing OpenFE."""
    from gufe import LigandAtomMapping, SmallMoleculeComponent
    from lomap.gufe_bindings.scorers import default_lomap_score

    return SmallMoleculeComponent, LigandAtomMapping, default_lomap_score


def standard_score(parent: Chem.Mol, child: Chem.Mol, mapping: dict[int, int]) -> float:
    """Score a supplied correspondence with the installed LOMAP defaults."""
    component, ligand_mapping, score = lomap_bindings()
    def as_component(mol: Chem.Mol) -> Any:
        # GUFE requires a conformer and explicit hydrogen atoms. The scorer
        # only reads graph properties. Use placeholder coordinates, keep the
        # original heavy indices, and leave appended hydrogens unmapped.
        explicit = Chem.AddHs(mol)
        explicit.AddConformer(Chem.Conformer(explicit.GetNumAtoms()), assignId=True)
        result = component.from_rdkit(explicit)
        if atom_signature(explicit) != atom_signature(result.to_rdkit()):
            raise ValueError("GUFE changed the indexed molecular graph")
        return result

    left, right = as_component(parent), as_component(child)
    result = float(score(ligand_mapping(left, right, mapping)))
    if not 0 <= result <= 1:
        raise ValueError(f"LOMAP returned a score outside [0, 1]: {result}")
    return result


def atom_signature(mol: Chem.Mol) -> tuple[Any, ...]:
    atoms = tuple(
        (atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge(),
         atom.GetIsAromatic(), atom.GetChiralTag())
        for atom in mol.GetAtoms()
    )
    bonds = frozenset(
        (min(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
         max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
         bond.GetBondType(), bond.GetStereo())
        for bond in mol.GetBonds()
    )
    return atoms, bonds


def normalized_mol(mol: Chem.Mol) -> tuple[str, Chem.Mol]:
    """Canonicalize ordering, stripping ordinary explicit hydrogens."""
    heavy = Chem.RemoveHs(mol)
    for atom in heavy.GetAtoms():
        atom.SetAtomMapNum(0)
    smiles = Chem.MolToSmiles(heavy, isomericSmiles=True)
    normalized = Chem.MolFromSmiles(smiles)
    if (
        normalized is None or not normalized.GetNumAtoms()
        or len(Chem.GetMolFrags(normalized)) != 1
        or any(atom.GetAtomicNum() <= 1 for atom in normalized.GetAtoms())
    ):
        raise ValueError("expected one connected molecule with heavy atoms only")
    return smiles, normalized


def components(
    nodes: set[int], adjacency: dict[int, set[int]]
) -> list[set[int]]:
    """Return connected components of an induced graph."""
    remaining = set(nodes)
    result = []
    while remaining:
        stack = [min(remaining)]
        group: set[int] = set()
        while stack:
            node = stack.pop()
            if node in remaining:
                remaining.remove(node)
                group.add(node)
                stack.extend(adjacency[node] & remaining)
        result.append(group)
    return result


@dataclass(frozen=True)
class EditGroup:
    """One connected edit and its mapped boundary positions."""

    atoms: frozenset[int]
    anchors: frozenset[int]
    nonhalogen: int
    ring_size: int
    ring_carbons: int
    ring_systems: int
    cyclic_rank: int
    central: bool
    branched: bool


def adjacency(mol: Chem.Mol, *, ring_only: bool = False) -> dict[int, set[int]]:
    graph = {atom.GetIdx(): set() for atom in mol.GetAtoms()}
    for bond in mol.GetBonds():
        if not ring_only or bond.IsInRing():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            graph[a].add(b)
            graph[b].add(a)
    return graph


def describe_groups(
    mol: Chem.Mol, positions: dict[int, int], edited: set[int],
    ring_edits: set[int], *, stereo: set[int],
) -> list[EditGroup]:
    graph = adjacency(mol)
    rings = adjacency(mol, ring_only=True)
    systems = components({idx for idx, neighbors in rings.items() if neighbors}, rings)
    edited = edited | stereo
    for system in systems:
        if system & ring_edits:
            edited |= system
    groups = []
    for group in components(edited, graph):
        neighbors = set().union(*(graph[idx] for idx in group)) - group
        # Mapped edited atoms anchor changes on both sides as well.
        anchors = frozenset(positions[idx] for idx in group | neighbors if idx in positions)
        affected = [system for system in systems if system & group]
        size = max((len(system) for system in affected), default=0)
        rank = sum(
            sum(len(rings[idx] & system) for idx in system) // 2 - len(system) + 1
            for system in affected
        )
        # A central change is a bridge between substantial exterior branches.
        outside = components(set(graph) - group, graph)
        central = sum(
            bool(part & neighbors) and (
                len(part) >= 5 or (len(part) >= 3 and any(rings[idx] for idx in part))
            )
            for part in outside
        ) >= 2
        ring_carbons = max((
            sum(mol.GetAtomWithIdx(idx).GetAtomicNum() == 6 for idx in system)
            for system in affected
        ), default=0)
        skeleton = {
            idx for idx in group if mol.GetAtomWithIdx(idx).GetAtomicNum() not in HALOGENS
        }
        branched = any(
            len(graph[idx] & skeleton) + len(graph[idx] - group) > 2 for idx in skeleton
        )
        groups.append(EditGroup(
            frozenset(group), anchors, len(skeleton), size, ring_carbons,
            len(affected), rank, central, branched
        ))
    return groups


def mapped_bond_edits(
    left: Chem.Mol, right: Chem.Mol, mapping: dict[int, int]
) -> tuple[set[int], set[int], int]:
    """Find changed bond topology and order on mapped atoms."""
    topology, rings = set(), set()
    orders = 0
    for bond in left.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a not in mapping or b not in mapping:
            continue
        other = right.GetBondBetweenAtoms(mapping[a], mapping[b])
        if other is None or bond.IsInRing() != other.IsInRing():
            edited = (a, b)
            if other is None and not bond.IsInRing():
                acyclic = tuple(idx for idx in edited if not left.GetAtomWithIdx(idx).IsInRing())
                edited = acyclic or edited
            topology.update(edited)
            if bond.IsInRing() or (other is not None and other.IsInRing()):
                rings.update((a, b))
        elif bond.GetBondType() != other.GetBondType() or bond.GetStereo() != other.GetStereo():
            topology.update((a, b))
            if bond.IsInRing() and bond.GetIsAromatic() != other.GetIsAromatic():
                rings.update((a, b))
            orders += 1
    return topology, rings, orders


@dataclass(frozen=True)
class MappedEdits:
    """Classification evidence derived from one correspondence."""

    regions: int
    ring_replacements: int
    acyclic_growth: int
    decoration: bool
    local_growth: bool
    category_floor: int
    types: tuple[str, ...]
    retained: int


def recover_remote_ring(
    parent: Chem.Mol, child: Chem.Mol, mapping: dict[int, int],
) -> dict[int, int]:
    """Extend a well-conserved core with one detached, exactly conserved ring.

    A connected MCS cannot span a linker whose length changed. Recover an
    intact ring only when each molecule has exactly one wholly unmapped ring
    system with the same isolated graph. Keep repeated or partial ring
    correspondences under the original conservative mapping.
    """
    if min(parent.GetNumAtoms(), child.GetNumAtoms()) - len(mapping) < 3:
        return mapping
    conserved = sum(
        parent.GetAtomWithIdx(a).GetAtomicNum() == child.GetAtomWithIdx(b).GetAtomicNum()
        for a, b in mapping.items()
    )
    if conserved < max(6, .40 * min(parent.GetNumAtoms(), child.GetNumAtoms())):
        return mapping

    def detached(mol: Chem.Mol, mapped_indices: set[int]) -> list[set[int]]:
        rings = adjacency(mol, ring_only=True)
        return [
            system for system in components({i for i, neighbors in rings.items() if neighbors}, rings)
            if system.isdisjoint(mapped_indices)
        ]

    left, right = detached(parent, set(mapping)), detached(child, set(mapping.values()))
    if len(left) != 1 or len(right) != 1 or len(left[0]) != len(right[0]):
        return mapping
    fragments = [
        Chem.MolFragmentToSmiles(mol, sorted(group), isomericSmiles=True)
        for mol, group in ((parent, left[0]), (child, right[0]))
    ]
    if fragments[0] != fragments[1]:
        return mapping
    query = Chem.MolFromSmiles(fragments[0])
    if query is None:
        return mapping
    matches = [
        [
            hit for hit in mol.GetSubstructMatches(
                query, uniquify=False, useChirality=True, maxMatches=501,
            )
            if set(hit) == group
        ]
        for mol, group in ((parent, left[0]), (child, right[0]))
    ]
    if not all(matches) or max(map(len, matches)) > 500:
        return mapping

    # Prefer attachment alignment when the ring has symmetries. An ambiguous
    # boundary leaves the original correspondence intact.
    def boundary(mol: Chem.Mol, hit: tuple[int, ...]) -> tuple[tuple[tuple[int, ...], ...], ...]:
        ring = set(hit)
        return tuple(tuple(sorted(
            (1, nbr.GetAtomicNum(), nbr.GetFormalCharge()) if nbr.GetDegree() == 1 else (2,)
            for nbr in mol.GetAtomWithIdx(idx).GetNeighbors() if nbr.GetIdx() not in ring
        )) for idx in hit)

    right_by_boundary: dict[tuple[tuple[tuple[int, ...], ...], ...], list[tuple[int, ...]]] = {}
    for hit in matches[1]:
        right_by_boundary.setdefault(boundary(child, hit), []).append(hit)
    extensions = {
        tuple(sorted(zip(hit, other)))
        for hit in matches[0]
        for other in right_by_boundary.get(boundary(parent, hit), ())
    }
    if not extensions:
        return mapping
    candidate = mapping | dict(min(extensions))
    expected = analyze(parent, child, candidate)
    if any(analyze(parent, child, mapping | dict(extension)) != expected
           for extension in extensions):
        return mapping
    return candidate


def _cip_code(atom: Chem.Atom) -> str:
    return atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""


def analyze(parent: Chem.Mol, child: Chem.Mol, mapping: dict[int, int]) -> MappedEdits:
    inverse = {b: a for a, b in mapping.items()}
    p_unmapped = set(range(parent.GetNumAtoms())) - mapping.keys()
    c_unmapped = set(range(child.GetNumAtoms())) - inverse.keys()
    p_edits, p_rings, p_orders = mapped_bond_edits(parent, child, mapping)
    c_edits, c_rings, c_orders = mapped_bond_edits(child, parent, inverse)
    substitutions = set()
    local = set()
    stereo = set()
    for a, b in mapping.items():
        left, right = parent.GetAtomWithIdx(a), child.GetAtomWithIdx(b)
        za, zb = left.GetAtomicNum(), right.GetAtomicNum()
        if za != zb:
            substitutions.add(a)
            aromatic_cn = left.GetIsAromatic() and right.GetIsAromatic() and {za, zb} == {6, 7}
            if aromatic_cn or (za in HALOGENS and zb in HALOGENS):
                local.add(a)
        if (
            left.GetIsotope() != right.GetIsotope()
            or left.GetFormalCharge() != right.GetFormalCharge()
            or _cip_code(left) != _cip_code(right)
        ):
            stereo.add(a)

    p_ring_changes = p_rings | {a for a in p_unmapped if parent.GetAtomWithIdx(a).IsInRing()}
    c_ring_changes = c_rings | {b for b in c_unmapped if child.GetAtomWithIdx(b).IsInRing()}
    left = describe_groups(
        parent, {a: a for a in mapping}, p_unmapped | p_edits | substitutions,
        p_ring_changes, stereo=stereo,
    )
    right = describe_groups(
        child, inverse, c_unmapped | c_edits | {mapping[a] for a in substitutions},
        c_ring_changes, stereo={mapping[a] for a in stereo},
    )

    # Connected overlap of mapped boundaries identifies independent regions.
    tagged = [(0, group) for group in left] + [(1, group) for group in right]
    graph = {idx: set() for idx in range(len(tagged))}
    for i, (_, first) in enumerate(tagged):
        for j in range(i):
            if first.anchors & tagged[j][1].anchors:
                graph[i].add(j)
                graph[j].add(i)

    floor = growth = replacements = 0
    types = set()
    regions = components(set(graph), graph)
    for region in regions:
        sides = [
            [tagged[i][1] for i in region if tagged[i][0] == side]
            for side in (0, 1)
        ]
        groups = sides[0] + sides[1]
        size = max(sum(group.nonhalogen for group in side) for side in sides)
        p_ring = max((group.ring_size for group in sides[0]), default=0)
        c_ring = max((group.ring_size for group in sides[1]), default=0)
        changed_ring = any(
            tagged[i][1].atoms & (p_ring_changes if tagged[i][0] == 0 else c_ring_changes)
            for i in region
        )
        central = any(group.central for group in groups)
        if changed_ring:
            if max(p_ring, c_ring) <= 3 and min(p_ring, c_ring) == 0 and not central:
                types.add("cyclopropyl_decoration")
                continue
            replacements += max(
                sum(group.ring_systems for group in side) for side in sides
            )
            ranks = [sum(group.cyclic_rank for group in side) for side in sides]
            major = central or max(p_ring, c_ring) >= 7 or max(ranks) > 1
            major |= max(p_ring, c_ring) >= 5 and (
                min(p_ring, c_ring) < 4 and max(group.ring_carbons for group in groups) >= 3
                or (p_ring == c_ring and p_orders > 0 and c_orders > 0)
            )
            floor = max(floor, 2 if major else 1)
            types.add("core_or_major_ring_edit" if major else "peripheral_ring_edit")
        elif central and max(size, len(region)) >= 3:
            floor = 2
            types.add("core_linker_edit")
        elif p_ring or c_ring:
            # A mapped aromatic C/N edit is allowed even when Murcko changes.
            p_ring_subs = {a for a in substitutions if parent.GetAtomWithIdx(a).IsInRing()}
            if p_ring_subs - local:
                floor = max(floor, 1)
                types.add("ring_atom_substitution")
        else:
            growth = max(growth, abs(
                sum(
                    parent.GetAtomWithIdx(idx).GetAtomicNum() not in HALOGENS
                    for group in sides[0] for idx in group.atoms & p_unmapped
                ) - sum(
                    child.GetAtomWithIdx(idx).GetAtomicNum() not in HALOGENS
                    for group in sides[1] for idx in group.atoms & c_unmapped
                )
            ))
            branched = any(group.branched for group in groups)
            nonlocal_substitutions = substitutions - local
            substitutions_in_region = {
                a for group in sides[0] for a in group.atoms if a in nonlocal_substitutions
            }
            if size > 5:
                floor = 2
                types.add("major_fragment_edit")
            elif size > 3 or (size >= 3 and branched) or len(substitutions_in_region) >= 2:
                floor = max(floor, 1)
                types.add("peripheral_fragment_edit")
            else:
                types.add("small_decoration")

    # Two trifluoromethyl additions are large in aggregate even though each
    # region contains only one nonhalogen atom.
    if len(regions) > 1 and max(len(p_unmapped), len(c_unmapped)) >= 7:
        floor = max(floor, 1)
    if replacements >= 2:
        floor = 2
    if p_orders or c_orders:
        types.add("bond_edit")
        floor = max(floor, 1)
    if substitutions & local:
        types.add("local_element_substitution")
    if stereo:
        types.add("stereo_or_local_charge_edit")
        floor = max(floor, 1)
    if Chem.GetFormalCharge(parent) != Chem.GetFormalCharge(child):
        types.add("net_charge_change")
        floor = 2
    if len(regions) > 2:
        floor = 2
    return MappedEdits(
        regions=len(regions), ring_replacements=replacements, acyclic_growth=growth,
        decoration=floor == 0 and len(regions) <= 2,
        local_growth=(
            floor == 1 and replacements <= 1 and len(regions) <= 2
            and not substitutions and bool(p_unmapped) != bool(c_unmapped)
            and max(len(p_unmapped), len(c_unmapped)) <= 8
        ),
        category_floor=floor, types=tuple(sorted(types)),
        retained=len(mapping) - len(substitutions),
    )


def classify_edits(edits: MappedEdits, settings: ClosenessSettings, score: float | None) -> int:
    """Apply the selected benchmark strategy to the mapped evidence."""
    if score is None:
        return edits.category_floor
    quantitative = 0 if score >= settings.lomap_close_min else (
        1 if score >= settings.lomap_balanced_min else 2
    )
    if settings.strategy == "lomap":
        return quantitative
    if edits.decoration:
        return 0
    if edits.category_floor == 2 or "peripheral_ring_edit" in edits.types:
        return edits.category_floor
    return max(quantitative, edits.category_floor)
