"""Batched evaluation with Symmetrix-XL.

The structures of a batch are joined into one disconnected neighbor graph and
evaluated by a single native call of the Symmetrix evaluator. Message passing
runs only along graph edges, so the structures do not interact. Energies are
summed per structure from node energies, forces are reduced per atom, and
stresses are reduced per structure from the directed pair forces.

Adapted from ``symmetrix.batch`` in the ``batched-evaluation`` branch of the
deng-group fork of Symmetrix-XL (MIT License). It uses only evaluator calls
present since Symmetrix-XL 0.1.1. Symmetrix-XL 0.2 recognizes the source keys
of joined structures and evaluates them as one prepared segment group with the
geometry kept on the device; the results are the same.
"""

import hashlib
import warnings
import weakref
from collections import OrderedDict

import numpy as np
from ase.calculators.calculator import all_changes
from ase.cell import Cell
from ase.stress import full_3x3_to_voigt_6_stress

from ._edges import edge_geometry
from .base import SOURCE_KEY, Backend, Source


class SymmetrixBackend(Backend):
    """Evaluate structures with a Symmetrix calculator in one native call.

    atombatch joins the structures into one disconnected neighbor graph and
    calls the Symmetrix evaluator directly (:mod:`atombatch.symmetrix`), with
    one Symmetrix neighbor cache per trajectory so that neighbor lists are
    rebuilt only when atoms move beyond the neighbor skin. Structures with at
    least ``native_atoms`` atoms gain little from joining and are instead
    evaluated one at a time on Symmetrix's own prepared-geometry path, which
    keeps the neighbor graph on the device and reduces forces and stress
    there; their results equal the Symmetrix calculator's. These share the
    calculator, so their neighbor graphs are built on the host. With a
    ``calculator_factory`` (see :meth:`from_model`), up to ``max_calculators``
    trajectories of large structures each get a calculator of their own and
    run exactly as with the Symmetrix calculator alone, including neighbor
    graphs built on the device. This works from Symmetrix-XL 0.1.1, and
    Symmetrix-XL 0.2 evaluates source-keyed joined batches natively on the
    device. ``Symmetrix.calculate_batch``, which no Symmetrix-XL release
    provides, is used only for calculators without the evaluator interface.
    MACE-POLAR-1 models are
    evaluated with ``Symmetrix.calculate_polar_batch`` where Symmetrix
    provides it. Other long-range families, models with dispersion
    corrections, and field-coupled models fall back to one ASE evaluation per
    structure.

    From Symmetrix-XL 0.3, which provides ``symmetrix.batch``, the joined
    structures are evaluated by Symmetrix's own
    :class:`symmetrix.batch.JoinedBatchEvaluator` (:class:`JoinedBatcher`),
    which serves every model family, including MACE-POLAR-1, MACELES, and
    MACEField, with one neighbor cache per trajectory. A batch Symmetrix
    refuses, for example one with D3 corrections on a build that does not
    add them, is evaluated one structure at a time.
    """

    def __init__(
        self,
        calculator,
        max_atoms=None,
        batch_mode="native",
        native_atoms=None,
        calculator_factory=None,
        max_calculators=4,
    ):
        self.calculator = calculator
        self.max_atoms = max_atoms
        self.batch_mode = batch_mode
        self._graph = None
        joined = _joined_batch_evaluator()
        if joined is not None and supports_graph_batching(calculator):
            self._graph = JoinedBatcher(
                calculator,
                joined,
                native_atoms=native_atoms,
                calculator_factory=calculator_factory,
                max_calculators=max_calculators,
            )
        elif supports_graph_batching(calculator):
            self._graph = GraphBatcher(
                calculator,
                native_atoms=native_atoms,
                calculator_factory=calculator_factory,
                max_calculators=max_calculators,
            )
        elif not callable(getattr(calculator, "calculate_batch", None)):
            raise TypeError(
                "SymmetrixBackend requires a Symmetrix calculator "
                "(Symmetrix-XL 0.1.1 or later)."
            )

    @classmethod
    def from_model(
        cls,
        model_file,
        max_atoms=None,
        native_atoms=None,
        max_calculators=4,
        **symmetrix_options,
    ):
        """Create the backend from a model file, with dedicated calculators.

        ``symmetrix_options`` are passed to ``symmetrix.Symmetrix`` (for
        example ``dtype="float32"`` or ``metal=True``). Besides the shared
        calculator, up to ``max_calculators`` trajectories of large
        structures each get a calculator of their own, so that Symmetrix can
        keep their neighbor graphs on the device. Each costs one model load
        and its own device memory.
        """
        from symmetrix import Symmetrix

        def factory():
            return Symmetrix(model_file, **symmetrix_options)

        return cls(
            factory(),
            max_atoms=max_atoms,
            native_atoms=native_atoms,
            calculator_factory=factory,
            max_calculators=max_calculators,
        )

    def evaluate(self, structures, properties):
        if self._graph is not None:
            return self._graph.evaluate(structures, properties)
        return self.calculator.calculate_batch(
            structures, properties=tuple(properties), batch_mode=self.batch_mode
        )


# Structures at least this large are evaluated one at a time on the prepared-
# geometry path; below it they are joined into one graph. See
# docs/performance.md for the measurement behind the value.
NATIVE_ATOMS = 1000


def _calculate(calculator, atoms, properties):
    # The Symmetrix calculator's own path, with its own neighbor cache. The
    # calculator keeps the structure it evaluated, which must not hold the
    # trajectory's Source alive.
    atoms = atoms.copy()
    atoms.info.pop(SOURCE_KEY, None)
    calculator.calculate(atoms, _evaluation_properties(properties), all_changes)
    return {
        key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value
        for key, value in calculator.results.items()
    }


def _evaluation_properties(properties):
    return ["energy", "forces"] + (["stress"] if "stress" in properties else [])


def _joined_batch_evaluator():
    """Return ``symmetrix.batch.JoinedBatchEvaluator`` (Symmetrix-XL 0.3+)."""
    try:
        from symmetrix.batch import JoinedBatchEvaluator
    except ImportError:
        return None
    return JoinedBatchEvaluator


# Properties that symmetrix.batch evaluates; free_energy and energies are
# returned with the energy.
JOINED_PROPERTIES = frozenset(
    (
        "energy",
        "free_energy",
        "energies",
        "forces",
        "stress",
        "dipole",
        "polarization",
        "latent_charges",
    )
)


def supports_graph_batching(calculator):
    """Return whether ``calculator`` exposes the evaluator calls used here."""
    return all(
        hasattr(calculator, name) for name in ("evaluator", "cutoff", "_compute_mace")
    )


class GraphBatcher:
    """Evaluate structures with one Symmetrix calculator in one native call.

    Neighbor lists are cached by positions, cell, and periodicity, so
    structures that differ only in species, such as Monte Carlo trials on one
    lattice, share a neighbor list.
    """

    def __init__(
        self,
        calculator,
        neighbor_cache_size=64,
        trajectory_cache_size=1024,
        native_atoms=None,
        calculator_factory=None,
        max_calculators=4,
    ):
        self.calculator = calculator
        self.calculator_factory = calculator_factory
        self.max_calculators = int(max_calculators)
        self._dedicated = {}
        self._idle = []
        self._watched = set()
        self.native_atoms = NATIVE_ATOMS if native_atoms is None else native_atoms
        self.neighbor_cache_size = int(neighbor_cache_size)
        self._neighbor_cache = OrderedDict()
        self.trajectory_cache_size = int(trajectory_cache_size)
        self._trajectory_caches = OrderedDict()
        numbers = [int(value) for value in calculator.evaluator.atomic_numbers]
        self._type_lookup = np.full(max(numbers) + 1, -1, dtype=np.int64)
        self._type_lookup[numbers] = np.arange(len(numbers))
        self.unsupported = _unsupported_reason(calculator)
        self.polar_batch = supports_polar_batch(calculator)
        if uses_ase_neighbor_list():
            warnings.warn(
                "Symmetrix is using ASE's Python neighbor list because matscipy "
                "is not installed. Batched evaluation rebuilds neighbor lists "
                "for every structure, which then dominates the run time, and "
                "FP32 results can differ in rounding from the Symmetrix "
                "calculator. Install matscipy (pip install matscipy).",
                stacklevel=3,
            )

    def evaluate(self, structures, properties):
        structures = list(structures)
        if self.unsupported:
            if self.polar_batch and set(properties) <= POLAR_BATCH_PROPERTIES:
                return self.calculator.calculate_polar_batch(
                    structures, list(properties)
                )
            return self._sequential(structures, properties)
        native = self._native_capable(properties)
        large = [
            index
            for index, atoms in enumerate(structures)
            if native and len(atoms) >= self.native_atoms
        ]
        if not large:
            return self._joined(structures, properties)
        results = [None] * len(structures)
        small = [index for index in range(len(structures)) if index not in set(large)]
        if small:
            joined = self._joined([structures[i] for i in small], properties)
            for index, result in zip(small, joined):
                results[index] = result
        for index in large:
            dedicated = self._dedicated_calculator(structures[index])
            if dedicated is None:
                results[index] = self._prepared(structures[index], properties)
            else:
                results[index] = _calculate(dedicated, structures[index], properties)
        return results

    def _dedicated_calculator(self, atoms):
        """Return the calculator of the structure's trajectory, if it has one.

        Up to ``max_calculators`` trajectories of large structures get a
        calculator from ``calculator_factory``. A calculator returns to an idle
        pool when its trajectory ends and is reused, with a fresh neighbor
        cache, by the next trajectory; trajectories beyond the limit share the
        main calculator, because creating calculators costs a model load.
        """
        source = atoms.info.get(SOURCE_KEY)
        if self.calculator_factory is None or source is None:
            return None
        key = self._key(source)
        calculator = self._dedicated.get(key)
        if calculator is not None:
            return calculator
        if self._idle:
            calculator = self._idle.pop()
            calculator._neighbor_cache = None
        elif len(self._dedicated) < self.max_calculators:
            calculator = self.calculator_factory()
        else:
            return None
        self._dedicated[key] = calculator
        self._watch(source)
        return calculator

    @staticmethod
    def _key(source):
        # Keys must not keep a Source alive, or its release would never run.
        if isinstance(source, Source):
            return ("source", id(source))
        return ("value", source)

    def _watch(self, source):
        """Release the state of ``source`` when it is garbage-collected."""
        key = self._key(source)
        if not isinstance(source, Source) or key in self._watched:
            return
        weakref.finalize(source, self._release, key)
        self._watched.add(key)

    def _release(self, key):
        self._watched.discard(key)
        calculator = self._dedicated.pop(key, None)
        if calculator is not None:
            self._idle.append(calculator)
        self._trajectory_caches.pop(key, None)

    def _native_capable(self, properties):
        calculator = self.calculator
        check = getattr(calculator, "_can_use_native_geometry", None)
        return all(
            callable(getattr(calculator, name, None))
            for name in ("_mace_inputs", "_collect_mace_results")
        ) and (callable(check) and check(_evaluation_properties(properties)))

    def _prepared(self, atoms, properties):
        """Evaluate one structure on Symmetrix's prepared-geometry path.

        This is the sequence of ``Symmetrix.calculate`` with the neighbor
        cache of the structure's trajectory. The neighbor graph is built on the
        host (``allow_device_neighbor_graph=False``): a device-resident graph
        is identified inside the evaluator, so it could not be exchanged
        between trajectories.
        """
        calculator = self.calculator
        source = atoms.info.get(SOURCE_KEY)
        saved = getattr(calculator, "_neighbor_cache", None)
        calculator._neighbor_cache = (
            None
            if source is None
            else self._trajectory_caches.pop(self._key(source), None)
        )
        evaluation = _evaluation_properties(properties)
        try:
            inputs = calculator._mace_inputs(
                atoms, native_geometry=True, allow_device_neighbor_graph=False
            )
            tuning = getattr(calculator, "_apply_kernel_launch_tuning", None)
            if callable(tuning):
                tuning(inputs[0], len(inputs[3]), evaluation)
            generation = calculator._compute_mace(inputs, atoms=atoms)
            result = calculator._collect_mace_results(
                atoms, inputs, evaluation, generation
            )
            if source is not None:
                self._trajectory_caches[self._key(source)] = calculator._neighbor_cache
                self._watch(source)
        finally:
            calculator._neighbor_cache = saved
        while len(self._trajectory_caches) > self.trajectory_cache_size:
            self._trajectory_caches.popitem(last=False)
        return {
            key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value
            for key, value in result.items()
        }

    def _joined(self, structures, properties):
        compute_stress = "stress" in properties
        if compute_stress:
            volumes = np.array([abs(atoms.cell.volume) for atoms in structures])
            if not np.all(volumes > 0.0):
                raise ValueError("Stress requires three-dimensional cells.")
        totals, energies, forces, virials = self._native(structures, compute_stress)
        results = []
        for index, energy in enumerate(totals):
            result = {
                "energy": float(energy),
                "free_energy": float(energy),
                "energies": energies[index],
                "forces": forces[index],
            }
            if compute_stress:
                result["stress"] = full_3x3_to_voigt_6_stress(
                    virials[index] / volumes[index]
                )
            results.append(result)
        return results

    def _sequential(self, structures, properties):
        # Long-range and field-coupled models and dispersion corrections are
        # evaluated one structure at a time through the Symmetrix calculator.
        results = []
        for atoms in structures:
            self.calculator.calculate(atoms.copy(), list(properties), all_changes)
            results.append(
                {
                    key: np.array(value, copy=True)
                    if isinstance(value, np.ndarray)
                    else value
                    for key, value in self.calculator.results.items()
                }
            )
        return results

    def _native(self, structures, compute_stress):
        calculator = self.calculator
        evaluator = calculator.evaluator
        atom_counts = np.array([len(atoms) for atoms in structures], dtype=np.int64)
        atom_offsets = np.concatenate(([0], np.cumsum(atom_counts)))
        num_nodes = int(atom_offsets[-1])
        graphs = [self._neighbors(atoms) for atoms in structures]
        edge_offsets = np.concatenate(
            ([0], np.cumsum([len(graph[0]) for graph in graphs]))
        ).astype(np.int64)
        i_list = np.concatenate(
            [graph[0] + offset for graph, offset in zip(graphs, atom_offsets)]
        ).astype(np.int32)
        j_list = np.concatenate(
            [graph[1] + offset for graph, offset in zip(graphs, atom_offsets)]
        ).astype(np.int32)
        r = np.concatenate([graph[2] for graph in graphs])
        xyz = np.concatenate([graph[3] for graph in graphs])
        node_types = self._node_types(
            np.concatenate([atoms.numbers for atoms in structures])
        )
        num_neigh = np.bincount(i_list, minlength=num_nodes).astype(np.int32)

        properties = ["energy", "forces"] + (["stress"] if compute_stress else [])
        tuning = getattr(calculator, "_apply_kernel_launch_tuning", None)
        if callable(tuning):
            tuning(num_nodes, len(i_list), properties)
        mace_inputs = (
            num_nodes,
            # The evaluator takes contiguous int32 arrays without copying;
            # Python lists would be converted element by element.
            node_types.astype(np.int32),
            num_neigh,
            j_list,
            node_types[j_list].astype(np.int32),
            xyz,
            r,
            i_list,
        )
        generation = calculator._compute_mace(mace_inputs, atoms=None)

        # Graph-wide observables accumulate in FP64, as in the ASE calculator.
        node_energies = np.array(evaluator.node_energies, dtype=np.float64)[
            :num_nodes
        ].copy()
        pair_forces = None
        reduce_atom_forces = getattr(evaluator, "_reduce_atom_forces", None)
        if callable(reduce_atom_forces):
            forces = np.asarray(
                reduce_atom_forces(num_nodes, i_list, j_list, generation),
                dtype=np.float64,
            ).reshape(num_nodes, 3)
        else:
            pair_forces = input_edge_forces(calculator, len(i_list))
            forces = np.stack(
                [
                    np.bincount(j_list, pair_forces[:, c], minlength=num_nodes)
                    - np.bincount(i_list, pair_forces[:, c], minlength=num_nodes)
                    for c in range(3)
                ],
                axis=1,
            )
        virials = None
        if compute_stress:
            reduce_segmented = getattr(evaluator, "_reduce_segmented_stress", None)
            if callable(reduce_segmented) and _input_edges_are_prepared(calculator):
                # The native reduction divides by a volume; unit volumes give
                # virials. In Symmetrix-XL 0.2 it reduces the batch graph that
                # the calculator prepares for source-keyed segments, and raises
                # ValueError when this call took its plain joined-graph path
                # instead; the pair forces are then reduced here. Some builds
                # do not raise and pair the prepared forces with these input
                # edges, hence the check above.
                try:
                    virials = np.asarray(
                        reduce_segmented(np.ones(len(structures)), edge_offsets, xyz),
                        dtype=np.float64,
                    ).reshape(len(structures), 3, 3)
                except ValueError:
                    virials = None
            if virials is None:
                if pair_forces is None:
                    pair_forces = input_edge_forces(calculator, len(i_list))
                virials = segment_virials(pair_forces, xyz, edge_offsets)
        totals = np.bincount(
            np.repeat(np.arange(len(structures)), atom_counts),
            weights=node_energies,
            minlength=len(structures),
        )
        energies = np.split(node_energies, atom_offsets[1:-1])
        forces = np.split(forces, atom_offsets[1:-1])
        return totals, energies, forces, virials

    def _neighbors(self, atoms):
        """Return receiver-major ``(i, j, r, xyz)`` edges of one structure."""
        source = atoms.info.get(SOURCE_KEY)
        if source is not None and getattr(self.calculator, "neighbor_skin", 0.0) > 0:
            return self._trajectory_neighbors(atoms, source)
        from symmetrix.calculator import (
            _receiver_major_neighbor_arrays,
            neighbor_list,
        )

        digest = hashlib.blake2b(digest_size=16)
        for array in (atoms.positions, atoms.cell.array, atoms.pbc):
            digest.update(np.ascontiguousarray(array).tobytes())
        key = digest.digest()
        cached = self._neighbor_cache.get(key)
        if cached is not None:
            self._neighbor_cache.move_to_end(key)
            return cached
        cutoff = self.calculator.cutoff
        if not np.any(atoms.pbc) and atoms.cell.volume == 0.0:
            # A non-periodic cell only bounds the neighbor search.
            atoms = atoms.copy()
            atoms.set_cell(np.ptp(atoms.positions, axis=0) + 2.0 * cutoff + 1.0)
        receivers, sources, shifts = neighbor_list("ijS", atoms, cutoff)
        receivers, sources, shifts = _receiver_major_neighbor_arrays(
            receivers, sources, shifts
        )
        positions = np.asarray(atoms.positions, dtype=np.float64)
        xyz = np.ascontiguousarray(
            positions[sources] - positions[receivers] + shifts @ atoms.cell.array
        )
        cached = (receivers, sources, np.linalg.norm(xyz, axis=1), xyz)
        if self.neighbor_cache_size > 0:
            self._neighbor_cache[key] = cached
            while len(self._neighbor_cache) > self.neighbor_cache_size:
                self._neighbor_cache.popitem(last=False)
        return cached

    def _trajectory_neighbors(self, atoms, source):
        """Return edges from the Symmetrix neighbor cache of one trajectory.

        Each trajectory (one batched calculator) keeps its own Symmetrix
        neighbor cache, which is rebuilt with ``cutoff + neighbor_skin`` only
        when atoms have moved beyond the skin. Symmetrix decides whether to
        reuse or rebuild the cache; the edge geometry of the step is then
        computed by :func:`atombatch._edges.edge_geometry`. The edges are
        those the Symmetrix ASE calculator would use for the same trajectory.
        Atoms are first moved to the periodic images that the cached shifts
        refer to (:func:`_in_cached_images`).
        """
        calculator = self.calculator
        saved = getattr(calculator, "_neighbor_cache", None)
        previous = self._trajectory_caches.pop(self._key(source), None)
        atoms = _in_cached_images(atoms, previous)
        calculator._neighbor_cache = previous
        try:
            generation = None if previous is None else previous.geometry_generation
            # Called with native_geometry=True, Symmetrix updates the cache and
            # returns before computing the edge geometry on the host.
            edges = calculator._cached_neighbor_geometry(
                atoms, native_geometry=True, allow_device_neighbor_graph=False
            )
            cache = calculator._neighbor_cache
            if edges[2] is None:
                edges = self._edge_geometry(atoms, cache, previous, generation)
            self._trajectory_caches[self._key(source)] = cache
            self._watch(source)
        finally:
            calculator._neighbor_cache = saved
        while len(self._trajectory_caches) > self.trajectory_cache_size:
            self._trajectory_caches.popitem(last=False)
        i_list, j_list, r, xyz = edges
        return (
            np.asarray(i_list),
            np.asarray(j_list),
            np.asarray(r, dtype=np.float64),
            np.asarray(xyz, dtype=np.float64),
        )

    def _edge_geometry(self, atoms, cache, previous, generation):
        """Return the edges of a cache that Symmetrix has just updated."""
        from symmetrix.calculator import _PREPARED_EXECUTION_MODES

        calculator = self.calculator
        positions = np.asarray(atoms.positions, dtype=float)
        if cache is previous and cache.geometry_generation == generation:
            # Reused without a geometry reset: the displacements since the
            # reference positions, as Symmetrix computes them.
            pbc = np.asarray(atoms.pbc, dtype=bool)
            reference = (
                cache.reference_positions
                if np.all(pbc) and cache.fractional_geometry_eligible
                else cache.topology_reference_positions
            )
            displacements = calculator._minimum_image_displacements(
                positions, reference, np.asarray(atoms.cell, dtype=float), pbc
            )
        else:
            # Built or reset in this call: the reference is the current state.
            displacements = np.zeros_like(positions)
        calculator._materialize_neighbor_cache_geometry()
        clamp = (
            getattr(calculator.evaluator, "streamed_edges_mode", None)
            in _PREPARED_EXECUTION_MODES
        )
        return edge_geometry(
            cache.reference_xyz,
            cache.sources,
            cache.receivers,
            displacements,
            calculator.cutoff,
            clamp,
        )

    def _node_types(self, numbers):
        numbers = np.asarray(numbers, dtype=np.int64)
        known = (numbers >= 0) & (numbers < len(self._type_lookup))
        types = np.full(len(numbers), -1, dtype=np.int64)
        types[known] = self._type_lookup[numbers[known]]
        if np.any(types < 0):
            unsupported = sorted(set(numbers[types < 0].tolist()))
            supported = np.flatnonzero(self._type_lookup >= 0).tolist()
            raise ValueError(
                f"Model does not support atomic numbers {unsupported}. "
                f"Supported atomic numbers are {supported}."
            )
        return types


def uses_ase_neighbor_list():
    """Return whether Symmetrix fell back to ``ase.neighborlist``."""
    from symmetrix import calculator

    # Later Symmetrix versions wrap the backends in their own neighbor_list
    # and keep matscipy's function in _matscipy_neighbor_list, None when
    # matscipy is missing.
    if hasattr(calculator, "_matscipy_neighbor_list"):
        return calculator._matscipy_neighbor_list is None
    return calculator.neighbor_list.__module__.startswith("ase.")


def _in_cached_images(atoms, cache):
    """Return ``atoms`` in the periodic images that ``cache`` was built for.

    Symmetrix reuses a neighbor cache by minimum-image displacements, so an
    atom that moved by a whole lattice vector (an NEB image aligned to its
    neighbor, or wrapped positions) counts as unmoved. Symmetrix-XL before 0.3
    then computes the edges of a joined batch from the raw positions and the
    cached integer shifts, which no longer belong together. Moving such atoms
    back by whole lattice vectors gives the same periodic structure and keeps
    the shifts valid. ``atoms`` is returned unchanged when no atom changed its
    image.
    """
    if cache is None or not np.any(atoms.pbc):
        return atoms
    positions = np.asarray(atoms.positions, dtype=float)
    reference = np.asarray(cache.reference_positions, dtype=float)
    if positions.shape != reference.shape:
        return atoms
    # Fractional coordinates, so that a changed cell is not taken for motion.
    # Missing vectors of non-periodic directions are completed.
    cell = atoms.cell.complete().array
    reference_cell = Cell(np.asarray(cache.cell, dtype=float)).complete().array
    images = np.rint(
        positions @ np.linalg.inv(cell) - reference @ np.linalg.inv(reference_cell)
    )
    images[:, ~np.asarray(atoms.pbc, dtype=bool)] = 0.0
    if not np.any(images):
        return atoms
    # Atoms.copy copies info deeply, which would replace the Source.
    aligned = atoms.copy()
    aligned.info = dict(atoms.info)
    aligned.positions = positions - images @ cell
    return aligned


def edge_forces(evaluator, num_edges):
    """Return the directed pair forces of the last evaluation."""
    forces = np.asarray(evaluator.node_forces, dtype=np.float64).reshape(-1, 3)
    return forces[:num_edges].copy()


def _input_edges_are_prepared(calculator):
    """Return whether the last evaluation kept the number and order of edges."""
    cache = getattr(calculator, "_explicit_factorized_graph_cache", None)
    mapping = getattr(cache, "input_to_prepared", None)
    return mapping is None or (
        len(mapping) == len(cache.sources)
        and np.array_equal(mapping, np.arange(len(mapping)))
    )


def input_edge_forces(calculator, num_edges):
    """Return the pair forces of the last evaluation in input edge order.

    For edges passed explicitly, Symmetrix keeps the edges of earlier calls and
    merges new ones into them, so the evaluated (prepared) edges can differ in
    number and order from the input. Its cache maps input edges to prepared
    ones, with -1 for edges at the cutoff, which carry no force.
    """
    evaluator = calculator.evaluator
    cache = getattr(calculator, "_explicit_factorized_graph_cache", None)
    mapping = getattr(cache, "input_to_prepared", None)
    if mapping is None:
        return edge_forces(evaluator, num_edges)
    mapping = np.asarray(mapping)
    if len(mapping) != num_edges:
        raise RuntimeError(
            f"Symmetrix prepared {len(mapping)} input edges, expected {num_edges}."
        )
    prepared = edge_forces(evaluator, len(cache.sources))
    forces = np.zeros((num_edges, 3))
    present = mapping >= 0
    forces[present] = prepared[mapping[present]]
    return forces


def segment_virials(pair_forces, xyz, edge_offsets):
    """Return the virial ``-sum(F_e outer xyz_e)`` of every edge segment."""
    count = len(edge_offsets) - 1
    owner = np.repeat(np.arange(count), np.diff(edge_offsets))
    products = pair_forces[:, :, None] * xyz[:, None, :]
    virials = np.empty((count, 3, 3))
    for row in range(3):
        for column in range(3):
            virials[:, row, column] = -np.bincount(
                owner, weights=products[:, row, column], minlength=count
            )
    return virials


class JoinedBatcher(GraphBatcher):
    """Evaluate structures with Symmetrix's own joined batches (0.3+).

    Structures below ``native_atoms`` atoms are joined by
    ``symmetrix.batch.JoinedBatchEvaluator`` into one native evaluation;
    larger ones run on a dedicated calculator of their trajectory when a
    ``calculator_factory`` is given, and otherwise on the shared calculator
    (through :meth:`GraphBatcher._prepared` for standard MACE and MACE-MH-1,
    and through Symmetrix's single-structure path for other families).
    Batches that Symmetrix refuses are evaluated one structure at a time.
    """

    def __init__(self, calculator, joined_class, native_atoms=None, **options):
        super().__init__(calculator, native_atoms=native_atoms, **options)
        self._batch = joined_class(calculator, native_atoms=self.native_atoms)

    def evaluate(self, structures, properties):
        structures = list(structures)
        if not set(properties) <= JOINED_PROPERTIES:
            return self._sequential(structures, properties)
        requested = tuple(
            dict.fromkeys(
                [
                    *_evaluation_properties(properties),
                    *(
                        name
                        for name in properties
                        if name not in ("energy", "free_energy", "energies")
                    ),
                ]
            )
        )
        results = [None] * len(structures)
        shared = []
        # Large structures of local-graph families keep atombatch's prepared
        # path on the shared calculator, which equals an independent
        # calculator bit for bit; Symmetrix's own single-structure path
        # serves the other families.
        prepared = self.unsupported is None and self._native_capable(properties)
        for index, atoms in enumerate(structures):
            if len(atoms) < self.native_atoms:
                shared.append(index)
                continue
            dedicated = self._dedicated_calculator(atoms)
            if dedicated is not None:
                results[index] = _calculate(dedicated, atoms, requested)
            elif prepared:
                results[index] = self._prepared(atoms, properties)
            else:
                shared.append(index)
        if shared:
            members = [structures[index] for index in shared]
            try:
                evaluated = self._batch.evaluate(members, requested)
            except ValueError:
                evaluated = self._sequential(members, requested)
            for index, result in zip(shared, evaluated):
                results[index] = result
        return results


# Model families whose energy is a sum of node energies over local graphs, so
# that a disconnected joined graph evaluates each structure exactly. Long-range
# families (MACE-POLAR-1, MACELES) and field-coupled ones are not.
GRAPH_FAMILIES = ("MACE", "MACE_Nonlinear")


# Properties that Symmetrix.calculate_polar_batch returns.
POLAR_BATCH_PROPERTIES = frozenset(
    ("energy", "free_energy", "forces", "stress", "dipole")
)


def supports_polar_batch(calculator):
    """Return whether MACE-POLAR-1 structures can be evaluated in one call.

    ``Symmetrix.calculate_polar_batch`` evaluates independent MACE-POLAR-1
    structures in shared native calls, each with its own cell, graph inputs,
    and long-range solver. Its first version omitted the correction pipeline
    (D3), so a calculator with corrections uses it only when the batch adds
    them (``_add_polar_batch_corrections``).
    """
    if getattr(calculator, "_native_model_type", None) != "MACE_Polar":
        return False
    if not callable(getattr(calculator, "calculate_polar_batch", None)):
        return False
    if getattr(calculator, "_dispersion_calculator", None) is not None:
        return False
    if bool(getattr(calculator, "_correction_pipeline", None)):
        return callable(getattr(calculator, "_add_polar_batch_corrections", None))
    return True


def _unsupported_reason(calculator):
    family = getattr(calculator, "_native_model_type", "MACE")
    if family not in GRAPH_FAMILIES:
        return f"{family} models"
    field = getattr(calculator, "_has_native_field_coupling", None)
    if callable(field) and field():
        return "electric-field (MACEField) models"
    # Symmetrix-XL 0.1 keeps dispersion in a separate ASE calculator, and 0.2
    # in a native correction pipeline, which is truthy when configured.
    if getattr(calculator, "_dispersion_calculator", None) is not None or bool(
        getattr(calculator, "_correction_pipeline", None)
    ):
        return "dispersion corrections"
    fixed = getattr(calculator, "_fixed_workspace_plan_selected", None)
    if callable(fixed) and fixed():
        return "fixed-workspace tiled plans"
    return None
