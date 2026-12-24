import os

import numpy as np
import pytest
from ase import Atoms
from ase.optimize import FIRE
from ase.stress import full_3x3_to_voigt_6_stress

from atombatch import Scheduler, SymmetrixBackend, relax, single_point
from atombatch.backends.symmetrix import (
    SOURCE_KEY,
    GraphBatcher,
    edge_forces,
    segment_virials,
)

MODEL = os.environ.get("ATOMBATCH_SYMMETRIX_MODEL")


@pytest.fixture(scope="module")
def symmetrix_calculator():
    if not MODEL:
        pytest.skip("set ATOMBATCH_SYMMETRIX_MODEL to a Symmetrix JSON model")
    symmetrix = pytest.importorskip("symmetrix")
    return symmetrix.Symmetrix(MODEL, dtype="float64")


@pytest.fixture(params=["calculate_batch", "graph"])
def backend(request, symmetrix_calculator):
    """Both batched paths: Symmetrix's own, and atombatch's for 0.1.1."""
    backend = SymmetrixBackend(symmetrix_calculator)
    if request.param == "calculate_batch":
        if not callable(getattr(symmetrix_calculator, "calculate_batch", None)):
            pytest.skip("installed Symmetrix has no calculate_batch")
        backend._graph = None
    return backend


def _perovskite(seed):
    a = 3.95
    atoms = Atoms(
        "SrTiO3",
        scaled_positions=[
            (0, 0, 0),
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0),
            (0.5, 0, 0.5),
            (0, 0.5, 0.5),
        ],
        cell=[a, a, a],
        pbc=True,
    ).repeat((2, 2, 2))
    atoms.rattle(0.05, seed=seed)
    return atoms


def test_symmetrix_calculator_selects_the_symmetrix_backend(symmetrix_calculator):
    scheduler = Scheduler()
    scheduler.add_model("sx", symmetrix_calculator)
    assert isinstance(scheduler._backends["sx"], SymmetrixBackend)


def test_batched_symmetrix_matches_its_ase_calculator(backend, symmetrix_calculator):
    scheduler = Scheduler()
    scheduler.add_model("sx", backend)
    structures = [_perovskite(seed) for seed in range(4)]
    for atoms in structures:
        scheduler.submit(single_point(atoms, ("energy", "forces", "stress")), "sx")

    results = scheduler.run()

    assert list(scheduler.batch_log) == [("sx", 4, 160)]
    for result, atoms in zip(results, structures):
        reference = atoms.copy()
        reference.calc = symmetrix_calculator
        np.testing.assert_allclose(
            result.value["energy"], reference.get_potential_energy(), atol=1e-9
        )
        np.testing.assert_allclose(
            result.value["forces"], reference.get_forces(), atol=1e-9
        )
        np.testing.assert_allclose(
            result.value["stress"], reference.get_stress(), atol=1e-10
        )


def test_symmetrix_relaxation_matches_independent_run(backend, symmetrix_calculator):
    structures = [_perovskite(seed) for seed in range(3)]
    scheduler = Scheduler()
    scheduler.add_model("sx", backend)
    for atoms in structures:
        scheduler.submit(relax(atoms, fmax=0.05, steps=60), "sx")

    results = scheduler.run()

    for result, atoms in zip(results, structures):
        reference = atoms.copy()
        reference.calc = symmetrix_calculator
        dynamics = FIRE(reference, logfile=None)
        converged = dynamics.run(fmax=0.05, steps=60)
        assert result.value["converged"] == converged
        assert result.value["steps"] == dynamics.nsteps
        np.testing.assert_allclose(
            result.value["atoms"].positions, reference.positions, atol=1e-8
        )


def test_pair_force_stress_matches_its_ase_calculator(symmetrix_calculator):
    # Symmetrix-XL 0.1.1 has no native per-structure stress reduction, so the
    # graph path reduces stresses from the pair forces in NumPy.
    batcher = GraphBatcher(symmetrix_calculator)
    structures = [_perovskite(seed) for seed in range(3)]
    batcher.evaluate(structures, ("energy", "forces"))
    graphs = [batcher._neighbors(atoms) for atoms in structures]
    offsets = np.concatenate(([0], np.cumsum([len(g[0]) for g in graphs])))
    xyz = np.concatenate([graph[3] for graph in graphs])

    virials = segment_virials(
        edge_forces(symmetrix_calculator.evaluator, len(xyz)), xyz, offsets
    )

    for virial, atoms in zip(virials, structures):
        reference = atoms.copy()
        reference.calc = symmetrix_calculator
        np.testing.assert_allclose(
            full_3x3_to_voigt_6_stress(virial / atoms.get_volume()),
            reference.get_stress(),
            atol=1e-10,
        )


@pytest.fixture(scope="module")
def reference_calculator(symmetrix_calculator):
    from symmetrix import Symmetrix

    return Symmetrix(MODEL, dtype="float64")


def _assert_matches_independent(results, structures, reference):
    for result, atoms in zip(results, structures):
        image = atoms.copy()
        image.info.clear()
        reference._neighbor_cache = None
        image.calc = reference
        np.testing.assert_allclose(
            result["energy"], image.get_potential_energy(), rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            result["forces"], image.get_forces(), rtol=0, atol=1e-9
        )
        # Symmetrix-XL 0.2 divides the stress of a slab by a padded volume,
        # not by the cell volume, so only periodic stresses are comparable.
        if np.all(atoms.pbc):
            np.testing.assert_allclose(
                result["stress"], image.get_stress(), rtol=0, atol=1e-10
            )


@pytest.fixture(params=["default", "graph"])
def batcher(request, symmetrix_calculator):
    """The batcher atombatch selects, and GraphBatcher on every version."""
    if request.param == "graph":
        return GraphBatcher(symmetrix_calculator)
    return SymmetrixBackend(symmetrix_calculator)._graph


def test_stress_after_the_neighbor_list_changes(batcher, reference_calculator):
    # Issue 9: Symmetrix merges the edges of successive calls without a source
    # key, so the pair forces must be mapped back to the input edges.
    structures = [_perovskite(0), _perovskite(1)]
    properties = ("energy", "forces", "stress")
    for factor in (1.0, 1.04, 0.93, 1.02):
        structures[0].set_cell(structures[0].cell * factor, scale_atoms=True)
        _assert_matches_independent(
            batcher.evaluate(structures, properties), structures, reference_calculator
        )


@pytest.mark.parametrize("native_atoms", [None, 1])
@pytest.mark.parametrize("pbc", [True, (True, True, False)])
def test_atoms_moved_by_lattice_vectors(
    batcher, reference_calculator, native_atoms, pbc
):
    # Issue 8: a trajectory's cached shifts belong to the periodic images its
    # atoms had when the cache was built.
    if native_atoms is not None:
        batcher.native_atoms = native_atoms
    structures = [_perovskite(0), _perovskite(1)]
    for index, atoms in enumerate(structures):
        atoms.pbc = pbc
        atoms.info[SOURCE_KEY] = index
    properties = ("energy", "forces", "stress")
    moved = structures[0]
    subset = moved.get_scaled_positions(wrap=False)[:, 0] < 0.3

    def check():
        # The lattice-vector moves must not disturb the caller's structures.
        before = [atoms.positions.copy() for atoms in structures]
        _assert_matches_independent(
            batcher.evaluate(structures, properties), structures, reference_calculator
        )
        for atoms, positions in zip(structures, before):
            np.testing.assert_array_equal(atoms.positions, positions)

    check()
    moved.positions[subset] += moved.cell[0] - 2 * moved.cell[1]
    check()
    check()
    moved.positions += np.random.default_rng(0).normal(scale=0.01, size=(40, 3))
    check()
    moved.set_cell(moved.cell * 1.002, scale_atoms=True)
    check()
    moved.wrap()
    check()


def test_trajectory_neighbor_cache_matches_the_calculator(symmetrix_calculator):
    # A relaxation reuses one neighbor cache per trajectory, as the Symmetrix
    # ASE calculator does, so the edges match its own at every step.
    from symmetrix import Symmetrix

    batcher = GraphBatcher(symmetrix_calculator)
    reference = Symmetrix(MODEL, dtype="float64")
    atoms = _perovskite(0)
    rng = np.random.default_rng(0)
    rebuilds = reference.neighbor_cache_reuse_count
    for step in range(6):
        snapshot = atoms.copy()
        snapshot.info[SOURCE_KEY] = 7
        cached = batcher._neighbors(snapshot)
        expected = reference._cached_neighbor_geometry(
            atoms, native_geometry=False, allow_device_neighbor_graph=False
        )
        for got, want in zip(cached, expected):
            np.testing.assert_array_equal(got, want)
        # Small moves reuse the cache; the cumulative moves exceed half the
        # skin and force a rebuild.
        atoms.positions += rng.normal(scale=0.06, size=atoms.positions.shape)
    reused = reference.neighbor_cache_reuse_count - rebuilds
    assert 0 < reused < 6
    assert (
        symmetrix_calculator._neighbor_cache
        is not batcher._trajectory_caches[batcher._key(7)]
    )


@pytest.mark.parametrize("compiled", [True, False])
def test_trajectory_edges_equal_the_calculator_bit_for_bit(
    symmetrix_calculator, compiled, monkeypatch
):
    # Reused, rebuilt, and cell-reset caches all give the calculator's edges.
    from symmetrix import Symmetrix

    from atombatch.backends import _edges

    if not compiled:
        monkeypatch.setattr(_edges, "numba", None)
    batcher = GraphBatcher(Symmetrix(MODEL, dtype="float64"))
    reference = Symmetrix(MODEL, dtype="float64")
    rng = np.random.default_rng(1)
    atoms = _perovskite(3)
    for step in range(30):
        snapshot = atoms.copy()
        snapshot.info[SOURCE_KEY] = 0
        got = batcher._neighbors(snapshot)
        want = reference._cached_neighbor_geometry(
            atoms, native_geometry=False, allow_device_neighbor_graph=False
        )
        for value, expected in zip(got, want):
            np.testing.assert_array_equal(value, expected)
        kind = step % 10
        if kind < 6:
            atoms.positions += rng.normal(scale=0.01, size=atoms.positions.shape)
        elif kind < 8:
            atoms.set_cell(atoms.cell * (1 + rng.normal(scale=0.003)), scale_atoms=True)
        else:
            atoms.positions += rng.normal(scale=0.15, size=atoms.positions.shape)
    assert reference.neighbor_cache_build_count > 1
    assert reference.neighbor_cache_reuse_count > 10


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected)


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def _reproducible(calculator, atoms):
    """Return whether ``calculator`` repeats a calculation bit for bit."""
    forces = []
    for _ in range(3):
        image = atoms.copy()
        image.calc = calculator
        calculator.reset()
        forces.append(image.get_forces())
    calculator.reset()
    return all(np.array_equal(forces[0], other) for other in forces[1:])


def test_prepared_path_equals_the_calculator_across_alternating_trajectories():
    # Large structures use Symmetrix's own prepared-geometry path with the
    # neighbor cache of their trajectory; with two trajectories in every call,
    # each must still equal a calculator that follows only that trajectory.
    if not MODEL:
        pytest.skip("set ATOMBATCH_SYMMETRIX_MODEL to a Symmetrix JSON model")
    symmetrix = pytest.importorskip("symmetrix")
    backend = SymmetrixBackend(
        symmetrix.Symmetrix(MODEL, dtype="float64"), native_atoms=1
    )
    references = [symmetrix.Symmetrix(MODEL, dtype="float64") for _ in range(2)]
    trajectories = [_perovskite(0), _perovskite(1)]
    # Bit for bit where Symmetrix itself is reproducible (CPU builds); CUDA
    # reductions vary at rounding level from run to run.
    probe = symmetrix.Symmetrix(MODEL, dtype="float64")
    same = _equal if _reproducible(probe, _perovskite(5)) else _close
    rng = np.random.default_rng(2)
    for _ in range(12):
        snapshots = []
        for index, atoms in enumerate(trajectories):
            snapshot = atoms.copy()
            snapshot.info[SOURCE_KEY] = index
            snapshots.append(snapshot)
        results = backend.evaluate(snapshots, ("energy", "forces", "stress"))
        for atoms, result, reference in zip(trajectories, results, references):
            atoms.calc = reference
            same(result["energy"], atoms.get_potential_energy())
            same(result["forces"], atoms.get_forces())
            same(result["stress"], atoms.get_stress())
            atoms.calc = None
            # Mostly small moves (cache reused), sometimes large (rebuilt).
            scale = 0.15 if rng.random() < 0.2 else 0.01
            atoms.positions += rng.normal(scale=scale, size=atoms.positions.shape)


def test_mixed_sizes_return_results_in_order(symmetrix_calculator):
    backend = SymmetrixBackend(symmetrix_calculator, native_atoms=100)
    small = _perovskite(0)
    large = _perovskite(1).repeat((2, 1, 1))  # 80 atoms
    large = large.repeat((2, 1, 1))  # 160 atoms, above the threshold
    structures = [small, large, _perovskite(2)]

    results = backend.evaluate(structures, ("energy", "forces", "stress"))

    for atoms, result in zip(structures, results):
        reference = atoms.copy()
        reference.calc = symmetrix_calculator
        assert result["forces"].shape == (len(atoms), 3)
        np.testing.assert_allclose(
            result["energy"], reference.get_potential_energy(), atol=1e-8
        )
        np.testing.assert_allclose(result["forces"], reference.get_forces(), atol=1e-8)
        np.testing.assert_allclose(result["stress"], reference.get_stress(), atol=1e-10)


def test_dedicated_calculators_follow_their_trajectories_and_are_reused():
    # With a calculator factory, each large trajectory runs on a calculator of
    # its own, exactly as the Symmetrix calculator alone; a finished
    # trajectory returns its calculator to the pool, and trajectories beyond
    # the limit share the main calculator.
    if not MODEL:
        pytest.skip("set ATOMBATCH_SYMMETRIX_MODEL to a Symmetrix JSON model")
    symmetrix = pytest.importorskip("symmetrix")
    import gc

    from atombatch.backends import Source

    backend = SymmetrixBackend.from_model(
        MODEL, dtype="float64", native_atoms=1, max_calculators=2
    )
    graph = backend._graph
    created = []
    factory = graph.calculator_factory

    def counting_factory():
        created.append(factory())
        return created[-1]

    graph.calculator_factory = counting_factory
    sources = [Source(), Source(), Source()]
    structures = [_perovskite(index) for index in range(3)]
    for atoms, source in zip(structures, sources):
        atoms.info[SOURCE_KEY] = source

    results = backend.evaluate(structures, ("energy", "forces", "stress"))

    assert len(created) == 2  # the third trajectory shares the main calculator
    same = _equal if _reproducible(factory(), _perovskite(5)) else _close
    # Symmetrix-XL 0.2 gives source-keyed trajectories on the shared main
    # calculator a wider candidate graph (``joined_neighbor_skin``). Candidates
    # beyond the cutoff contribute nothing but change the summation order, so
    # an independent calculator with the same skin evaluates the same graph.
    shared_skin = getattr(graph.calculator, "joined_neighbor_skin", None)
    for index, (atoms, result) in enumerate(zip(structures, results)):
        reference = atoms.copy()
        reference.info.clear()
        if index < 2 or shared_skin is None:
            reference.calc = factory()
        else:
            reference.calc = symmetrix.Symmetrix(
                MODEL, dtype="float64", neighbor_skin=shared_skin
            )
        same(result["forces"], reference.get_forces())
        same(result["stress"], reference.get_stress())

    # The first trajectory ends: its calculator becomes idle and is reused.
    del sources[0], structures[0]
    gc.collect()
    assert len(graph._idle) == 1
    newcomer = _perovskite(4)
    newcomer.info[SOURCE_KEY] = Source()
    backend.evaluate([newcomer], ("energy", "forces"))
    assert len(created) == 2
    assert not graph._idle


def test_finished_tasks_hand_their_calculator_to_the_next(symmetrix_calculator):
    # One dedicated calculator serves tasks that run one after another: each
    # task releases it when it finishes, although its result keeps the atoms
    # and their batched calculator.
    backend = SymmetrixBackend.from_model(
        MODEL, dtype="float64", native_atoms=1, max_calculators=1
    )
    graph = backend._graph
    shared = []
    original = graph._prepared

    def recording(atoms, properties):
        shared.append(len(atoms))
        return original(atoms, properties)

    graph._prepared = recording
    scheduler = Scheduler(max_active=1)
    scheduler.add_model("sx", backend)
    for seed in range(3):
        scheduler.submit(relax(_perovskite(seed), fmax=0.1, steps=5), "sx")

    results = scheduler.run()

    assert all(result.ok for result in results)
    assert shared == []  # every evaluation used the dedicated calculator
    assert len(graph._dedicated) + len(graph._idle) == 1
