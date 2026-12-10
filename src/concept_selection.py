import numpy as np


def select_concepts_delta(lattice, candidates, N=5):
    delta_values = {}

    for i in candidates:
        children = list(lattice.children(i))

        if not children:
            continue

        parent_extent = set(lattice[i].extent_i)

        delta_values[i] = min(
            len(set(lattice[j].extent_i) - parent_extent)
            for j in children
        )

    sorted_candidates = sorted(
        delta_values,
        key=lambda i: delta_values[i],
        reverse=True
    )

    uncovered = np.ones(
        len(lattice[0].extent_i) if False else 0,
        dtype=bool
    )

    selected_indices = []

    n_objects = max(
        max(lattice[i].extent_i, default=-1)
        for i in candidates
    ) + 1

    uncovered = np.ones(n_objects, dtype=bool)

    for i in sorted_candidates:
        if len(selected_indices) >= N:
            break

        extent = np.zeros(n_objects, dtype=bool)
        extent[list(lattice[i].extent_i)] = True

        new_objects = uncovered & extent

        if not new_objects.any():
            continue

        selected_indices.append(i)
        uncovered &= ~extent

    return (
        selected_indices,
        np.mean(~uncovered),
        delta_values
    )
