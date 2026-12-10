import pandas as pd

from fcapy.context import FormalContext
from fcapy.lattice import ConceptLattice


def build_lattice(X_train, L_max=500):
    X_train_fca = pd.DataFrame(
        [[bool(v) for v in row] for row in X_train.to_numpy()],
        index=X_train.index.astype(str),
        columns=X_train.columns,
        dtype=object
    )

    K = FormalContext.from_pandas(X_train_fca)

    lattice = ConceptLattice.from_context(
        K,
        algo="Sofia",
        is_monotone=True,
        L_max=L_max
    )

    return K, lattice


def get_candidate_concepts(lattice, max_intent_size=3):
    return [
        i
        for i, concept in enumerate(lattice)
        if len(concept.intent) <= max_intent_size
    ]
