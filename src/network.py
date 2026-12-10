from dataclasses import dataclass
from typing import List, Tuple, FrozenSet, Set, Dict
import random

import pandas as pd
import torch

from fcapy.lattice import ConceptLattice
from fcapy.lattice.formal_concept import FormalConcept
from fcapy.poset import POSet
from fcapy.visualizer.line_layouts import calc_levels

from sparselinear import SparseLinear
from sklearn.utils import shuffle


@dataclass(eq=False)
class DisjunctiveNeuron:
    intent: FrozenSet[str]
    level: int

    def __eq__(self, other: 'DisjunctiveNeuron'):
        return self.intent == other.intent and self.level == other.level

    def __lt__(self, other: 'DisjunctiveNeuron'):
        return self.intent & other.intent == other.intent and self.level > other.level

    def __le__(self, other: 'DisjunctiveNeuron'):
        return self < other or self == other

    def __hash__(self):
        return hash((self.intent, self.level))


class ConceptNetwork:
    def __init__(
        self,
        poset: POSet,
        network=None,
        attributes: Tuple[str] = None,
        targets: Tuple[str] = None
    ):
        self._poset = poset
        self._network = network
        self._attributes = attributes
        self._targets = targets

    @property
    def poset(self) -> POSet:
        return self._poset

    @property
    def network(self) -> torch.nn.Sequential:
        return self._network

    @property
    def attributes(self) -> Tuple[str]:
        return self._attributes

    @property
    def targets(self):
        return self._targets

    def trace_description(
        self,
        description: FrozenSet[str],
        include_targets: bool = False
    ) -> Set[int]:
        P = self.poset

        tops_activated = [
            node for node in P.tops
            if P[node].intent & description == P[node].intent
        ]

        activated_nodes = set(tops_activated)

        for node in tops_activated:
            activated_nodes |= P.descendants(node)

        if not include_targets:
            activated_nodes -= set(P.bottoms)

        return activated_nodes

    def _initialize_weights(self, X_df, y, strategy):
        X = X_df[list(self.attributes)].astype(bool)
        y = torch.as_tensor(
            y.to_numpy() if hasattr(y, "to_numpy") else y,
            dtype=torch.long
        )

        extents = {}
        for node_i, node in enumerate(self.poset):
            attrs = [a for a in self.attributes if a in node.intent]
            extents[node_i] = torch.tensor(
                X[attrs].any(axis=1).values,
                dtype=torch.bool
            )

        max_level = self.poset[self.poset.bottoms[0]].level
        nodes_per_levels = {lvl: [] for lvl in range(max_level + 1)}

        for node_i, node in enumerate(self.poset):
            nodes_per_levels[node.level].append(node_i)

        with torch.no_grad():
            for layer_i in range(max_level):
                layer = self.network[layer_i * 2]
                prev_nodes = nodes_per_levels[layer_i]
                next_nodes = nodes_per_levels[layer_i + 1]
                new_weights = []

                for child_i, parent_i in layer.indices.T.tolist():
                    parent_id = prev_nodes[parent_i]
                    child_id = next_nodes[child_i]

                    parent_size = extents[parent_id].sum().item()
                    child_size = extents[child_id].sum().item()

                    target = next(
                        (
                            a[2:] for a in self.poset[child_id].intent
                            if a.startswith("y=")
                        ),
                        None
                    )

                    if target is not None:
                        target_idx = next(
                            i for i, t in enumerate(self.targets)
                            if str(t) == target
                        )

                        weight = (
                            ((extents[parent_id]) & (y == target_idx)).sum().item()
                            / parent_size
                            if parent_size > 0 else 0.0
                        )

                    elif strategy == "w1":
                        weight = parent_size / child_size if child_size > 0 else 0.0

                    elif strategy == "w2":
                        weight = parent_size / child_size - 0.5 if child_size > 0 else 0.0

                    elif strategy == "w3":
                        weight = 1.0 / child_size if child_size > 0 else 0.0

                    else:
                        raise ValueError(f"Unknown initialization strategy: {strategy}")

                    new_weights.append(weight)

                layer.weights.copy_(
                    torch.tensor(
                        new_weights,
                        dtype=layer.weights.dtype,
                        device=layer.weights.device
                    )
                )


    def fit(
        self,
        X_df,
        y,
        n_epochs=2000,
        loss_fn=torch.nn.CrossEntropyLoss(),
        nonlinearity=torch.nn.Sigmoid,
        initialization=None,
        optimizer_class=torch.optim.Adam,
        lr=0.001,
        optimizer_kwargs=None
    ):
        X = torch.tensor(X_df[list(self.attributes)].values).float()
        y = torch.tensor(y.values).long()

        X_train_shuffle, y_train_shuffle = shuffle(
            X, y, random_state=random.randint(0, 1000)
        )

        self._network = self._poset_to_network(self.poset, nonlinearity)

        if initialization is not None:
            self._initialize_weights(X_df, y, initialization)

        optimizer_kwargs = optimizer_kwargs or {}

        optimizer = optimizer_class(
            self.network.parameters(),
            lr=lr,
            **optimizer_kwargs
        )

        for it in range(n_epochs):
            optimizer.zero_grad()
            y_pred = self.network(X_train_shuffle)
            loss = loss_fn(y_pred, y_train_shuffle)
            loss.backward()
            optimizer.step()


    def fit_2(
        self,
        X_df,
        y,
        n_epochs=2000,
        loss_fn=torch.nn.CrossEntropyLoss(),
        nonlinearity=torch.nn.Sigmoid
    ):
        X = torch.tensor(X_df[list(self.attributes)].values).float()
        y = torch.tensor(y.values).long()

        X_train_shuffle, y_train_shuffle = shuffle(
            X, y, random_state=random.randint(0, 1000)
        )

        optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=0.001,
            betas=(0.9, 0.999)
        )

        for it in range(n_epochs):
            optimizer.zero_grad()
            y_pred = self.network(X_train_shuffle)
            loss = loss_fn(y_pred, y_train_shuffle)
            loss.backward()
            optimizer.step()


    def predict_proba(self, X_df):
        X = torch.tensor(X_df[list(self.attributes)].values).float()
        return self.network(X)


    def predict(self, X_df):
        return [
            self.predict_proba(X_df),
            self.predict_proba(X_df).argmax(1)
        ]


    def edge_weights_from_network(self):
        nodes_per_levels = {}
        for node_i, node in enumerate(self.poset):
            nodes_per_levels.setdefault(node.level, []).append(node_i)

        edges_weights = {}

        for layer_i in range(len(nodes_per_levels) - 1):
            layer = self.network[layer_i * 2]
            prev_nodes = nodes_per_levels[layer_i]
            next_nodes = nodes_per_levels[layer_i + 1]

            for (child_i, parent_i), weight in zip(
                layer.weight.indices().numpy().T.tolist(),
                layer.weight.values().numpy()
            ):
                parent_id = prev_nodes[parent_i]
                child_id = next_nodes[child_i]
                edges_weights[(parent_id, child_id)] = weight

        return edges_weights

    @classmethod
    def from_lattice(
        cls,
        lattice: ConceptLattice,
        best_concepts_indices: List[int],
        targets: Tuple[str]
    ):
        assert lattice.is_monotone, 'The lattice should be monotone'

        targets = tuple(targets)

        attrs_tpl = tuple(lattice[lattice.bottom].intent)

        P = cls._poset_from_best_concepts(
            lattice[best_concepts_indices],
            targets,
            attrs_tpl
        )

        P = cls._fill_levels(P)

        return cls(P, None, attributes=attrs_tpl, targets=targets)


    @staticmethod
    def _poset_from_best_concepts(
        best_concepts: List[FormalConcept],
        targets: Tuple[str],
        attrs_tpl: Tuple[str]
    ) -> POSet:
        P_best = POSet(best_concepts)
        lvls = calc_levels(P_best)[0]
        lvls = [lvl + 1 for lvl in lvls]
        target_lvl = max(lvls) + 1

        attrs_set = set(attrs_tpl)

        best_neurons = [
            DisjunctiveNeuron(frozenset(c.intent), lvl)
            for c, lvl in zip(P_best, lvls)
        ]
        first_level_neurons = [
            DisjunctiveNeuron(frozenset({m}), 0)
            for m in attrs_tpl
        ]
        last_level_neurons = [
            DisjunctiveNeuron(frozenset({f"y={y}"} | attrs_set), target_lvl)
            for y in targets
        ]

        return POSet(
            first_level_neurons + best_neurons + last_level_neurons
        )

    @staticmethod
    def _fill_levels(poset: POSet) -> POSet:
        nodes_i = sorted(
            range(len(poset)),
            key=lambda node_i: poset[node_i].level
        )

        for node_i in nodes_i:
            children_i = poset.children(node_i)

            if len(children_i) == 0:
                continue

            max_children_level = max(
                [poset[child_i].level for child_i in children_i]
            )

            for lvl in range(
                poset[node_i].level + 1,
                max_children_level
            ):
                poset.add(
                    DisjunctiveNeuron(poset[node_i].intent, lvl)
                )

        return poset

    @staticmethod
    def _poset_to_network(
        poset: POSet,
        nonlinearity: type = torch.nn.ReLU
    ) -> torch.nn.Sequential:
        max_level = poset[poset.bottoms[0]].level

        nodes_per_levels = {
            lvl: [] for lvl in range(max_level + 1)
        }

        for node_i, node in enumerate(poset):
            nodes_per_levels[node.level].append(node_i)

        nodes_per_levels = [
            nodes_per_levels[lvl]
            for lvl in range(max_level + 1)
        ]

        connectivities = []

        for layer_i, layer in enumerate(nodes_per_levels[1:]):
            layer_i += 1
            prev_layer = nodes_per_levels[layer_i - 1]

            layer_con = [
                (layer.index(node), prev_layer.index(parent))
                for node in layer
                for parent in poset.parents(node)
            ]

            connectivities.append(layer_con)

        linear_layers = []

        for layer_i in range(max_level):
            con = torch.tensor(connectivities[layer_i]).T

            layer = SparseLinear(
                len(nodes_per_levels[layer_i]),
                len(nodes_per_levels[layer_i + 1]),
                connectivity=con
            )

            linear_layers.append(layer)

        layers = [
            layer
            for ll in linear_layers
            for layer in [ll, nonlinearity()]
        ][:-1] + [torch.nn.Softmax(dim=1)]

        model_sparse = torch.nn.Sequential(*layers)

        return model_sparse
