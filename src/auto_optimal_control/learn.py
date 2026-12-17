"""Learned proposals for an :class:`~auto_optimal_control.embedding.ExtremalSet` (needs PyTorch).

Install with the ``learn`` extra: ``pip install auto-optimal-control[learn]``.

Every model here is trained on generated *indirect* extremals and only ever
proposes a starting point: the costates ``lam0`` and the time ``t_f`` for a
query ``(x0, xf)``. A proposal is turned into an extremal by
:class:`~auto_optimal_control.generation.ExtremalGenerator` (which finds its
arcs) and into the answer by
:class:`~auto_optimal_control.embedding.Polisher` (which solves exactly and
checks). A wrong proposal costs time, never a wrong answer.

- :class:`ConditionalFlow`: a normalizing flow of affine couplings, the density
  of ``(lam0, log t_f)`` given the endpoints. Several extremals can join the
  same endpoints, so the inverse map is many-valued; a density represents that
  where a regression would average the branches.
- :class:`ExtremalJEPA`: a joint-embedding predictive architecture. A context
  encoder embeds ``(x0, lam0, t_f)``, a target encoder (an exponential moving
  average of an online one) embeds ``xf``, and a predictor maps the first to
  the second. It is a forward model in a learned space; a query inverts it by
  gradient descent on the costates, from any starting proposal.
"""
from auto_optimal_control.learned.data import NetworkOptions, Standardize, costates_of, training_data
from auto_optimal_control.learned.flow import ConditionalFlow, FlowOptions, flow_proposals, train_flow
from auto_optimal_control.learned.jepa import ExtremalJEPA, jepa_refine, train_jepa
from auto_optimal_control.learned.quasimetric import (
    Quasimetric,
    distance,
    embedding_features,
    split_state,
    train_quasimetric,
    waypoint_order,
)

__all__ = [
    "ConditionalFlow",
    "ExtremalJEPA",
    "FlowOptions",
    "NetworkOptions",
    "Quasimetric",
    "Standardize",
    "costates_of",
    "distance",
    "embedding_features",
    "flow_proposals",
    "jepa_refine",
    "split_state",
    "train_flow",
    "train_jepa",
    "train_quasimetric",
    "training_data",
    "waypoint_order",
]


