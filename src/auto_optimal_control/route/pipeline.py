"""Where the solver's rules act, and the protocol they implement.

The route (``active_set.ActiveSetRun``) is a loop of path steps. Each rule of
:mod:`auto_optimal_control.route.rules` acts at one *hook* of that loop, on a trigger,
and its specification there names the lemma it rests on. This module gives the
hooks names, the state a rule sees there (a :class:`StepContext`), and the
protocol a rule implements (:class:`PathRule`). A :class:`Pipeline` holds a
hook's rules in order, so the solver's behaviour at that hook is the
composition of the rules that are on.

Two kinds of rules, by how often they act:

- *Path rules* act once per path step or per event, a few hundred times per
  solve. They are Python objects implementing :class:`PathRule`.
- *Evaluation rules* act in every evaluation of the shooting function,
  thousands of times per solve (junction rows, closed-form arcs, the Newton
  test). They are options of the compiled evaluation, not callbacks.

The hooks of a path step, in order:

``predict``
    The guesses for the step's solve, best first (the secant; R48).
``step failed: size``
    No guess settled: the next, shorter step (R16, R37, R46, halving).
``step accepted: size``
    A guess settled: the next step (R46, R37, growth).

Each rule's on/off switch is the attribute its specification in
:mod:`auto_optimal_control.route.rules` names, so the switches stay the single
source of truth for which rules are on.

The hook map. Every rule's specification names a hook. These are where each
hook acts in the solver; *pipeline* marks the ones implemented by this
module's protocol, and the others are still written inline:

=============================  =====================================  ==========================
hook (rules.py)                where                                  rules
=============================  =====================================  ==========================
predict                        ``advance`` *pipeline*                 R48, secant, last
consistent step (settle)       ``settle`` *pipeline*                  R25 R30 R38 R39 R44, the
                                                                      peak, dead-arc and bound
                                                                      monitors (R18 R28 inside)
step failed                    ``advance`` *pipeline*                 R25 (split), ends, R17,
                                                                      R2, R39, R44, then the
                                                                      size: R16 R37 R46
step accepted                  ``advance`` *pipeline*                 R46 R37, growth
exact rejected                 ``try_exact`` *pipeline*               R20 R21 R32
path step                      ``advance``, ``solve_structure``       R37 (rejection), R50
route start                    ``homotopy.solve``, ``ActiveSetRun``   R1 R13 R24 R45
route failed                   ``portfolio``                          R15 R47
solve failed                   ``reversal.through_reversal``          R4
seed failed                    ``widths.solve_structure``             R8
newborn arc                    ``births.activate``                    R6 R12 R26
structure                      ``structures``, ``touches``            R11 R66
settle failed: density neg.    ``event_margins.split_fraction``       R54
exact rejected (reorders)      ``exact_solves.exact_jump``            R41
not converged (evaluation)     ``SingleShooting.solve_chord``         R55
junction rows (evaluation)     ``arcs.event_evaluation``              R7 R43
evaluation (evaluation)        shooting, kernels                      R9 R10 R10b R22 R23 R60
riding (evaluation)            ``riding.py`` (generated C)            R14
=============================  =====================================  ==========================
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.route.contexts import (
    EXACT_REJECTED,
    PREDICT,
    SETTLE,
    SETTLE_START,
    STEP_ACCEPTED_CAP,
    STEP_ACCEPTED_SIZE,
    STEP_FAILED_RESCUE,
    STEP_FAILED_SIZE,
    STEP_FAILED_SPLIT,
)
from auto_optimal_control.route.path_steps import (
    BirthAhead,
    ContractionCut,
    DegeneratePoints,
    EventsAhead,
    ExactTangentPredictor,
    Grow,
    Halve,
    LastSolution,
    LocatedBirth,
    QuadraticPredictor,
    Resume,
    SecantPredictor,
    TangentPredictor,
)
from auto_optimal_control.route.rescues import (
    ArcsToTheEnds,
    CollapsedTouches,
    DeathSteps,
    ExactSplitsAndBirths,
    FoldTurn,
    SplitStep,
    TieRetry,
    WidthSteps,
)
from auto_optimal_control.route.settle_rules import (
    BoundMonitor,
    DeadArcMonitor,
    FoldMonitor,
    History,
    OrderMonitor,
    SplitLocation,
    ViolationMonitor,
)

if TYPE_CHECKING:
    from auto_optimal_control.route.contexts import (
        ExactContext,
        ExactHit,
        Rescue,
        Retry,
        SettleContext,
        StepContext,
        Verdict,
    )
    from auto_optimal_control.route.settings import Settings

C = TypeVar("C", bound="StepContext | SettleContext | ExactContext", contravariant=True)
R = TypeVar("R", covariant=True)
CtxT = TypeVar("CtxT", bound="StepContext | SettleContext | ExactContext")
AnsT = TypeVar("AnsT")


class PathRule(Protocol[C, R]):
    """A rule acting at one hook of the path step, on that hook's context ``C``.

    ``name`` is the rule's name in :mod:`auto_optimal_control.route.rules` (None for
    the solver's defaults, always on). ``act`` returns the hook's value, an ``R``,
    or None to leave the step to the next rule of the pipeline.
    """

    @property
    def name(self) -> str | None:
        """The rule's name in the rule list, ``None`` if it has none."""
        ...

    @property
    def hook(self) -> str:
        """The hook the rule acts at."""
        ...

    @property
    def fires(self) -> bool:
        """Whether its answers are counted as the rule acting."""
        ...

    def act(self, ctx: C) -> R | None:
        """The rule's answer, or ``None`` to leave it to the next one."""
        ...


def is_on(rule: "PathRule[CtxT, AnsT]", settings: "Settings") -> bool:
    """Whether ``rule`` is on in ``settings``, by its specification's switch.

    Parameters
    ----------
    rule : PathRule[CtxT, AnsT]
        The rule.
    settings : Settings
        The solver's settings.

    Returns
    -------
    bool
        Whether it is on.
    """
    if rule.name is None:
        return True
    from auto_optimal_control.route.rules import BY_NAME, enabled
    if rule.name not in BY_NAME:
        return True
    return enabled(settings)[rule.name]


class Pipeline(Generic[CtxT, AnsT]):
    """A hook's rules in order. ``first`` asks each rule that is on in turn and
    returns the first answer; ``collect`` gathers every answer (for hooks whose
    value is a list, as the predictor's guesses)."""

    def __init__(self, hook: str, rules: "Sequence[PathRule[CtxT, AnsT]]") -> None:
        self.hook = hook
        self.rules = list(rules)
        for r in self.rules:
            assert r.hook == hook, (r, hook)

    def active(self, settings: "Settings") -> "list[PathRule[CtxT, AnsT]]":
        """The hook's rules that are on, in order.

        Parameters
        ----------
        settings : Settings
            The solver's settings.

        Returns
        -------
        list[PathRule[CtxT, AnsT]]
            The rules.
        """
        return [r for r in self.rules if is_on(r, settings)]

    def first(self, ctx: CtxT) -> AnsT | None:
        """The first answer any of the hook's rules gives.

        Parameters
        ----------
        ctx : CtxT
            What the rule sees of the step.

        Returns
        -------
        AnsT | None
            The answer, or ``None``.
        """
        for r in self.active(ctx.solver.settings):
            out = r.act(ctx)
            if out is not None:
                if r.name is not None and r.fires:
                    ctx.solver.diagnostics.fired(r.name)
                return out
        return None

    def answer(self, ctx: CtxT) -> AnsT:
        """:meth:`first`, at a hook whose last rule always answers.

        Parameters
        ----------
        ctx : CtxT
            What the rule sees of the step.

        Returns
        -------
        AnsT
            The answer.
        """
        out = self.first(ctx)
        if out is None:
            raise RuntimeError(f"no rule answered at {self.hook}")
        return out

    def collect(self, ctx: CtxT) -> list[AnsT]:
        """Every answer the hook's rules give, in order.

        Parameters
        ----------
        ctx : CtxT
            What the rule sees of the step.

        Returns
        -------
        list[AnsT]
            The answers.
        """
        return [got for r in self.active(ctx.solver.settings) if (got := r.act(ctx)) is not None]


@dataclass
class Pipelines:
    """Every hook's pipeline, in the order the solver has always used."""

    predict: "Pipeline[StepContext, list[NDArray[np.float64]]]" = field(default_factory=lambda: Pipeline(
        PREDICT, [ExactTangentPredictor(), QuadraticPredictor(), SecantPredictor(), TangentPredictor(),
                  LastSolution()]))
    step_failed_size: "Pipeline[StepContext, float]" = field(default_factory=lambda: Pipeline(
        STEP_FAILED_SIZE, [LocatedBirth(), ContractionCut(), Halve()]))
    step_accepted_size: "Pipeline[StepContext, float]" = field(default_factory=lambda: Pipeline(
        STEP_ACCEPTED_SIZE, [Resume(), Grow()]))
    step_accepted_cap: "Pipeline[StepContext, float]" = field(default_factory=lambda: Pipeline(
        STEP_ACCEPTED_CAP, [DegeneratePoints(), BirthAhead(), EventsAhead()]))
    settle_start: "Pipeline[SettleContext, Verdict]" = field(default_factory=lambda: Pipeline(
        SETTLE_START, [SplitLocation()]))
    settle: "Pipeline[SettleContext, Verdict]" = field(default_factory=lambda: Pipeline(
        SETTLE, [OrderMonitor(), FoldMonitor(), History(), ViolationMonitor(), DeadArcMonitor(),
                 BoundMonitor()]))
    step_failed_split: "Pipeline[StepContext, Retry]" = field(default_factory=lambda: Pipeline(
        STEP_FAILED_SPLIT, [SplitStep()]))
    step_failed_rescue: "Pipeline[StepContext, Rescue]" = field(default_factory=lambda: Pipeline(
        STEP_FAILED_RESCUE, [ArcsToTheEnds(), DeathSteps(), WidthSteps(), TieRetry(), FoldTurn()]))
    exact_rejected: "Pipeline[ExactContext, tuple[ExactHit, Sequence[tuple[str, int]] | None]]" = field(
        default_factory=lambda: Pipeline(EXACT_REJECTED, [CollapsedTouches(), ExactSplitsAndBirths()]))


def default_pipelines() -> Pipelines:
    """The solver's pipelines, every hook's rules in the order it has always used.

    Returns
    -------
    Pipelines
        The pipelines.
    """
    return Pipelines()
