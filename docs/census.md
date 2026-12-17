# Arm census

The six-joint arm benchmark: minimum-time, jerk-limited motions, each with a
torque limit on every joint. There are four families of cases:

- **`goal<i>@<p>`**: from rest at the origin to one of ten random targets. The
  torque limits are set from the motion with no torque limits. Each joint's
  limit is a fraction `p` of the way from the torque that holds the pose at
  rest to the peak torque the motion uses. 90% clips the top 10% of each
  joint's dynamic torque, and 70% the top 30%.
- **`rest<i>`**: between two random poses, at rest at both ends, with one
  fixed table of torque limits.
- **`vgoal<i>@<p>`, `vrest<i>`**: each case above again, with a limit on every
  joint's rate as well. The rate limits are a fraction of the peak rates of the motion
  limited by jerk alone: `p` for the goals, and 90%, 80% and 70% in turn for
  the rest cases. With jerk control a rate limit has order 2 and a torque limit
  order 1. The cases are frozen in `benchmarks/rate_cases.json`, made by
  `benchmarks/rate_cases.py`. Each row says which limits its answer holds, and which
  ones at the same instant.
- **`pgoal<i>@<p>`, `prest<i>`, `pvgoal<i>@<p>`, `pvrest<i>`**: the census answers that
  swing a joint past its start-to-goal range, again with that joint's angle capped. A
  position limit must contain the start and goal angles, so it binds only where the
  answer overshoots. The motions limited by jerk alone never do; the torque-limited
  answers do, the arm swinging past its target to use the dynamics.
  - **The cap:** each overshooting joint is capped a fraction `p` of the way from its end
    range to its peak there (the goals' `p`; 90%, 80% and 70% in turn for the rest
    cases), as the rate cases cap rates. A side that does not overshoot gets no limit.
  - **The two families:** `pgoal` and `prest` come from the torque-limited answers (17),
    with torque and position limits. `pvgoal` and `pvrest` come from the rate-limited
    answers (10), with torque, rate and position limits: all three orders at once.
  - **The order:** with jerk control an angle limit has order 3, and with a smooth
    control law it is only touched, never ridden (Jacobson, Lele & Speyer 1971).
  - **Where they live:** the cases are frozen in `benchmarks/position_cases.json`, made
    by `benchmarks/position_cases.py`.
The data shown is from the census of 2026-12-17 (the path solves try
Newton with a line search before MINPACK, R90, since 2026-11-26). The rules of `rules.CENSUS_RULES` are on (the orbit census uses the same): R1, R2, R15, R16, R20, R25, R26,
R28, R29, R32, R41, R43, R48, R50, R54, R55, R60, R61, R63, R64, R65, R66, R72, R74, R75,
R78, R90, R91 (which never acts on the arm: see its section of
`notes/structure_certificates.md`) and R95 (exact path tangents, Lemma WS), with
held-set events (R22) and closed-form free arcs (R23) on by default.
R15's portfolio has seven routes: two draws of the offsets, each also at ten times the
secondary weight (R24); the first draw at a hundred times it, once lowering the weight
after the limits and once with them (R45); and at three hundred times it with them. The
routes run in parallel, one case at a time, on 8 physical cores: four at once (the
first, second, fifth and sixth), the other three after 6 s or as soon as one of the four
ends (R72). The census runs its
cases in its main process, so the routes are the only other processes. Each case has 60 s in all (`--cap 60`, the reversed problem
included); a case that takes longer counts as unsolved.

115 of the 117 cases solve, all under 60 s, and 87 of them under 5 s. The mean solve time
of the solved cases is 5.147 s. Every one of the 27 position-limit cases solves, 17 of
them under 5 s; on the page of 2026-11-25, 26 solved, and every one touches the position
limits it was given (Observation O8). Of the 90 older cases 88 solve, 70 under 5 s. Vgoal
0 and vgoal 3 at 70% are the two left (Observation O13). Times are
wall-clock seconds per case, to the millisecond.

The page follows the solver's modules being split into composed parts, which changes no
mathematics: the same 115 cases solve, with the same final times (to $10^{-13}$), in
591.9 s against the page before's 584.3 s. The old and new code run alternately on 18 of
the cases, four times each, took 68.2 s and 69.7 s on average, so the new structure costs
about 2 %. Its kernels were built before the run. A census that also built them, in the
same process, took 631.9 s: time a census only once its kernels are cached.

The page before followed rule R105 (Lemma SE: a state transition matrix that cannot be
integrated to its tolerance is taken again at a looser one), which acts only on
problems with kinks of their own, the orbit transfers under the full forces, and so
never on the arm. Against the page before it (below) it solved the same 115 cases with
the same final times (to $10^{-13}$), and they took 584.3 s against 592.7 s, under the
same desktop client's load; goal 2, pgoal 2 and vgoal 2 at 70% crossed under 5 s by
less than half a second each, and no case moved by more than 4.4 s. R105 never acts on
these cases, so the difference is the runs', not the rule's.

The page before that followed the kernels' C being rewritten by equality saturation (Observation
O24): the same 115 cases solve, with the same final times to $10^{-6}$. Its times are
slower than the last page's (592.7 s against 545.8 s), across most cases rather than a
few. A desktop client was using about two thirds of a core on the census machine
throughout this run and was not running for O24's comparison, which is the likely
cause. In that comparison four censuses
alternating plain and rewritten kernels took 543.4 s and 541.4 s plain against 499.9 s
and 469.3 s rewritten.

The obstacle cases (`ograze<i>`, `oblock<i>`, `owall<i>`: a sphere grazed, a sphere in
the way and a wall across each rest motion, `benchmarks/obstacle_cases.json`) left the
census on 2026-12-02. The solver and `robot.obstacle_limits` still handle them, and
`arm_census.py --obstacles` runs them. On the last page that had them (2026-11-28) 42 of
the 45 solved, 21 under 5 s; every answer touched its obstacle at isolated instants, as
an order-3 limit should, and none passed through it. The paragraphs below that count 162
cases are from those pages.

The solver's derivatives are now exact where it had differences. The offsets' part of
R95's tangent is a sparse vector, since they move only the rows holding a limit's value
(Lemma OF), where a difference of residuals cost an integration a step. A riding
arc's density is the multiplier's generated gradient on its flow, not a difference of
samples. A limit's margin moves at the envelope theorem's rate at its peak (Lemma MR),
which R64 and R16 use in place of secants. The route's column in R2's width step and
Lemma X's rates are Lemmas WS and OF, and the anchors' Newton uses the kernels'
gradients. Against the page before, the 162 cases have 157 solved against 154 and 114
under 5 s against 117. The 154 solved on both take 729.3 s against 693.5 s. Goal 4 and
vgoal 4 at 70% and vrest 4 now solve, in 32.0, 35.9 and 33.7 s, and nothing is lost.
Of the 117 cases only vgoal 0 and vgoal 3 at 70% are left. Every answer is the same,
but block 7's, 6 µs longer.

The path steps now predict from exact tangents (R95, Lemma WS). With the costates and
multipliers scaled by the secondary weight, the extremal field does not depend on it, so
the residual's derivative along the route comes from the solution's own Jacobian, with no
integration. Each step's guess is the cubic Hermite through the last two solutions and
their tangents, in place of the secant. Over the 162 cases the page has 154 solved against
155, 117 under 5 s against 114, and a mean of 4.503 s against 5.138 s; the 153 cases
solved on both pages take 669.6 s against 755.3 s. Rest 12 with rate and position limits
falls from 53.8 to 24.2 s, vrest 12 from 25.6 to 10.3 s and block 10 from 20.9 to 10.5 s,
and wall 11 now solves, in 23.9 s. Goal 4 at 70% (2.9 s before) and vgoal 4 at 70% (38.1 s)
are lost, and vgoal 5 at 80% rises from 1.2 to 21.7 s. On goal 4 the first route ends its
leg on a branch where a multiplier rises, and the exact check rejects it (Observation
O16). Two answers move to another extremal: block 9 is 69.5 ms faster (1.5147 against
1.5842) and block 1 is 6.4 ms slower.

Rest 4 with a position limit now solves, in 32.0 s, and so does graze 10. When a path
solve's chord failed close to its answer, MINPACK took over: 80 to 240 evaluations per
solve, up to 12 s of a slow route. Newton with a fresh Jacobian at each iterate and a line
search now goes first (R90), and MINPACK only if it fails. Of the 117 cases, the 113 solved
on both pages take 481.8 s against 515.9 s. Rest 10 with rate and position limits falls
from 38.4 to 14.8 s, and vgoal 3 at 80% from 29.5 to 24.1 s, but rest 12 with rate and
position limits rises from 46.0 to 53.8 s.

Rest 2 with rate and position limits now solves, in 2.5 s. Its answer had been found and
then rejected for a violation it does not have. Riding a torque limit, a joint's jerk
reached its bound and left it within one integration step. Tested only at the steps'
ends, that change of the held set was missed, so the residual without the STM integrated
a flow off the riding law, while the residual with the STM, whose steps are shorter, saw
it. Newton converged one and the checks judged the other. The guards are now tested at
four points inside each step as well (R78, Lemma HE). The 112 cases solved on both pages
take 500.8 s against 505.2 s. Single cases move both ways, as when any rule changes the
route's numerics: rest 5 with rate and position limits from 24.3 to 14.3 s and vrest 12
from 40.3 to 26.6 s, but vrest 13 from 4.0 to 6.0 s. Four cases that were just under 5 s
are now just over.

Rest 10 with rate and position limits is the first case solved through the reversed
problem (R4). Its reversed problem solved before, but the extremal mapped back did not
propagate: R4 kept each arc's jump as it was, which is right at order 1 but not at order
2. There the jump's second coefficient is the multiplier measure's first moment about the
arc's entry, and reflection measures it from the other end (Lemma F2). With the jump
mapped, the extremal propagates and is accepted. The 111 cases solved before take 472.5 s
against 475.2 s, within the page-to-page noise; the mean rises only because rest 10's
32.7 s is now counted.

Four changes made this. First, four routes start at once and the other three after 6 s
(R72, Observation O7): fewer busy cores run faster (O4), and most cases are won by one of
the first four. Second, the route integrates its path problems to 1e-10 instead of the
exact problem's 1e-12 (R74, Lemma TB). Its solves stop at 1e-6 and its monitors judge at
1e-6, so the integration stays two orders below both, and the exact solve keeps 1e-12.
Third, the parent process takes the answer a route accepted as it is, with its exact
shooting rebuilt around it, and polls the routes every 10 ms: 0.1 to 0.3 s per case, with
the same final times to 1e-15. Fourth, a riding arc's STM comes from FNI's decoupled tangent propagator (R75, Lemma DT).
The arc's state is integrated alone, as before. Per accepted step, one sixth-order step of
the variational equation uses the riding Jacobian at five points, instead of evaluating
the variational right-hand side at all twelve stages. The route needs its Jacobians only
to about 1e-6, and the propagator stays within that. Final times agree to 1e-13. With all seven routes at once and 1e-12 (page 113), 57 cases were under 5 s and the
mean was 5.078 s. The same 87 cases solve, in 299.0 s against 441.8 s.

When all seven routes are busy they run at about half speed (Observation O4). The
winners are spread over every route, so none can be dropped.

- **`goal` and `rest`:** all 45.
- **`vgoal`:** 28 of 30: all ten at 90%, all ten at 80% and eight at 70% (all but goals
  0 and 3).
- **`vrest`:** 14 of 15: all but rest 4.
- **`pgoal`:** all 6. **`prest`:** 10 of 11, all but rest 4. **`pvgoal`:** the one.
  **`pvrest`:** all 9.

Of the rate-limited answers solved before R43, six hold a torque limit and a rate limit
on another joint at the same instant (the nine new ones are not yet read for this): goals 3 and 4 at 90%, goals 0 and 1 at 80%, rest 2 and rest 9.
Goal 3 at 90% also holds `tau4_min` and `w4_min` together, and goal 1 at 80%
`tau5_min` and `w5_max`.

Pick a case to watch it. Its traces turn red where the joint rides its limit: torques
for every case, rates too for a rate-limited one, and for a position-limit case the
capped joints' angles, red where they touch a limit. The page is drawn from the data in
`_static/census/data`. Every pull request that changes the solver or the census
refreshes it before merging; the README's "Merging a pull request" has the command.
Exporting a census adds every case it runs, new ones included:

```bash
python benchmarks/arm_census.py census.jsonl --export docs/_static/census/data [census options]
```

<iframe src="_static/census/index.html" title="Arm census" loading="lazy"
        style="width: 100%; height: 1500px; border: 0;"></iframe>

[Open the census on its own page](_static/census/index.html).
