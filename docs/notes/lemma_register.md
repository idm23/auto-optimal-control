# Lemma register

This note lists every lemma the solver's rules rest on, in a form meant for
formalizing later (in Lean with Mathlib, or by hand to journal standard). The
arguments themselves are in `structure_certificates.md`. Each entry records:

- the statement with all its hypotheses;
- the status of the proof;
- what it depends on;
- what a formal proof would need;
- the rules that use it.

Status keys:

| Key | Meaning |
|---|---|
| **proved** | The argument is complete in the note, given the cited standard results. |
| **sketch** | Every step is in place, but one step leans on a standard result whose hypotheses have not been checked in full. |
| **conjecture** | Supported by computation only. Not used to accept an answer. |
| **refutation** | Shows that a candidate rule cannot work. |

Standard results cited, and so prerequisites of any formalization:

| | Result | Where it is used |
|---|---|---|
| S1 | The maximum principle with state constraints, in the direct-adjoining form, with a nonnegative measure (Hartl, Sethi & Vickson 1995, Thm 4.1), plus its relation to the indirect (BDD) form | H, J, K, Q |
| S2 | The implicit function theorem, and Hadamard's lemma (a smooth function that vanishes on $w = 0$ is $w$ times a smooth function) | E |
| S3 | Smooth dependence of ODE solutions on initial values, times and parameters, including backward integration | E, R10 |
| S4 | Sard's theorem, or the weaker fact that a $C^1$ image of a lower-dimensional manifold is Lebesgue-null | D |
| S5 | Variational inequalities for convex minimization over a convex set | J, I′, Q |
| S6 | The kinetic energy is $\tfrac12 \dot q^\top M(q) \dot q$ for the Newton-Euler model | A |
| S7 | Danskin's theorem: directional derivatives of $\max_{t \in T} \phi(t, s)$ over a compact $T$ | N, V2 |
| S8 | The parametric transversality (Sard) theorem, as in Chow, Mallet-Paret & Yorke (1978) | V3, V5 |
| S9 | Pseudo-arclength continuation through a simple fold (Keller 1977) | V4 (E8) |

Mathlib has S2 (`HasStrictFDerivAt.implicitFunction`), S5 (as first-order
optimality on convex sets), S4 for $C^1$ maps between equal dimensions
(`MeasureTheory.addHaar_image_eq_zero_of_differentiableOn_of_addHaar_eq_zero`),
and ODE existence and Lipschitz dependence (`IsPicardLindelof`, Gronwall).
Smooth dependence of ODE flows on data (S3) is partial. S1 is not in Mathlib
and would be the largest piece of work. Every lemma below that uses S1 can be
stated *relative to* S1, taking its conclusions as hypotheses, and formalized
that way first.

## The class

Throughout:

- $\dot x = F(x) + G u$ with $G$ constant and of full column rank (C1);
- the running cost is $1 + \tfrac\varepsilon2 u^\top R_0 u$ with
  $R = \varepsilon R_0 \succ 0$ constant (C2);
- $U = \prod_k [m_k - r_k, m_k + r_k]$ is a box;
- each limit $g(x) \le 0$ has order 1, with $\dot g = a(x)^\top u + d(x)$ and
  $a = G^\top \nabla g$ (C3).

For the arm, $a = \pm M(q)_{i,:}$ with $M \succ 0$ (C4). The *holdability
margin* is
$$m(x) = \sum_k |a_k(x)|\, r_k - |a(x)^\top \bar u + d(x)|, \qquad \bar u = m .$$
The *corner* for $g$ at $x$ is the vertex $u^v$ of $U$ that minimizes
$a^\top u$ when $a^\top \bar u + d > 0$, and maximizes it otherwise. The
margin is zero exactly when the corner is the only control that holds $g$.

## Entries

### A. Positive definite mass matrix — proved

- **Statement.** If every link's inertia about its centre of mass is positive
  definite and every joint axis is a unit vector, then $M(q) \succ 0$ for all $q$.
- **Depends on.** S6.
- **To formalize.** A serial chain as a list of links; the angular velocity
  of link $i$ as $\sum_{l \le i} \dot q_l z_{l-1}$; the "first nonzero rate"
  argument. Elementary linear algebra once S6 is stated as a definition.
- **Used by.** Certificate C4; Lemma B.

### B. Nonsingular riding — proved

- **Statement.** Assume C2, C3 and C4. Let $S$ be a set of limits on distinct
  joints and $B$ a set of held controls disjoint from $S$. Then the KKT
  matrix $K = \begin{pmatrix} R & C^\top \\ C & 0 \end{pmatrix}$, with
  $C = (\sigma_S M_{S,:};\ E_B)$, is nonsingular. The riding control is
  $C^\infty$ wherever $S$ and $B$ are fixed.
- **Depends on.** A; C5 for smoothness.
- **To formalize.** Pure linear algebra: a principal submatrix of a positive
  definite matrix is positive definite, and the saddle-point matrix lemma.
  This is a good first target.
- **Gap.** It says nothing when $S \cap B \ne \emptyset$, that is, at the
  edge of the holdable set.
- **Used by.** Riding code; Lemma E (H0).

### SP. The riding law sees the costates only through $F_u^\top\lambda$ — proved

- **Statement.** Let $H = L(x, u) + \lambda^\top f(x, u)$ with $f$ affine in $u$,
  $f = f_0(x) + F_u(x)\,u$, and let the ridden limits' rates
  $h_k^{(q_k)} = A_k(x)\,u + b_k(x)$ and the control bounds depend on $x$ only. Then
  on a riding arc the control and the multipliers $(u, \mu)$ (Lemma B's system, held
  controls included) depend on $\lambda$ only through $F_u(x)^\top\lambda$. So for
  every costate $\lambda_j$ whose row $j$ of $F_u$ is zero,
  $\partial(u, \mu)/\partial\lambda_j = 0$ on the arc.
  - For a jerk chain, $\dot x = (\dot q, \ddot q, u)$, $F_u = (0; 0; I)$: the law moves
    with $\lambda_{\ddot q}$ alone. 12 of the six-joint arm's 18 costates do not move it.
- **Proof.** In Lemma B's system, $R = \partial^2 H/\partial u^2 = \partial^2 L/\partial u^2$
  (since $f$ is affine in $u$), and the limits' rows and the bounds are functions of $x$.
  The right-hand side's first block is $-\partial H/\partial u|_{u=0} =
  -\partial L/\partial u(x, 0) - F_u(x)^\top\lambda$. So $\lambda$ enters only there,
  through $F_u^\top\lambda$, and by the implicit function theorem the solution is a
  function of $(x, F_u^\top\lambda)$ wherever the held set is fixed. ∎
- **What it saves.**
  - The riding Jacobian needs $\mathrm{d}(u, \mu)/\mathrm{d}z$: one solve with the
    factored system per column of $z$. By SP, the columns of the costates outside
    $F_u$'s rows have a zero right-hand side, so their solution is zero, and their
    terms in the costate rows' Jacobian need no products.
  - The code tests for a zero right-hand side at run time. That is exact, and it
    covers further zeros that SP does not predict.
  - On goal 3 at 80% ($k = 100$, release rules) this takes 45.1 s to 43.5 s, with the
    route unchanged.
- **Depends on.** B.
- **Used by.** The riding kernels (`riding.py`: `r_sensitivity`, `riding_rhs_jac`).

### SP2. A riding needs only its own roots — proved

- **Statement.** On a boundary arc riding set $S$, with roots $k(S)$, the multipliers of
  the other roots are zero ($\mu_k = 0$ for $k \notin k(S)$). So the arc's right-hand
  side, its Jacobian and its multipliers' sensitivities read only:
  - the rows $(A_k, b_k)$ of its own roots;
  - their rate gradients $\nabla_x g_k^{(q_k)}$;
  - $L_x = \sum_{k \in k(S)} \mu_k \nabla_x g_k^{(q_k)}$.
- **Proof.** Lemma B's system has one row per limit of $S$, and the costates' equation
  carries $\sum_k \mu_k \nabla_x g_k^{(q_k)}$ with $\mu$ zero off $S$. ∎
- **What it saves.** The generated code computed every root's rows and gradients at each
  evaluation. On the arm's rate-limited problem the tape counts are:

  | | all 12 roots | one torque root |
  |---|---|---|
  | rows | 3,207 steps | 251 (joint 6) to 2,562 (joint 1), about 1,500 on average |
  | gradients | 14,173 steps | 700 to 5,492 |
  | $\mu$-weighted $L_x$ | 6,491 steps | — |

  The rate roots take none: their rows are constant (T″). Each root now has its own
  rows and gradient function. A set uses its own roots' functions where their steps
  add up to less than 0.8 of the whole, a table fixed when the code is generated, and
  takes $L_x$ from its roots' gradients.
- **Seen.** On goal 3 at 80% ($k = 100$, release rules with R60): 34.8 s to 30.7 s. The
  arm's Jacobians pass the same central-difference test.
- **Depends on.** B.
- **Used by.** The riding kernels (`riding.py`: `r_limits_of`, `r_gx_of`, `r_lx_of`).

### C. The old path makes births coincide — proved

- **Statement.** Take the route $o(s) = (1 - s)(p + \epsilon)$ from the
  unconstrained solution. Limit $c$ is born at
  $s_c = \epsilon_c / (p_c + \epsilon_c)$, provided no other limit is born
  before it.
- **To formalize.** Trivial once "the extremal does not depend on inactive
  offsets" is a hypothesis.
- **Used by.** Motivation for R1.

### D. Random offsets separate events — sketch

- **Statement.** If $\mathcal{E}_2 \subset \mathbb{R}^N$ is a countable
  union of $C^1$ submanifolds of dimension at most $N - 2$, and $o(0)$ has a
  density, then almost surely the ray $\{(1 - s)\, o(0)\}$ misses
  $\mathcal{E}_2$ for $s < 1$.
- **Depends on.** S4, in the form "the $C^1$ image of an $(N-1)$-manifold
  in $\mathbb{R}^N$ is null".
- **Gap.** The hypothesis on $\mathcal{E}_2$ is not proved for the class. It
  needs a transversality argument: each event is a regular level set, by
  Lemma E's L1 to L3. Formalize the conditional statement first.
- **Used by.** R1, R15.

### E. Birth normal form (two-sided, interior jerks) — proved

- **Statement.** Assume:
  - H0: C2 to C4, with the jerks strictly interior at the contact $t^*$;
  - L1: $\ddot g(t^*) < 0$;
  - L2: the shooting Jacobian $\Phi_v$ is nonsingular;
  - L3: the peak excess crosses zero transversally, $\pi_c'(s^*) \ne 0$.

  Then the shooting system with the new arc of width $w$ and jump
  $\pi = w \tilde p$ has a unique smooth branch $(v, t_m, s, \tilde p)(w)$
  near $w = 0$, and $s - s^* = -\ddot g\, w^2 / (8 \pi_c') + O(w^3)$.
- **Depends on.** B, S2, S3, and the envelope theorem.
- **To formalize.** The determinant factorization of step 4 is linear
  algebra. Step 3 needs Hadamard's lemma in the parameter $w$. The flows
  are taken as smooth maps by hypothesis (S3).
- **Gap.** Jerks at bounds at $t^*$ (a corner contact) are not covered; see
  the one-sided entry below.
- **Used by.** R2, R10, R26 (a violation separated from its limit's arc by a
  stretch with $g < 0$ is a birth, not a widening), R32 (a birth the exact
  check sees below the route's threshold).

### F. Time reversal — proved

- **Statement.** Suppose involutions $\mathcal{R}$ on states and $\Sigma$
  on controls satisfy all of:
  - $f(\mathcal{R}x, \Sigma u) = -\mathcal{R} f(x, u)$;
  - $L(\Sigma u) = L(u)$;
  - the set of limits is mapped to itself;
  - $\Sigma U = U$.

  Then extremals map to extremals by $\tilde x(t) = \mathcal{R} x(T - t)$,
  $\tilde\lambda(t) = -\mathcal{R}\lambda(T - t)$, and
  $\tilde\mu(T - t) = \pi - \mu(t)$ on order-1 arcs.
- **Depends on.** The extremal conditions as a definition, so that S1 is not
  needed.
- **To formalize.** Direct computation. A good first target.
- **Used by.** R4.

### F2. Time reversal of an order-2 arc's jump, and of a touch — proved

- **Statement.** Under Lemma F's reversal $t \to T - t$, an order-2 arc on
  $[t_{\rm in}, t_{\rm out}]$ with multiplier measure $\eta$ (atoms at its ends
  included) maps to the arc on $[T - t_{\rm out}, T - t_{\rm in}]$ with the reflected
  measure. Its jump $(\pi_1, \pi_2) = (\nu_{\rm in} - \mu'(t_{\rm in}^+),\, \mu(t_{\rm in}^+))$
  maps to
  $$(\tilde\pi_1, \tilde\pi_2) = (\pi_1,\; \pi_1 (t_{\rm out} - t_{\rm in}) - \pi_2).$$
  An order-1 arc's jump and a touch's atom (any order) are unchanged.
- **Proof.** Take $\mu(t) = \int_{(t, t_{\rm out}]} (\tau - t)\, d\eta(\tau)$ (H2's
  potential).
  - Then $-\mu'(t_{\rm in}^+)$ is the mass of $\eta$ on $(t_{\rm in}, t_{\rm out}]$.
    So $\pi_1$ is the total mass $M$, and $\pi_2 = \int (\tau - t_{\rm in})\, d\eta$ is
    the first moment about the entry.
  - Reflection preserves the measure and swaps the ends. The mass stays $M$, and the
    moment about the new entry is
    $\int (t_{\rm out} - \tau)\, d\eta = M (t_{\rm out} - t_{\rm in}) - \pi_2$.
  - An order-1 jump is the mass (F). A touch is one atom. $\square$
- **The gap it closes.** R4 kept every jump as it was, which is right only at order
  1, or for an arc symmetric in time ($\pi_2 = M w / 2$). On a rate-limited problem the
  mapped extremal then had the wrong costate after each order-2 entry. Its riding was
  infeasible there, and the map failed (`boundary_multiplier` code 4).
- **Seen.** Pvrest 10 (torque, rate and position limits), route 6.
  - The reversed problem solved, but the mapped extremal did not propagate.
  - With F2 it propagates and is accepted, so the case solves through R4.
  - A unit test checks the map against an explicit asymmetric measure (atoms at both
    ends, a density between).
- **Depends on.** F, H2.
- **Used by.** R4.

### G. Cyclic coordinates — proved

- **Statement.** If $x_k$ appears nowhere in the dynamics, costs or limits,
  then $\lambda_k$ is constant.
- **To formalize.** One line.

### H. The multiplier does not rise — proved, relative to S1

- **Statement.** In the indirect form $H + \sum_c \mu_c \dot g_c$, on each
  order-1 arc of $c$: $\mu_c \ge 0$, $\dot\mu_c \le 0$,
  $\mu_c(t_{\rm out}) = 0$ (off the corner; see K) and
  $\mu_c(t_{\rm in}^+) = \pi_c$. This holds for each limit separately,
  also while other limits are active.
- **Depends on.** S1 (the measures $\eta_c \ge 0$), and the identity
  $\lambda_{\rm ind} = \lambda_{\rm dir} - \sum_c \mu_c \nabla g_c$.
- **To formalize.** Given S1's conclusions as hypotheses, it is
  differentiation and sign bookkeeping.
- **Used by.** Acceptance (the $\dot\mu \le 0$ check), R5, R33 (which arc R5
  splits: H holds per limit, and scaling $g_c$ scales $\mu_c$).

### H2. On an order-2 arc the multiplier is convex, falls and ends at zero — proved, relative to S1

- **Statement.** Let $c$ be a limit of order 2 ($g$ and $\dot g$ free of the
  controls, $\ddot g$ affine in them), ridden on $[t_{\rm in}, t_{\rm out}]$, with
  $\mu$ the multiplier of $\ddot g$ in the indirect form $H + \mu \ddot g$ and
  $\lambda$ continuous at the exit. Then on the arc
  $$\mu \ge 0, \qquad \dot\mu \le 0, \qquad \ddot\mu \ge 0, \qquad \mu(t_{\rm out}) = 0,$$
  and the entry jump $\pi = (\pi_1, \pi_2)$, with
  $\lambda(t_{\rm in}^+) - \lambda(t_{\rm in}^-) = -\pi_1 \nabla g - \pi_2 \nabla \dot g$
  (the sign convention of order 1's $\pi \nabla g$), has $\pi_2 = \mu(t_{\rm in}^+) \ge 0$ and
  $\pi_1 \ge 0$. So $\pi_2$ is the largest value of $\mu$ on the arc, and the arc
  carries no multiplier past its entry when $\pi_2 = 0$. As H, this holds for each
  limit separately, also while other limits are active.
- **Proof.** In the direct form the limit is adjoined with a measure
  $d\eta \ge 0$ on $[t_{\rm in}, t_{\rm out}]$: a density $\eta$ inside and atoms
  $\nu_{\rm in}, \nu_{\rm out}$ at the junctions (S1). Try
  $\lambda_{\rm ind} = \lambda_{\rm dir} + a \nabla g - \mu \nabla \dot g$ on the arc, with
  $\dot\lambda_{\rm dir} = -\partial_x(L + \lambda_{\rm dir} f) - \eta \nabla g$.
  With $\dot g = \nabla g\, f$, $\ddot g = \nabla \dot g\, f$ and the identity
  $\tfrac{d}{dt}\nabla h + \nabla h\, f_x = \nabla \dot h$ along the motion (for $h$
  free of $t$), differentiating and comparing with
  $-\partial_x (L + \lambda_{\rm ind} f + \mu \ddot g)$ leaves
  $$(\dot a - \eta)\,\nabla g + (a - \dot\mu)\,\nabla \dot g = 0 .$$
  So, where the two gradients are independent (Lemma B's rank), $a = \dot\mu$ and
  $\ddot\mu = \eta \ge 0$; the $u$-terms agree because $\dot g$ is free of $u$. Past
  the exit the two costates are equal and $\lambda_{\rm ind}$ is continuous, while
  $\lambda_{\rm dir}$ jumps by $-\nu_{\rm out} \nabla g$: so $\mu(t_{\rm out}) = 0$ and
  $\dot\mu(t_{\rm out}) = -\nu_{\rm out} \le 0$. A convex function that ends at zero
  with a slope $\le 0$ has $\dot\mu \le 0$ and $\mu \ge 0$ before:
  $\mu(t) = \nu_{\rm out}(t_{\rm out} - t) + \int_t^{t_{\rm out}} (s - t)\, \eta(s)\, ds$.
  At the entry, $\lambda_{\rm dir}$ jumps by $-\nu_{\rm in} \nabla g$ and
  $\lambda_{\rm ind}$ by $-(\nu_{\rm in} - \dot\mu(t_{\rm in}^+))\nabla g - \mu(t_{\rm in}^+)\nabla \dot g$,
  so $\pi_2 = \mu(t_{\rm in}^+)$ and
  $\pi_1 = \nu_{\rm in} + \nu_{\rm out} + \int \eta \ge 0$. $\square$
- **Seen.** On the rejected answer of `vgoal0@80` (2026-11-18), the order-2 arcs
  that the theorem allows (`w4_min`, `w6_max`) have $\mu$ convex and falling to 0,
  with $\pi_2 = \mu(t_{\rm in}^+)$ to six digits. `w5_max` and `w2_min` have
  $\pi_2 < 0$. Along the route, $\mu$ on `w5_max` first rises inside the arc
  (about $|o| = 1.25$), dips below zero there, and only then does $\pi_2$ turn
  negative.
- **Depends on.** S1, B (independent gradients on the arc).
- **Used by.** Acceptance ("mu negative" applies at every order; R36 adds the rise
  check at order 2), R36's split of an order-2 arc where $\mu$ rises, and R43's junction
  rows: $\mu(t_{\rm out}^-) = 0$ at the exit and $\mu(t_{\rm in}^+) = \pi_2$ at the entry,
  simple roots in place of $H$ continuity.

### H′. An arc whose entry multiplier reaches zero dies without moving the motion — proved, relative to S1

- **Statement.** Let $c$ be an order-1 limit ridden on an arc, and suppose
  that along the route its entry multiplier $\pi_c(s) \to 0^+$ as
  $s \to s^*$ with the arc's width staying positive. At $s^*$ the extremal
  also solves the structure without the arc, with the arc's stretch free and
  $g_c \equiv 0$ on it. Past $s^*$, keeping the arc gives $\pi_c < 0$, which
  H forbids. So the only regular continuation is the structure without the
  arc: a death by multiplier, where E2 is a death by width.
- **Proof.**
  1. By H, $0 \le \mu_c \le \pi_c$ on the arc, so $\mu_c \equiv 0$ there at
     $s^*$, and with it $\eta_c = -\dot\mu_c \equiv 0$.
  2. The costate's entry jump is $\pi_c \nabla g_c = 0$.
  3. With $\mu_c = 0$, the minimum condition on the arc is the free one, so
     the riding control is the free minimizer, and the free minimizer keeps
     $\dot g_c = 0$.
  4. So the free flow from the arc's entry state, with the same costate,
     reproduces the arc. Every equation of the structure without the arc
     holds. $\square$
- **Gap.** After $s^*$ the freed stretch may rise above the limit: at
  $s^*$ its peak monitor is zero on a whole interval, not at an isolated
  point. If it does rise, the event is not regular (E9), and the route sees
  a violation that brings back an arc.
- **Evidence.**
  - Goal 5 at 70%: `tau2_min` carried $\pi \approx 5.5 \times 10^{-5}$
    when `tau3_min` was born beside its exit. The birth pushed it to
    $-5.4 \times 10^{-4}$. The route kept the arc for 100 s, $\pi$ fell to
    $-2.4 \times 10^{-2}$, and its exit and `tau3_min`'s crossed back and
    forth.
  - Goal 3 at 80%: the same arc went from about $2 \times 10^{-5}$ to
    $-1.7 \times 10^{-3}$ at `tau3_min`'s activation.
- **Used by.** R31.

### I. Contacts are holdable — proved

- **Statement.** If $u(t) \in U$ a.e., $g(x(t)) \le 0$ near $t^*$ and
  $g(x(t^*)) = 0$ at an interior time, then $m(x(t^*)) \ge 0$. Convexity and
  compactness of $U$ are all that is needed.
- **Depends on.** Continuity of $x(t)$, $a$ and $d$.
- **To formalize.** Elementary real analysis: the image of $U$ is a
  compact interval that varies continuously with $x$, and a positive lower
  bound on $\dot g$ gives a contradiction. A good first target.
- **Used by.** R6, R8, R14.

### I′. A peak on the edge is a corner — proved

- **Statement.** At an interior maximum of $g$ along an admissible motion,
  $m \ge 0$, with equality iff $u(t^*)$ is the corner on every $k$ with
  $a_k \ne 0$.
- **To formalize.** The triangle inequality, with its equality case.
- **Used by.** R6 (one-sided).

### J. Junctions are tangential, bounds or not — proved, relative to S1

- **Statement.** Assume C1, C2 and a convex $U$. At an entry or exit of an
  order-1 arc, with no other limit changing there, the control is
  continuous and $a^\top u + d = 0$ on both sides.
- **Depends on.** S1 (a jump $\nu \ge 0$ of the costate at the junction),
  S5.
- **To formalize.** Add the two variational inequalities to get
  $\nu\, a^\top(u^+ - u^-) \ge \|u^+ - u^-\|_R^2$, then use the sign of
  $a^\top(u^+ - u^-)$ from the side conditions. Short once S1 is a
  hypothesis.
- **Used by.** R7.

### J′. Coincident junctions are tangential too — proved, relative to S1

- **Statement.** Assume C1, C2 and a convex $U$. At an instant $t^*$ where several
  limits of order 1 or 2 enter, leave or are touched at once, the control is
  continuous.
- **Proof.** S1 gives $\lambda^+ - \lambda^- = -\sum_c \nu_c \nabla g_c$, with atoms
  $\nu_c \ge 0$. For a limit of order 2, $\dot g_c = \nabla g_c F$ is free of $u$, so
  $G^\top \nabla g_c = 0$. Hence $G^\top(\lambda^+ - \lambda^-) = -\sum_{q_c = 1} \nu_c a_c$:
  only the order-1 atoms reach the control. The pointwise minimisation on each side
  gives (S5) $(R u^\pm + G^\top \lambda^\pm)^\top (v - u^\pm) \ge 0$ for all $v \in U$.
  Taking $v = u^\mp$ and adding gives
  $$\|\Delta u\|_R^2 \le \sum_{q_c = 1} \nu_c\, a_c^\top \Delta u, \qquad \Delta u = u^+ - u^-.$$
  For an order-1 limit, each case gives $a_c^\top \Delta u \le 0$:
  - entering: $\dot g_c(t^{*-}) = d_c + a_c^\top u^- \ge 0$, since $g_c$ rises to 0,
    and $\dot g_c = d_c + a_c^\top u^+ = 0$ on the arc;
  - leaving: the same with the sides exchanged;
  - touched: $\dot g_c(t^{*-}) \ge 0 \ge \dot g_c(t^{*+})$;
  - ridden through $t^*$: $\dot g_c = 0$ on both sides.

  So the right-hand side is $\le 0$, and $\Delta u = 0$. $\square$
- **Consequence.** Every junction row that encodes the control's continuity (rate rows,
  multiplier rows, R43's rows) is necessary at a coincidence too.
- **Depends on.** S1, S5.
- **Used by.** X.

### X. Two entries at one instant: where the orders meet, and when they continue each other — proved, relative to J′ and B (regularity assumed)

- **Setting.** Limit $A$ has order 1, with $a_A = (\nabla g_A G)^\top$. Limit $B$ has
  order 1 or 2, with $b_B$ the gradient in $u$ of its first rate that depends on $u$.
  The two are on distinct joints, so $a_A$ and $b_B$ are independent (B).
  - Structure $\mathcal A$ enters $A$ first: free, then $\{A\}$, then $\{A, B\}$.
  - Structure $\mathcal B$ enters $B$ first: free, then $\{B\}$, then $\{A, B\}$.

  Each is a square system $R_{\mathcal A}(s, w, t_A, t_B) = 0$ or
  $R_{\mathcal B}(s, w, t_A, t_B) = 0$, with the same unknowns and the route's
  parameter $s$. Write $\delta = t_B - t_A$. $\mathcal A$'s solution is valid where
  $\delta \ge 0$, and $\mathcal B$'s where $\delta \le 0$.
- **(i) The joint junction.** At a solution with $t_A = t_B = t^*$ and the control
  interior to $U$ there, J′ and B give the conditions of a joint entry:
  - the states: $g_A = 0$, plus $g_B = \dot g_B = 0$ (order 2) or $g_B = 0$ (order 1);
  - the multipliers: $\mu_A(t^{*+}) = \pi_A$ and $\mu_B(t^{*+}) = \pi_B$, with
    $\pi_B$ the coefficient that reaches the control (the second, $\pi_2$, at order 2).

  For the multipliers, subtract the stationarity of the free law from that of the
  joint riding law, at the same $u$: $(\mu_A - \pi_A) a_A + (\mu_B - \pi_B) b_B = 0$.
  Counting, the joint entry has one fewer unknown than two separate entries and the
  same number of conditions. So it is overdetermined by one, and occurs only at
  isolated values of $s$ (a hypersurface $\Sigma$ in the space of route parameters).
- **(ii) Both orders meet there.** The joint point solves $R_{\mathcal A}$ and
  $R_{\mathcal B}$ at $\delta = 0$. In $\mathcal A$ at zero width, the arc $\{A\}$
  starts from $\lambda' = \lambda^- - \pi_A \nabla g_A$. The free control $u$
  (interior, so stationary for $\lambda^-$) satisfies the riding law there:
  - its stationarity, since
    $R u + r_0 + G^\top \lambda' + \mu_A a_A = (\mu_A - \pi_A) a_A = 0$, where $r_0$ is the
    cost's linear term in $u$;
  - and $\dot g_A = 0$, which holds at the joint point.

  So $\mathcal A$'s entry row for $A$ holds, and $B$'s entry rows are the joint ones.
  $\mathcal B$ is the same with the roles exchanged.
- **(iii) Crossing or fold.** Let both Jacobians in $(w, t_A, t_B)$ be nonsingular at
  the joint point. By the implicit function theorem each order has a unique smooth
  branch through it, and the gaps along them are
  $\delta_{\mathcal A}(s) = \alpha (s - s^*) + O(|s - s^*|^2)$ and
  $\delta_{\mathcal B}(s) = \beta (s - s^*) + O(|s - s^*|^2)$. Take the crossing
  transversal: $\alpha, \beta \ne 0$.
  - If $\alpha\beta > 0$, exactly one order is valid on each side of $s^*$, and it
    continues the other: E5.
  - If $\alpha\beta < 0$, both orders are valid on one side, and neither has a
    solution near the joint point on the other. The coincidence is a fold of the
    route's solution curve, which turns back in $s$ there.

  Both $\delta_{\mathcal A}$ and $\delta_{\mathcal B}$ vanish exactly on $\Sigma$, so
  their gradients in the route's parameters are both normal to it. The sign of
  $\alpha\beta$ is therefore a property of the point of $\Sigma$, not of the
  direction the route crosses it in. $\square$
- **Consequence.** A route that reaches a fold with $s$ increasing finds each order's
  solution on its invalid side (the churn of goal 1 at 70%). No reorder, tie or drop
  of an arc can continue it there. The solution curve continues on the other order's
  branch with $s$ decreasing, which is a turning point. Following it needs arclength
  continuation (Allgower and Georg), not steps in $s$.
- **To check where it is used.**
  - $\alpha$ and $\beta$ come from each order's Jacobian and $\partial_s R$ at a
    converged point near the coincidence: the tangent of the branch, at no extra
    integration.
  - The hypotheses are the control interior at $t^*$ (the box margins), B's rank for
    the pair, and both Jacobians nonsingular.
  - Where any of these fails, the lemma is silent. The cases are Lemma K's corner, a
    singular riding set, or a degenerate junction.
- **Gap.** The $O(|s - s^*|^2)$ terms are uniform only while the Jacobians stay
  nonsingular. This is a standard implicit-function-theorem estimate, but not yet
  written out.
- **Seen.** Where the route solves both orders of a crossed pair at one step and both
  come out crossed (the churn), $\alpha$ and $\beta$ come from each order's tangent
  $-J^{-1}\partial_s R$ along the route's direction.
  - *Goal 1 at 70%, before R43 (2026-11-19).* At the entries of `tau5_min` and `w3_max`,
    $\alpha\beta < 0$ every time. But the Jacobians were near-singular: equilibrated
    condition about $10^{10}$, $\sigma_{\min} \approx 10^{-9}$. The weak direction was
    an order-2 entry's $(t_{\rm in}, \pi_2)$ against its tangency and $H$-continuity
    rows, elsewhere in the structure. At a tangential order-2 entry $g$, $\dot g$ and
    (by J′) $\ddot g$ vanish, so no row fixes $t_{\rm in}$ to first order: the double
    root R43 removes. The fold reading there is not reliable, and the case solves with
    R43.
  - *With R43.* Most churn points are well conditioned: equilibrated condition about
    $10^5$. Goal 0 at 70% has two exits, `w5_max` and `tau5_max`: $\alpha = -0.011$,
    $\beta = +0.062$. Goal 4 at 70% has the exit of `w5_max` and the entry of
    `tau4_max`: $\alpha = -1.1$, $\beta = +2.1$. Both show the fold signature.
  - The free law evaluated at $t^*$ has jerks at their bounds in both cases, but the
    motion is not on the free law there. It rides other limits through $t^*$: `w2_min`,
    `w3_min` and `w4_min` in goal 0 at 70%, `w4_max` in goal 4 at 70%. The riding
    controls of all four arcs around $t^*$ hold no jerk at a bound. The pair's control
    gradients are independent: normalized $\sigma_{\min}$ 0.37 and 0.99.
- **(iv) Held controls.** "Control interior" can be relaxed to "the same held set
  $\mathcal H$ on all four arcs at $t^*$". The held controls sit at their bounds, with
  strictly positive bound multipliers, so $\mathcal H$ is locally constant. Write $F$
  for the free controls. Then:
  - J′ holds as it is, since it needs only a convex $U$.
  - The free law and every riding law are stationary in $u_F$ only, with $u_{\mathcal H}$
    fixed: $\big(R u + r_0 + G^\top \lambda + \sum_c \mu_c a_c\big)_F = 0$.
  - The proof of (i) runs over the components in $F$:
    $(\mu_A - \pi_A)(a_A)_F + (\mu_B - \pi_B)(b_B)_F = 0$. So $\mu_A = \pi_A$ and
    $\mu_B = \pi_B$ follow whenever $(a_A)_F$ and $(b_B)_F$ are independent.
  - (ii) and (iii) are unchanged.
  - The independence is B's rank condition for the pair restricted to $F$. It holds when
    the pair's own controls are free and distinct, since a positive definite mass matrix
    makes the $2 \times 2$ minor on those components nonsingular. It can also hold for two
    limits of one joint.
  - Exits follow from entries by exchanging the sides, and a hand-over by combining the
    two.
- **(v) A background riding set.** Limits ridden through $t^*$ (a set $S_0$ on every
  arc) change nothing in (i) to (iii). "Free" becomes "riding $S_0$", and the rank
  condition is B's for all of $S_0 \cup \{A, B\}$. For a hand-over (one exit, one entry)
  the rows of both orders hold at the joint point:
  - the control and $\lambda^+$ are the same on the joint arc and on the arc after the
    exit;
  - subtracting the two stationarities leaves
    $\sum_c (\mu_c - \mu_c')\, a_c + \mu_{\rm exit}\, a_{\rm exit} = 0$ over $S_0$ and the
    entering limit;
  - independence then gives $\mu_{\rm exit} = 0$, the exit row, in both orders.
- **Applied, with R43.** Goal 0 at 70% (two exits of joint 5's limits, over riding
  `w2_min`, `w3_min`, `w4_min`) and goal 4 at 70% (`w5_max` leaving where `tau4_max`
  enters, over riding `w4_max`) satisfy the hypotheses:
  - interior riding controls;
  - B's rank, checked on the pair;
  - nonsingular Jacobians, raw condition 1.7e11 and 4.5e11 against about 1e15 before
    R43.

  And $\alpha\beta < 0$. Under X they are genuine folds: no structure with the pair
  adjacent continues the route forward there.
- **What a genuine fold asks of the route.** The solution curve continues on the other
  order's branch with $s$ decreasing, until another event changes the structure. Steps
  in $s$ cannot follow it, but arclength continuation can (Allgower and Georg): take the
  other order, and step back along its branch. This only steers. Whether the turned
  curve reaches $s = 1$ is the global question of homotopy path-following: it does when
  the solution set is a bounded regular one-manifold through the start. That is not
  shown here.
- **Followed, R44 (2026-11-19).** At the folds of goals 0 and 4 at 70%, R44 takes the other
  order's branch and follows it by arclength, toward the leg's other end and turning at
  any further fold.
  - In goal 4 at 70% the branch leads back to the leg's start without a second fold. The
    curve through the fold joins two solutions at the start, and does not reach the
    target on this leg's line in the offsets.
  - In goal 0 at 70% the backward run stalls among collapses of short arcs.
  - So these answers lie on another component of the solution set. Reaching them takes
    another path in the offsets, or a structure that differs away from the pair.
- **Used by.** The diagnosis of the entry swaps; R44.

### K. A forced exit is a corner, and its rate row is the margin — proved, relative to S1

- **Statement.** Under J, with $a_k \ne 0$ for all $k$: an exit on the edge
  ($m = 0$) has the corner as its control on both sides. Wherever the free
  law is at that corner, the rate row equals $\mp m(x)$.
- **Depends on.** J, I′.
- **Used by.** R7, R9.

### L. A touch at the corner is degenerate — proved (refutation)

- **Statement.** If the free control is saturated at the corner on an
  interval after a touch at $t_c$, then the costate jump $-\nu\nabla g$ does
  not change the control there. The shooting residual is locally
  independent of $\nu$, and its Jacobian is singular.
- **Depends on.** The box projection is locally constant where saturated.
  Here $G^\top\nabla g = a$ moves the unclipped control along $-R^{-1}a$,
  which keeps it outside the box on the saturated side.
- **Gap.** "On an interval" needs a strict-saturation margin. A formal
  statement should assume the unclipped control is at least $\delta > 0$
  outside the box on $(t_c, t_c + h)$.
- **Used by.** Refutes R12.

### CJ. Conjugate times are where the Jacobi fields' state parts become dependent — proved (classical)

- **Statement.** Let a single-arc extremal have a fixed final time, no switches and a
  control law along which $H_{uu} > 0$. Let $Y_0$ span the initial Lagrangian subspace
  ($\delta\lambda_i$ free on the fixed initial states, $\delta x_i$ free on the free ones)
  and $X(t)$ be the state rows of $\Phi(t, t_0) Y_0$. A time $t_c \in (t_0, t_f)$ with
  $\det X(t_c) = 0$ is conjugate to $t_0$. With the final state fixed, the extremal is not
  a local minimum if there is one, and is a strong local minimum if there is none.
- **Proof.** The Jacobi fields of the accessory problem are the solutions of the
  variational equation of the state–costate flow, $\Phi(t, t_0) Y_0$; a conjugate time is
  where one of them returns to $\delta x = 0$ (Bonnard, Caillau & Trélat 2007; Agrachev &
  Sachkov 2004, ch. 21).
- **Consequence.** The second-order check costs the STM the shooting already integrates,
  chained over a grid, and Brent's method on $\det X$ between bracketing grid times
  (`conjugate.conjugate_times`); on $\min \int (u^2 - x^2)$ it finds the multiples of
  $\pi$ to $10^{-13}$.
- **Gaps.** A free final state needs the focal test against the terminal manifold (the
  fixed-endpoint test is then only necessary); a free final time, switching times and
  constrained arcs are not covered.
- **Used by.** `docs/zoo.md` (a diagnostic on accepted answers; no rule).

### IP. A barrier that grows faster than 1/alpha keeps every finite-cost trajectory interior — proved (Malisani, Chaplais & Petit 2014)

- **Statement.** Let the limits $g_i(x) \le 0$ hold strictly at $x(t_0)$ and let
  $\gamma: (-\infty, 0) \to [0, \infty)$ be positive, increasing, convex and $C^1$ with
  $\gamma(\alpha) \to \infty$ as $\alpha \uparrow 0$. If moreover
  $\lim_{\alpha \downarrow 0} \alpha\, \gamma(-\alpha) = \infty$, then a control's penalized
  cost $J + \delta \int \sum_i \gamma(g_i(x))\, dt$ is finite if and only if its
  trajectory is strictly interior, $\max_t g_i(x(t)) < 0$ for every $i$. As
  $\delta \to 0$ the penalized optima's costs converge to the constrained optimum's.
- **Proof.** A trajectory that reaches a limit spends at least time $\alpha / \kappa$ within
  $\alpha$ of it ($\kappa$ a Lipschitz bound of $g_i$ along trajectories), so its penalty is
  at least $\gamma(-\alpha)\, \alpha / \kappa \to \infty$ (Malisani, Chaplais & Petit 2014,
  Propositions 1 and 2 and Theorem 1). The convergence is Fiacco and McCormick's theorem
  for interior penalties (their Corollary 1), given a minimizing sequence of interior
  controls. The condition does not depend on the limit's order.
- **Consequence.** $\gamma(\alpha) = (-\alpha)^{-2}$ (`BARRIER_POWER`) satisfies it; a
  logarithm does not ($\alpha \log \alpha \to 0$). The barrier route (R104) follows
  $\delta (off - g)^{-2}$, which is interior at each of its solutions, so it needs no
  structure until it reads one where the margins are small, and an answer is accepted
  only by the exact checks.
- **Remark (shooting).** Along a stretch where the barrier acts, $\lambda' \ni -\delta
  \gamma'(g) \nabla g$ moves the costates so that the control drives the state *toward*
  the limit when integrated forward: the barrier's restoring effect reaches back in time.
  A forward sweep from slightly wrong costates therefore runs into the limit and stops.
  On the S-curve single shooting failed at every step for this reason; with 24 shooting
  nodes the route ran through (Observation O23).
- **Used by.** R104.

### Observation O23: the barrier route on the S-curve and Bryson–Denham (2026-12-03)

`tests/test_barrier.py`, on homebox-core.

- **Bryson–Denham** ($l = 0.1$ boundary arc, $l = 0.2$ touch point, order 2): the barrier
  route alone reads and solves both structures.
- **S-curve** ($J, A, V, D = 1, 1, 2, 10$: arcs on $a \le A$, $v \le V$, $-a \le A$):
  - single shooting fails: every step's guess runs into a limit within the sweep (the
    remark of Lemma IP), and the route stalls before the limits reach their true values;
  - with 24 nodes the limits reach their true values in 0.3 s, and the weights fall with
    $\varepsilon$; at $\varepsilon \approx 0.1$ the reading (margins within 5% of their
    scales) gives the three arcs, whose exact solve is accepted, $t_f = 8$ to $4 \times
    10^{-15}$, in 9.6 s of route time;
  - at $V = 0.5$ (only $v \le V$ reached) the route does not finish: the solve falls back
    to the active-set route, which solves it (the test is marked xfail);
  - with a reading threshold of 1% no limit is read before the route's 60 s run out: at
    these weights the margins stay near 1% of the scales.
- **Derivation.** Through `derive`'s ordinary path the barrier problem took 174 s
  (simplifying $u^*$ with the barrier in $H$, and every boundary arc's laws). The
  barrier depends on the states alone, so it cannot change the control law: as a path
  constraint's `barrier` weight it is added after the law, unsimplified, like a penalty,
  with no boundary arcs: 0.2 s.
- **The arm (open: the route is work in progress there).** On goal0@70 (torque limits
  only, census rules plus R104) the barrier is the sum over the outlined torque tapes,
  71 to 131 operations each: `derive` 2.5 s, code generation 40 s, the kernels' build
  248 s (per problem variant: the census's secondary cost makes its kernels differ from
  the stated problem's). The first barrier solve, 24 nodes and about 850 unknowns, had
  not returned 25 minutes later; why is not diagnosed (the solve's size, stiff
  integration near the limits). The route's 60 s are checked between steps only, so one
  solve can overrun them. R104 stays off by default; the route is kept as a baseline to
  compare the others against.

### Observation O24: the kernels' C rewritten by equality saturation (2026-12-13)

`build_kernels` prints the graph steps of every kernel from the cheapest program that
egglog's equality saturation finds (hybrid-variational-compiler 0.7.0,
`hybrid_variational_compiler.rewrite`):

- **Rules.** Commutativity, associativity, signs, factoring through sums and differences,
  and divisions.
- **Passes.** Four passes over fresh e-graphs, each bounded at 80 times its starting size.
- **Extraction.** The cheapest tree by a flop table.
- **Check.** A block is kept only if it costs fewer flops and agrees with the original at
  64 random points; otherwise it is printed as before.
- **Cost.** It takes minutes on the arm, so the cache is keyed on the plain C and the
  rewrite settings, and the rewriting runs only when the kernels are compiled.

On the arm (homebox-node-1):

- **Flops.** The census arm's 46 graph blocks have 40.2% fewer flops, the four largest
  42.9% fewer.
- **Evaluation.** One process, both kernels, interleaved CPU time over 12 census cases:
  residual + Jacobian is 16.4% faster (364.4 ms against 304.8 ms summed), the residual
  alone 16.8%. Every case doing real work gains 14.6 to 17.7%.
- **Census.** Four full censuses with the page's configuration, alternating plain and
  rewritten. The same 115 of 117 cases solve in every run, with the same final times to
  $10^{-6}$. The times are 543.4 s and 541.4 s plain against 499.9 s and 469.3 s
  rewritten; under 5 s, 95 and 94 against 96 and 96.
- **Build.** A cold build of the census arm takes about 277 s longer.

These evaluation and census timings were taken with one reciprocal shared across
divisions (below), which changes 0.02% of the flops. The census page of this change is
run without it.

What did not pay, or hurt:

- **Constant folding and trigonometric identities.** The graph already folds constants,
  and its kernels never form $\sin^2 + \cos^2$.
- **One reciprocal for several divisions** (`share_reciprocals`). It saved 0.02% of the
  flops, and its extra rounding sent the S-curve's barrier route (Observation O23) to the
  active-set fallback. The route depends on the kernels' last bits: dropping any one rule
  group changes its 6 steps to 16 to 28. Sharing is off.
- **Shared subexpressions.** Tree extraction does not see a subexpression shared between
  outputs, so factoring one output can cost another its sharing; the check then keeps
  the block as it was. Extraction that prices sharing is the next gain.
- **Python 3.11.** egglog's wheels start at 3.12, so there the kernels are printed as
  before.

## Entries in progress

### L2. A touch of an order-2 limit at its own control's bound is ill-conditioned — sketch, with evidence

- **Statement (sketch).** Let an order-2 limit $g$ (rate $w_j$, $\ddot g = u_j$ on the
  jerk chain) touch at $t_c$, with its own control $u_j$ held at a bound on a
  neighbourhood of $t_c$. Then $\ddot g(t_c) = \pm J$, and the touch is concave (E″) when
  the bound brakes the rate.
  - Under the clipped free law, or a riding law holding $u_j$, the costate directions
    that act on the motion only through $u_j$ reach it only through the times where
    $u_j$ enters and leaves the bound.
  - The touch's jump $-\nu \nabla g$ lies in such a direction: $\lambda_{\dot q_j}$, and
    through the chain $\lambda_{\ddot q_j}$.
  - So the shooting Jacobian has a near-null direction combining $\nu$ with those
    costates. With the jerk cost $\varepsilon$, its smallest singular value goes to 0
    with $\varepsilon$. At $\varepsilon = 0$ it is exactly null, the order-2 analogue of
    L's degeneracy at order 1.
- **Why it is only a sketch.** The rate at which $\sigma_{\min}$ goes to 0, and whether
  the switching times' sensitivity keeps the system regular for every $\varepsilon > 0$,
  are not derived.
- **Seen (2026-11-19).**
  - *The births.* With R43, three rest cases stall at the birth of a rate limit whose
    peak has $\ddot g = -30.000$, the jerk bound: rest 10 (`w6_max`, ridden there
    `tau1_max` and `w3_max`), rest 4 (`w1_max`, free) and rest 5 (`w3_max`, over
    `w1_min`).
  - *The touch solves at rest 10's located birth.* From the seed (excess $2 \times
    10^{-4}$ of scale, residual $1.6 \times 10^{-2}$), the Newton step takes the residual
    to 52, with the Jacobian correct to within 6% of central differences. The
    equilibrated $\sigma_{\min}$ is $6 \times 10^{-8}$. Its direction is the initial
    costates of joints 1 and 6 with the touch's $\nu$, against joint 1's terminal rows.
  - *The direct comparison.* In rest 10's answer, `w6_max` is ridden on
    $[0.748, 0.840]$, and joint 6's jerk is held only on $[0, 0.098]$ and
    $[1.451, 1.576]$. The corner touch is a stage of the route, not the answer: the
    jerk leaves its bound before the arc forms (E″'s touch turning into an arc).
- **What it asks of the route.** The weight of the jerk cost is a route parameter whose
  growth widens Newton's radius (W). A route that meets this birth at a larger weight,
  and lowers the weight after the arc has formed, crosses it where $\sigma_{\min}$ is
  not small.
- **Depends on.** E″, L (the order-1 case), W.

### M. A corner entry is where the margin crosses zero — proved, relative to J

- **Statement.** Assume J and $a_k \ne 0$ for all $k$. Let an order-1 arc
  of $g$ be entered at $t_{\rm in}$, with the arriving control at the
  corner ($u(t_{\rm in}^-) = u^v$). Then:
  - $m(x(t_{\rm in})) = 0$;
  - just before the entry, wherever the control is still the corner,
    $m(x) = -\dot g \le 0$;
  - just after it, $m(x) \ge 0$ on the arc.

  So the motion crosses the edge of the holdable set exactly at the entry,
  from outside to inside.
- **Proof.**
  - At the corner, $a^\top u^v + d = \mp m(x)$, with the sign such that
    $\dot g = -m$ for the side the drift pushes towards (the computation of
    Lemma K).
  - J gives $a^\top u + d = 0$ under the arriving control at $t_{\rm in}$, so
    $m = 0$ there.
  - Before the entry, $g < 0$ and $g \to 0$, so $\dot g \ge 0$ on a sequence
    of times approaching the entry, hence $m \le 0$ there.
  - On the arc, the margin is nonnegative by Lemma I applied pointwise.
    $\square$
- **Consequence.** Riding forward from a corner entry is feasible only if
  $m$ is non-decreasing along the riding flow at $t_{\rm in}^+$. A rider
  entered at the corner where $\dot m < 0$ along the riding flow fails at
  once. That is not a numerical accident: no arc of this limit starts
  there.
- **Gap.** "Non-decreasing" is a first-order condition. The second-order
  case $\dot m = 0$ is not treated.
- **Used by.** Conjectured rule R16 (below).

### N. The peak excess is smooth before a birth — proved

- **Statement.** Along a $C^1$ branch $v(s)$ of a fixed structure, the peak
  excess $P_c(s)$ of an inactive limit has two properties:
  - it is Lipschitz, with one-sided derivatives;
  - it is $C^1$, with derivative $\partial_s g_c$ at the peak, wherever the
    peak is unique, interior and nondegenerate (L1).
- **Depends on.** S2 (for $v(s)$ and $t^*(s)$), S3, Danskin's theorem
  (the derivative of a max over a compact set).
- **To formalize.** Danskin's theorem is not in Mathlib in this form. The
  $C^1$ case needs only the implicit function theorem and the chain rule,
  and is a good first target. Reparametrizing the moving free segments over
  fixed intervals needs care.
- **Gap.** Two peaks of equal height (a kink in $P_c$) give no rate for the
  secant. The rule only needs bracketing there.
- **Used by.** R16.

### E′. One-sided birth at the corner — conjecture

- **Statement (conjectured).** At a first contact whose control is
  saturated at the corner, so that the contact is on the edge (I′), the
  newborn arc is $[t^* - \alpha w, t^* + (1 - \alpha) w]$. Its entry stays
  within $O(w^2)$ of the edge, and $\alpha \to \alpha_0 \in [0, 1)$ as
  $w \to 0$.
- **Evidence.** A direct transcription of the drift toy (comparison only)
  shows the entry within $\pm 0.02$ of the edge at every limit value. The
  entry creeps earlier while the exit moves later fast.
- **What a proof needs.** Lemma E's step 3 replaced by the corner's riding
  law (μ from the last interior control, R14). L1 has to be restated,
  because along a saturated motion $\ddot g$ involves $\dot m$.

### E″. A touch of an order-2 limit is concave — proved (the sign); the event's regularity a sketch

- **Statement.** At a touch point $t^*$ of an order-2 limit $g$ on a feasible motion
  whose control is continuous, $g(t^*) = 0$ and $\dot g(t^*) = 0$, and
  $\ddot g(t^*) \le 0$. A converged structure with $\ddot g(t^*) > 0$ at a touch has
  the limit violated on both sides of it, so it is not an extremal of that structure's
  kind: the touch has become an arc (event E1″).
- **Proof.** $t^*$ is an interior maximum of $g \le 0$, and $g$ is $C^2$ there
  (the control, which enters $\ddot g$, is continuous under the jerk-cost policy).
- **Gap.** The event's normal form: that the arc born at $\ddot g(t^*) = 0$ grows
  linearly in the route parameter (Bryson–Denham: width $1 - 6\ell$), and that the
  touch's jump goes to the arc's entry, are seen, not proved.
- **Evidence.** Goal 0 at 80% with rate limits: a touch with $\ddot g = +9.1$ becomes
  the arc [0.57798, 0.58219] from any width tried; the alternative, two touches at
  its ends, has $\ddot g = +0.05$ at both.
- **Evidence of the linear law (2026-11-20).** Goal 3 at 70% at $k = 100$, the arc of
  `w2_min` near 0.588 dying: over four accepted points at
  $s = 0.882528, 0.882674, 0.882893, 0.883058$ its width falls through
  $0.01150, 0.00846, 0.00384, 0.00032$. The slopes are $20.8$, $21.1$ and $21.3$: linear
  to 2%, where Lemma E's order-1 law would make $w^2$ linear instead.
- **Used by.** R35, R50.

### Z. An order-2 arc dies into a touch with the entry's first jump — proved, relative to H2

- **Statement.** Take an order-2 arc $[t_\mathrm{in}, t_\mathrm{out}]$ of limit $g$ on a
  family of extremals of one structure, with entry jump $(\pi_1, \pi_2)$ and with its
  multiplier's density $\eta = -\dot\mu$ bounded by $\bar\eta$ on the arc. As the
  width $\delta = t_\mathrm{out} - t_\mathrm{in} \to 0$:
  1. $0 \le \pi_2 \le \bar\eta\,\delta \to 0$;
  2. the arc's conditions at its ends tend to those of a touch at
     $t_c = t_\mathrm{in} = t_\mathrm{out}$, namely $g(t_c) = \dot g(t_c) = 0$ and the
     costate jump $\nu\,\nabla g$ with $\nu = \pi_1$.

  So at $\delta = 0$ the arc's solution is the touch's, with jump $\pi_1$. With E″'s
  linear law ($\delta$ linear in $s$), two solutions of the arc's structure that bracket
  the death locate it by the secant in $\delta$ to $O(\Delta s^2)$, and the solution
  interpolated there is a touch's solution to the same order.
- **Proof.**
  1. By H2, $\mu(t_\mathrm{in}^+) = \pi_2$ and $\mu(t_\mathrm{out}^-) = 0$, and $\mu$
     falls on the arc. So $\pi_2 = \int_{t_\mathrm{in}}^{t_\mathrm{out}} \eta\,dt
     \le \bar\eta\,\delta$.
  2. The arc's state conditions are $g = \dot g = 0$ at entry. On the arc the motion
     rides the limit for a time $\delta$, so the state at exit differs from the state at
     entry by $O(\delta)$. The costate's change across $[t_\mathrm{in}, t_\mathrm{out}]$
     is the entry jump $\pi_1 \nabla g + \pi_2 \nabla \dot g$, plus the integral of
     $\mu$ times the riding terms over a length $\delta$, which is $O(\delta)$. By (1)
     everything except $\pi_1 \nabla g$ is $O(\delta)$: the touch's jump.
- **Why it matters.** Before R50 the route stepped past the death with the arc's
  structure, to a solution of negative width (the equations hold there, by continuation),
  and turned that into a touch at the arc's midpoint. From $\delta = -10^{-3}$ that guess
  is poor. The touch solve then fails after 2.3 s, and the step halves toward the death
  (Lemma S's controller), failing again on each try.
- **Evidence (2026-11-20).**
  - Goal 3 at 70%, $k = 100$, the arc of `w2_min` above:
    - without R50, three failed tries and about 7 s pass between $s = 0.88306$ and the
      touch's acceptance at $0.883096$;
    - the touch tried from width $-10^{-5}$ (at $0.883073$) solves at once.
  - With R50, the secant puts the death at $0.883073$, and the touch solves at
    $0.883076$ on the first try.
- **Used by.** R50.

### E3. The split's gap (moment conditions) — leading order derived; sketch

- **Statement.** Take an order-1 arc of limit $c$ whose multiplier $\mu$
  rises somewhere inside it ($\eta = -\dot\mu < 0$). Assume (A3) and L2 as in
  E, and that the released motion keeps the arc's held set to leading order.
  Then the split extremal leaves the limit on a gap $[a, b]$ that straddles
  the rise, with:
  - (i) $\mu(a) = \mu(b)$, the level $\ell$;
  - (ii) $\int_a^b D\,(\mu - \ell)\,dt = 0$, where
    $D = 1/[(A_F R_F^{-1} A_F^\top)^{-1}]_{cc}$. Here $A$ has the rate
    coefficients $a$ of the limits ridden there (other limits stay held),
    and $F$ is the set of controls not at a bound. For one limit, $D$ is
    Lemma P's $a_F^\top R_F^{-1} a_F$.

  The first piece leaves with $\mu = 0$, so its entry jump falls by $\ell$.
  The second enters with $\pi_2 = \ell$.
- **Special cases.**
  - *Smooth dip* (H0, $D$ constant,
    $\eta = \eta_{\min} + \tfrac12\ddot\eta (t - t_m)^2$): the gap is centred
    on $t_m$ with $h^2 = -6\eta_{\min}/\ddot\eta$. That is $\sqrt 3$ times the
    stretch where $\eta < 0$, and $s - s^* = \ddot\eta h^2/(6\kappa)$ under
    L3′.
  - *Held-set window* (Lemma P: $\eta$ negative, $-W$, on one window of
    length $\omega$ between two jumps, with $L, R > 0$ beside it): the gap is
    the window widened by about $W\omega/(2L)$ and $W\omega/(2R)$.
- **Derivation (leading order).**
  1. Released on the gap, the control is
     $u_b + \tilde\mu\,R_F^{-1}P\,a_F$, with $P$ projecting out the limits
     still ridden. So $\dot g = D\,\tilde\mu$.
  2. At the exit the control is continuous, so $\tilde\mu = \mu - \mu(a)$
     on the gap ($\dot{\tilde\mu} = -\tilde\eta$, the density continued from
     before the split).
  3. The limit returns to its level tangentially at $b$:
     - $\dot g(b) = 0$ gives (i);
     - $g(b) = \int_a^b \dot g = 0$ gives (ii).

  The toy $\dot x = u$, $L = \tfrac12 u^2 + \rho(t)x$, $x \le 0$ (where
  $\eta = -\rho$, $D = 1$) has exactly this gap.
- **To formalize.** The implicit function theorem in the gap's width, as in
  E's steps 3 and 4, with the held set's switching times on the gap as
  extra unknowns (Lemma R).
- **Evidence.** At splits on the census cases' first routes:
  - *Smooth dips* (goal 4 at 80% and at 70%): the splits solve to 0.98 and
    1.00 of $h$, centred on $t_m$ to $3 \times 10^{-4}$.
  - *A held-set window* (goal 2 at 70%, `tau5_max` ridden with `tau1_min`,
    where the jerks of joints 1–4 change bounds): the moment seed
    $[0.37732, 0.38005]$ solves to $[0.37734, 0.38009]$. On that gap,
    $-1.6\times 10^{-6} \le g \le -1.2\times 10^{-7}$, and the rise of $\mu$
    falls from $1.8\times 10^{-4}$ to $10^{-12}$. R5's own seed there
    solves to a gap of zero width.
- **Merge (E4).** E3 read backwards; proved below.
- **Gap.** The held set must not change at the gap's ends in a way the
  released motion does not share. Rest 12 (O2), where a ridden limit's own
  jerk saturates, still cycles: it splits, the gap closes, it splits again.
- **Used by.** R27, and R21 through it (the held-set window of goal 8 at 70%);
  R34 (the gap contains the window; wider seeds, goal 3 at 70%).

### E4. A closed gap is the merged arc — proved (order 1), sketch (order 2 and the width direction)

- **Statement.** Let two arcs of one order-1 limit $c$ meet at $t_m$: the first leaves
  at $t_m$ with $\mu(t_m^-) = 0$ (its exit row), the second enters at $t_m$ with jump
  $\pi_2$ and $\mu(t_m^+) = \pi_2$ (its multiplier row). Then the motion and the controls
  are those of one arc on the union, entered with jump $\pi_1 + \pi_2$, whose multiplier
  is $\mu + \pi_2$ on the first piece and $\mu$ on the second, continuous at $t_m$. The
  two-arc parametrization has a one-dimensional kernel there (where the split point
  sits, with the first piece's jump moving with it), so its Jacobian is singular at a
  closed gap.
- **Proof.** On the first piece put $\delta\lambda = -\pi_2 \nabla g$ and
  $\delta\mu = \pi_2$.
  - *Riding law.* $G^\top \delta\lambda = -\pi_2 a$ and $\delta\mu\, a = \pi_2 a$, so the
    riding control's stationarity $R u + r_0 + G^\top\lambda + \mu a = 0$ is unchanged,
    and so is $u$.
  - *Costate equation* $\dot\lambda = -\partial_x(\lambda^\top f + \mu \dot g)$.
    - The change on the right is
      $-\delta\lambda^\top f_x - \delta\mu\, \partial_x \dot g
      = \pi_2 f_x^\top \nabla g - \pi_2 (\nabla^2 g\, f + f_x^\top \nabla g) = -\pi_2 \nabla^2 g\, f$.
    - The change on the left is $\tfrac{d}{dt}(-\pi_2 \nabla g) = -\pi_2 \nabla^2 g\, f$.
    - They agree, so the shifted pair solves the arc's equations.
  - *Jumps.* At $t_m$ the shifted costate meets the second piece's without a jump. At
    $t_{\rm in}$ the first piece's jump grows by $\pi_2$.
  - *Continuity of $\mu$.* $\mu(t_m^-) + \pi_2 = \pi_2 = \mu(t_m^+)$.

  The same extremal is described with any split point inside the union, by the same
  shift. That is the kernel. $\square$
- **Order 2 (sketch).** The interior jump is $-\pi_1 \nabla g - \pi_2 \nabla \dot g$. By
  H2's representation $\lambda_{\rm ind} = \lambda_{\rm dir} + \dot\mu \nabla g - \mu \nabla \dot g$,
  the shift $\delta\mu(t) = \pi_2 + \pi_1 (t_m - t)$ on the first piece produces it.
  Checking the costate equation is the computation of H2's proof, not written out.
- **Consequence.** A gap of width $\le 0$ between two arcs of one limit is the merged arc
  (R11), wherever other limits' arcs start between them. Kept as two arcs, the shooting
  is singular in the split point's direction. A predictor that carries the second arc
  into the first gives a structure with the limit entered twice.
- **Seen.** Goal 3 at 80% with R43 (2026-11-19).
  - Two `tau4_min` arcs met at 0.538538 to six digits, with the second's entry jump
    0.043. The equilibrated Jacobian's smallest singular value was $8 \times 10^{-16}$,
    in the direction of the shared time and the first jump.
  - R11 compared only consecutive boundary arcs of any limit. A `w3_min` arc starting
    between the two (at 0.537) hid them from each other, so they were never merged.
  - The route then failed 1,976 steps with `'tau4_min' is entered twice without an exit`.
- **The width direction (sketch, with a numerical check, 2026-11-21).** At a closed
  gap the kernel has a second direction to first order: the gap's width $w$.
  - By J the first piece leaves tangentially. The free control starts equal to the
    riding control and differs from it by $O(t - t_m)$.
  - Over a free stretch of width $w$, the motion therefore differs from the ridden one
    by $O(w^2)$. So do $g$ at the second entry and the costate after it.
  - With the split point and jumps moved as above, every row is $O(w^2)$ in $w$. So the
    width's column of the Jacobian vanishes at $w = 0$. This is Lemma E's square root
    seen from the other side: the width moves like the square root of the residual.
- **Consequence for splits.** Suppose a split (R5, R27 or R29) solves to a closed gap.
  - It has found the merged arc again, with the rise the split was meant to remove.
  - It sits in a chart with a two-dimensional near-kernel, so Newton does not fix where
    the gap is.
  - R11 merges it on the next step, the rise is seen again, and R5 splits it again.

  R28's zero-width clause refuses such a solution. The settle then tries the next
  option or keeps the unsplit solution.
- **Seen (closed gaps).** Vgoal 3 at 80%, route 4 (`weight_start` 10, `offset_seed`
  1), on 2026-11-21.
  - `tau5_max`'s multiplier rises by $6.9 \times 10^{-3}$ (of 0.73) at 0.7833. There
    joint 2's jerk joins the held set and joint 4's leaves it: U's case.
  - R5 split the arc 30 times. Each split solved to a gap of width
    $|w| \le 4 \times 10^{-10}$, at points spread from 0.7721 to 0.7855.
  - At six of those solutions, the Jacobian's two smallest singular values were
    $10^{-25}$ to $10^{-24}$ and $7 \times 10^{-13}$ to $9 \times 10^{-13}$ of the
    largest. An ordinary solve on the same route had $2 \times 10^{-8}$.
  - The cycle took 9.0 s and 183 of the route's 734 Jacobians. With R28 the route
    splits once, to a gap that stays open, and solves in 19.2 s against 24.6 s.
- **Depends on.** The indirect form of S1; H2 for order 2; J and E for the width.
- **Used by.** R11, R28.

### IT. A touch on its own limit's arc is no event — proved (order 1), sketch with a numerical check (order 2)

- **Statement.** Let a structure carry a touch point of limit $c$ at $\tau$, with jump
  $\nu$ ($\lambda^+ = \lambda^- - \nu \nabla g$), and an arc of $c$ on
  $[t_{\rm in}, t_{\rm out}] \ni \tau$, entered with jump $\pi$. Assume a time-invariant
  limit.
  1. *(Any order.)* The touch's condition rows ($g = \dot g = 0$ at $\tau$, under the
     control arriving there) vanish identically for $\tau$ in the arc. So the Jacobian
     has two zero rows and at least two dependent columns: it is singular, and a Newton
     step's $\tau$ is not determined.
  2. *(Order 1.)* For every $\tau$ in the arc, the structure has the same residual as
     the arc alone, entered with jump $\pi + \nu$. Its multiplier is $\mu + \nu$ on
     $[t_{\rm in}, \tau]$ and $\mu$ after $\tau$, and $(\pi, \nu, \tau)$ enter the
     residual only through $\pi + \nu$.
- **Proof.**
  1. On the arc, $g \equiv 0$, and the riding control makes $\dot g \equiv 0$. The
     touch's rows are these functions at $\tau$. The riding control is a state feedback,
     so the costate jump does not change the arriving control, and the rows stay zero.
  2. This is E4's shift with the second piece's entry jump replaced by the touch's.
     - On $[t_{\rm in}, \tau]$, put $\delta\lambda = -\nu \nabla g$ and $\delta\mu = \nu$.
       E4's computation shows that the riding control, the costate equation, and so the
       motion are unchanged.
     - At $\tau$ the shifted costate equals the touch's $\lambda^+$, so after $\tau$
       nothing changes.
     - At $t_{\rm in}$ the jump becomes $\pi + \nu$. The entry's rows are $N = g = 0$,
       which does not involve $\lambda$, and $H$ continuity, where $H_b$ changes by
       $-\nu \nabla g^\top f(u_b) = -\nu \dot g(u_b) = 0$.

     Every row is therefore the same for every $\tau$ and every split of $\pi + \nu$.
     $\square$
- **Order 2 (sketch).** Part 1 holds. For part 2, use E4's order-2 shift with
  $\pi_1 = \nu$ and $\pi_2 = 0$ at $\tau$: $\delta\mu(t) = \nu (\tau - t)$ on
  $[t_{\rm in}, \tau]$. It carries the jump to the entry as
  $\pi \mathrel{+}= \nu\,(1, \tau - t_{\rm in})$, and R43's entry row
  $\mu(t_{\rm in}^+) = \pi_2$ moves with it. As in E4, the costate equation is not
  written out. Order 3 or more has no arcs.
- **An arc ridden from the start** has no entry jump to carry the jump. The shift would
  move the initial costate instead, so R66 leaves such a touch alone.
- **Consequence.** A touch on an arc of its own limit (its closure included) should be
  absorbed into the arc, its jump carried to the arc's entry jump. That is R66. At order
  1 it is the convention of `births.activate` and R11. The answer is unchanged, the system has two
  unknowns and two rows fewer, and it is no longer singular.
- **Seen.** Vrest 12, route 4 (`weight_start` 10, `offset_seed` 1), on 2026-11-21.
  - A split of a `tau1_max` arc left an R20 collapsed touch in the gap, and R11 then
    merged the two pieces with the touch inside.
  - In 2,787 of 3,853 structures the route read, a `tau1_max` touch lay on a `tau1_max`
    arc, with $|\nu|$ of median 0.28 and largest 7.1.
  - Newton moved the touch anywhere from $-0.12$ to $1.30$ while the residual stayed
    near $10^{-8}$. When it landed off the arc, the next evaluation left the riding
    domain (residual $7 \times 10^6$).
  - The two parts, checked at twelve of the route's solutions with such a touch:
    - *Part 1.* The Jacobian's two smallest singular values were $10^{-21}$ to
      $10^{-19}$ and $10^{-20}$ to $10^{-17}$ of the largest. With the touch absorbed,
      the smallest was $10^{-14}$ to $10^{-8}$.
    - *Part 2.* The absorbed structure's residual equalled the touch structure's to
      the integration's noise, for example $2.7527 \times 10^{-6}$ against
      $2.7526 \times 10^{-6}$. Moving the touch anywhere in its arc, or any part of
      $\nu$ into $\pi$, changed no digit of the residual's norm.
  - In three of the twelve, both residuals were about 9.6, against $5 \times 10^{-7}$
    for the solve that produced them. Newton had moved the touch past the next arc's
    entry, and a structure's events keep their order through a solve. So the "solution"
    integrated backward through part of an arc, and sorting its events by time
    changes it. The lemma is not involved: the riding flow extends past the arc, so
    the shift argument holds there too. That is why the touch could roam so far.
  - With R66 the route solves in 11.8 s. Without it, it failed after 69 s.
- **Seen (order 2).** Vrest 5's base route: 2,415 of 3,702 structures had a `w` touch on
  its own `w` arc.
  - At twelve solutions, the absorbed structure's residual equalled the touch
    structure's to $10^{-12}$ with $\pi_2 \mathrel{+}= \nu(\tau - t_{\rm in})$.
  - With $-\nu(\tau - t_{\rm in})$ it was off by up to 13, and with $\pi_1$ alone by up
    to 7.7.
  - With R66 the case solves in 12.1 s, against 45.8 s.
- **Depends on.** E4 (its shift), S1.
- **Used by.** R66.

### Observation O1 — answers stay off the edge

On every solved census case, and on the toy's direct comparisons, the margin
of the answer stays at least 0.23 (relative) on free stretches. Corner
states appear only on the route. Not a lemma; it guides where to look.

### Observation O2: rises start where a limit's own jerk saturates

These are probe results on the route's intermediate states, taken before the
route stalls.

- **Rest 12.** On the `tau1_max` arc, $\mu$ falls until joint 1's own jerk
  reaches its bound ($t = 0.3411$). It rises from there, while the limit is
  held through joints 2 and 3 alone. The margin is about 6 throughout, far
  from the edge. This is the case Lemma B excludes ($S \cap B \ne \emptyset$).
  The riding KKT solution stays continuous there, but $\alpha_F = 1/(a_F^\top
  R_F^{-1} a_F)$ jumps by the factor $|a|^2/|a_F|^2 \approx 25$, and so does
  the slope of $\mu$.
- **Goal 9 at 80%.** $\mu$ of `tau2_min` turns negative just before an arc of
  `tau6_min`, the wrist joint. Its $a$ is about $10^{-4}$, its margin 0.012,
  and its entry jump about 1, against about $10^{-5}$ for the other limits.
- **A lemma for the held set changing on an arc: Lemma U.** When $\eta$
  turns negative where the limit's own control joins $B$, the piece leaves
  before that moment. The conjecture was right for rest 12. R5's split there
  is the wrong seed: its gap starts at the saturation, and Lemma U says the
  gap must start before it.

### P. The arc density jumps when a ridden limit's own control saturates — sketch

- **Statement.** Assume C1 and C2, and a single order-1 limit ridden with
  held set $B$ and free set $F$. Then in the direct form the density of the
  measure on the arc is
  $$\eta = -\frac{\dot a^\top u + \dot d + a_F^\top R_F^{-1} (G^\top H_x)_F}{a_F^\top R_F^{-1} a_F}.$$
  It is continuous while $B$ is fixed. It jumps when a control with
  $a_k \ne 0$ joins $B$, since that control's terms leave both the numerator
  and the denominator.
- **Consequences.**
  - Lemma H ($\eta \ge 0$) can fail right after such a moment, although it
    held before.
  - An exit at that moment needs $\mu = 0$. The jump $\nu a$ would move the
    controls still free, unless $a_F = 0$, so Lemma J allows no jump.
  - So an arc whose $\eta$ changes sign at a saturation must already have
    left before it.
- **Proof.** Differentiate the identity $\dot g(x, u(\lambda_d)) = 0$ along
  the arc, with $u_F = -R_F^{-1}(G^\top \lambda_d)_F$ and
  $\dot\lambda_d = -H_x - \eta \nabla g$. The terms in $\eta$ collect to
  $\eta\, a_F^\top R_F^{-1} a_F$.
- **Gap.** Assumes $u_B$ constant on the stretch, true when it is held at a
  bound, and the direct form of S1.
- **Used by.** Diagnosis of rest 12 (O2). R33: a rise one limit's held window
  induces in another arc's multiplier.

### U. An arc leaves before a change of its held set that turns its density negative — proved relative to P and J

- **Statement.** Assume C1 and C2, and a single order-1 limit $c$ ridden on
  an arc. Let $t_s$ be a time on the arc where a control $k$ with
  $a_k \ne 0$ joins the held set $B$. Suppose the density just after it is
  negative, $\eta(t_s^+) < 0$, as Lemma P's jump allows. Then no extremal
  rides $c$ through $t_s$. An extremal that rides $c$ up to $t_s$ exits
  there only if $\mu(t_s) = 0$. So, generically ($\mu(t_s) > 0$), the arc's
  piece leaves strictly before $t_s$. What follows is a free stretch: either
  a gap closed by a later piece (Lemma E3's moment conditions with
  $a = t_e$), or the rest of the motion.
- **Proof.**
  1. Riding past $t_s$ gives $\eta < 0$ on an interval, which Lemma H
     forbids.
  2. An exit at $t_s$ has no jump in the costate, by J: a jump $\nu a$ would
     move the controls still free, unless $a_F = 0$. With control
     continuity, that needs $\mu(t_s) = 0$ (P's consequence).
  3. Riding up to $t_s$ with $\mu(t_s) > 0$ and leaving there is therefore
     not an extremal. The piece must end earlier, where $\mu$, shifted by the
     entry jump, can vanish.
- **Gap.** Where the piece leaves is not given by the lemma; the exit row
  of the shooting system decides it. Neither is the existence of the
  continuation: that is E3's moment conditions, or the free motion staying
  below the limit.
- **Evidence (rest 12, O2).**
  - In the solved answer, `tau1_max` leaves at 0.41610, and joint 1's jerk
    saturates at 0.42511.
  - On the first route, every rise of $\mu$ starts at joint 1's saturation
    (0.34123 vs 0.34123, and 0.34579 vs 0.34579).
  - The piece trimmed to leave just before it (2% and 5% earlier) solves to
    an exit at 0.34525, with no rise and no violation.
  - Trimmed to leave exactly at the saturation, it converges back to the
    solution that rises.
- **Any control, either direction (2026-11-19).** The proof uses neither that $k$ is
  the limit's own control nor that it joins $B$:
  - step 1 needs only $\eta(t_s^+) < 0$;
  - step 2 needs only control continuity at an exit (J).

  So U holds at any change of the held set, joining or leaving, by a control with
  $a_k \ne 0$, after which the density is negative. P's jump is symmetric: the leaving
  control's terms re-enter the numerator and the denominator.
- **Seen with R43 and E4.**
  - Goal 3 at 80%: `tau4_min`'s rise (η < 0 on [0.5287, 0.5356]) sits in the window
    where joint 2's jerk is held, [0.5274, 0.5423]. Joint 4's own jerk is held only
    near the entry.
  - Goal 3 at 70%: the rise starts where joint 3's jerk leaves its bound (0.571).
  - R29's detection, widened to any such change, then fires at every split (136 in
    goal 3 at 70%, 52 in rest 12). The trimmed pieces settle, but the route still cycles:
    the trim, a closing gap, a merge (E4), a rise again.
  - So U fixes where a piece leaves, but not what continues after it. That is E3's open
    question, with the held set changing at the gap's ends.
  - On the weight's walk (W (3)) the same event recurs as the jerks grow. On rest 12 at
    $k = 100$, R5 split `tau1_max` 92 times on the walk without R29, and 2 times with
    R29's widened detection. The route takes 50.5 s instead of 67.4 s, and both solve.
- **Used by.** R29. Settles O2's conjecture for this case.

### Q. An order-1 touch carries no jump unless the controls absorb it — proved, relative to S1

- **Statement.** Assume C1 to C3 and a time-invariant limit. Let $t_c$ be an
  isolated contact: $g(x(t_c)) = 0$, $g \le 0$ near $t_c$, free arcs on both
  sides, and a costate jump $\lambda^+ = \lambda^- - \nu \nabla g$ with
  $\nu \ge 0$. If $\nu > 0$, then:
  1. $\dot g^- = \dot g^+ = 0$;
  2. the control is continuous at $t_c$;
  3. $u^-$ minimizes $\tfrac12 u^\top R u + (G^\top\lambda^- - \nu a)^\top u$
     over $U$ as well, so the jump is absorbed by the normal cone of $U$
     at $u^-$. With a diagonal $R$, every control with $a_k \ne 0$ is at a
     bound, and the shift $\nu a_k / R_{kk}$ leaves it there (Lemma L's
     degenerate case).

  So, outside that case, a contact of an order-1 limit carries no jump, and
  a multiplier at a point has to be spread over an arc. This is Jacobson,
  Lele & Speyer's "no touch points at order 1" for a strictly convex
  Hamiltonian.
- **Proof.**
  - Since $\nabla g^\top G = a^\top$, adding the jump changes $H$ by a
    multiple of the rate:
    $H(\lambda^+, u) = H(\lambda^-, u) - \nu\,(a^\top u + d) = H(\lambda^-, u) - \nu\,\dot g(u)$.
  - Minimality of $u^+$ gives $H^+ \le H(\lambda^+, u^-) = H^- - \nu \dot g^-$.
    Minimality of $u^-$ gives $H^- \le H(\lambda^-, u^+) = H^+ + \nu \dot g^+$.
  - $H$ is continuous at $t_c$ (time-invariant data, S1's jump conditions).
    So $\nu \dot g^- \le 0 \le \nu \dot g^+$. Feasibility gives
    $\dot g^- \ge 0 \ge \dot g^+$, hence (1).
  - Then $H^- \le H(\lambda^-, u^+) = H^+ = H^-$. So $u^+$ also minimizes
    $H(\lambda^-, \cdot)$, which is strictly convex, and $u^+ = u^-$: (2).
  - (3) is the variational inequality (S5) for both minimizations at the
    same point.
- **Depends on.** S1 (the jump and $H$ continuity), S5.
- **To formalize.** Short once S1 is a hypothesis: two inequalities, and
  uniqueness of the minimizer of a strictly convex function on a convex set.
- **Seen in.** Rest 11's `tau1_max` contact at $t \approx 0.631$. Joints 1–3
  are at their bounds there. Joints 4 and 5 are free, with tiny $a_k$
  (0.015 and −0.005). So the route's solution is *nearly* degenerate. As an
  order-1 touch it solves, with $\nu = 5.3 \times 10^{-6}$, but the rate
  after the jump is $1.2 \times 10^{-4}$, not 0. The extremal is an arc too
  short to solve as one: as an arc at fixed route parameter, the Jacobian's
  condition number is $4 \times 10^5$ to $5 \times 10^{10}$, against
  $4 \times 10^4$ as a touch.
- **Used by.** R20, which carries the touch only as a stand-in on the route
  and gives the exact problem the arc.

### R. A change of held set is continuous, so the STM does not jump — proved

- **Statement.** Assume C1 and the hypotheses of Lemma B on a boundary arc,
  so the riding program (minimize $\tfrac12 u^\top R u + c(z)^\top u$
  subject to $A(z) u + b(z) = 0$ and $u \in U$, a box) has a unique solution
  $u^*(z)$. For a held set $B$, let $u_B(z)$ be the solution of the KKT
  system with the controls in $B$ fixed at their bounds and the rest free,
  with bound multipliers $\nu_B(z)$. Let $t_e$ be a time where control $k$'s
  guard is zero: either $k \notin B$ and $u_{B,k} $ is at a bound, or
  $k \in B$ and $\nu_{B,k} = 0$. Let $B' = B \,\triangle\, \{k\}$. Then:
  1. $u_B(z(t_e)) = u_{B'}(z(t_e))$, so the vector field is continuous at
     $t_e$;
  2. if the guard crosses zero transversally, the saltation matrix is the
     identity, and the STM passes through $t_e$ unchanged.
- **Proof.**
  - Case $k \notin B$ at a bound. The point $u_B$ satisfies stationarity with
    no multiplier on control $k$. Fixing $k$ at that bound, with
    $\nu_k = 0$, it satisfies the $B'$ system too. Lemma B makes that system
    nonsingular, so its solution is unique and equals $u_B$.
  - Case $k \in B$ with $\nu_{B,k} = 0$. Releasing $k$ removes a constraint
    whose multiplier is zero. So $u_B$ satisfies the $B'$ system's
    stationarity, and $k$'s value is its bound. By uniqueness again,
    $u_{B'} = u_B$.
  - The saltation matrix at a transversal crossing of a guard $h$ is
    $I + (f^+ - f^-)\,\nabla h^\top / (\nabla h^\top f^-)$. By (1),
    $f^+ = f^-$, so it is $I$.
- **Depends on.** Lemma B; the saltation formula (S3 for each smooth piece,
  plus the implicit function theorem at the crossing, S2).
- **Gap.** A grazing guard ($\nabla h^\top f^- = 0$) is not covered. The
  integrator then re-probes the guard and, if the held set it computes is
  the same, stays on it; more than 64 changes on one arc fall back to the
  integration without events.
- **To formalize.** Short: uniqueness for a nonsingular linear system, and
  the saltation formula.
- **Used by.** R22. It is a rule of the machinery: the flow integrated is
  the same flow, so no answer is accepted on its account.

### T. Free arcs of integrator chains have a closed form — proved

- **Statement.** Assume the states split into chains $s_0, \dots, s_{L-1}$ with
  $\dot s_m = s_{m+1}$ and $\dot s_{L-1} = u$, one control per chain. Assume
  the running cost is $L(u) = L_0 + \sum_i L_i(u_i)$ with each $L_i$ quadratic
  and $L_i'' = r_i > 0$ constant, the controls lie in a box with constant
  bounds, and there is no penalty. On a free arc, with $\sigma$ the time since
  its start:
  1. $\lambda_m(\sigma) = \sum_{k \le m} \lambda_k(0)\,(-\sigma)^{m-k}/(m-k)!$;
  2. $u(\sigma) = \operatorname{clip}(-(\lambda_{L-1}(\sigma) + c)/r,\ lo,\ hi)$,
     a clipped polynomial of degree $L - 1$. It is polynomial between the real
     roots of $\lambda_{L-1} + c = -r\,hi$ and $\lambda_{L-1} + c = -r\,lo$;
  3. $s_m(\sigma) = \sum_{k \ge m} s_k(0)\,\sigma^{k-m}/(k-m)! + \int_0^\sigma K_m(\sigma - \rho)\,u(\rho)\,d\rho$,
     with $K_m(x) = x^{L-1-m}/(L-1-m)!$. So $L$-point Gauss–Legendre
     quadrature on each piece is exact;
  4. the STM is block diagonal, one $2L \times 2L$ block per chain. Its
     $\partial s / \partial \lambda(0)$ block is
     $\int_0^\sigma K_m(\sigma - \rho)\,\partial u/\partial \lambda_k(0)\,d\rho$,
     with no terms from the moving roots.
- **Proof.**
  - $H = L(u) + \sum \lambda_m s_{m+1} + \lambda_{L-1} u$ has
    $H_{s_0} = 0$ and $H_{s_{m}} = \lambda_{m-1}$, which gives (1).
  - (2) is the minimizer of a strictly convex quadratic over an interval.
  - (3) is the variation-of-constants formula for a nilpotent linear system.
    The integrand has degree at most $2L - 2$ per piece, within the
    $2L - 1$ that $L$ Gauss points integrate exactly (the code uses $L + 1$).
  - For (4), differentiate (3) in $\lambda_k(0)$. The integrand is
    Lipschitz, and $u$ is continuous where it meets a bound, so the
    derivative passes under the integral (dominated convergence).
    $\partial u / \partial \lambda_k(0)$ is zero where $u$ is at a bound and
    $-(-\rho)^{L-1-k}/((L-1-k)!\,r)$ inside, except at the finitely many
    roots.
- **Depends on.** Nothing beyond calculus. The certificate is checked
  symbolically from the problem's own expressions
  (`IntegratorChains.certify`).
- **Gap.** A double root (the control touching a bound without crossing it)
  makes $u$ only Lipschitz there. The flow is still exact, and so is the STM
  away from that measure-zero set of $\lambda(0)$.
- **To formalize.** Short: the closed forms are polynomial identities.
- **Used by.** R23: the free arcs of multiple shooting, and (since page 106) the
  single-shooting seed and every sample the checks take on free arcs and on R60's
  arcs. It is a rule of the machinery: it computes the same flow without
  integration error, so no answer is accepted on its account. On the seed it
  lowers the residual Newton reaches from about $10^{-10}$ to $10^{-14}$, and the
  route takes the same steps.

### T″. An arc riding limits on single chain states is a free arc with those controls at 0 — proved

- **Statement.** Assume T's certificate: integrator chains $s_0' = s_1, \dots,
  s_{L-1}' = u$, with $H$ quadratic in each control and decoupled across them. Let a
  boundary arc ride limits $g_k = a_k s_{j_k, \ell_k} - b_k$, each on one state of
  chain $j_k$, with $a_k \ne 0$ and $a_k, b_k$ free of the states and of time. Then on
  the arc:
  1. each ridden chain's control is $u_{j_k} \equiv 0$;
  2. every other control follows the free law $u = \mathrm{clip}(-(\lambda_{\rm top} +
     c)/r, \mathrm{lo}, \mathrm{hi})$;
  3. the costates satisfy the free arc's equations.

  So the arc's flow, its STM and its cost are T's closed form with the bounds of the
  ridden chains set to $[0, 0]$. Position, rate and acceleration limits of the jerk
  chain all qualify: orders 3, 2 and 1.
- **Proof.**
  - Limit $k$ has order $q_k = L - \ell_k$. Its first $q_k - 1$ derivatives are free
    of $u$, and the last is the top state's: $g_k^{(q_k - 1)} = a_k s_{j_k, L-1}$.
    Its rate is $g_k^{(q_k)} = a_k u_{j_k}$, so in Lemma B's system the limit's row is
    $A_k = a_k e_{j_k}$, with $b_k = 0$. That forces $u_{j_k} = 0$, which lies within
    a box that contains 0.
  - $R$ is diagonal and the rows touch only the ridden controls, so the program
    separates by control. Each free control minimizes its own quadratic over its
    box: the clipped free law.
  - The costates' equations are $\lambda' = -H_x - \nabla_x \sum_k \mu_k
    g_k^{(q_k)}$, and $\nabla_x (a_k u_{j_k}) = 0$. So they are the free arc's
    equations.
  - The closed form with bounds $[0, 0]$ on chain $j$ is the flow with
    $u_j \equiv 0$, and its STM has $\partial u_j / \partial z = 0$, as the riding
    law does. ∎
- **Seen.** On the arm's rate-limited problem, the closed form and the integrated
  riding agree on six single-limit sets from random states:
  - end states to $2 \times 10^{-14}$;
  - STMs to $1.4 \times 10^{-7}$ on entries up to 225, the integrated STM's own
    tolerance, since the closed form's STM is exact.

  Arcs riding only rate limits take 13% of the riding time on goal 3 at 80%.
- **Depends on.** T, B.
- **Used by.** R60.

### W. The secondary weight is a route parameter, and Newton's radius grows with it — proved (1), sketch (2)

- **Statement.** Take a problem solved under the policy `SecondaryCost` with a
  numeric weight $w_* > 0$: running cost $L_0 + w \sum_i (u_i / s_i)^2 / 2$,
  each $u_i$ in a box $[-s_i, s_i]$ and entering $H$ as $S_i u_i$, so that off
  the limits $u_i = \operatorname{clip}(-s_i^2 S_i / w,\ -s_i,\ s_i)$.
  1. *(The route.)* Every problem with $w \in [w_*, k w_*]$ belongs to the
     same family: dynamics, limits and ends are unchanged, and $H$ is strictly
     convex in $u$ with Hessian $\operatorname{diag}(w / s_i^2)$. The shooting
     residual $R(v; w)$ is $C^1$ in $w$ wherever it is $C^1$ in $v$, because
     $w$ enters only the control law and the cost, both smooth in $w > 0$. So
     where $\partial R / \partial v$ is nonsingular, the extremal of a fixed
     structure continues $C^1$ in $w$ (S2). Births and deaths along $w$ are the
     events the route already handles along the offsets, and Lemma N is stated
     for any route parameter. The answer is the exact solve at $w = w_*$,
     judged by the same checks.
  2. *(Why it helps.)* Suppose $S_i$ crosses the interior band
     $|S_i| < w / s_i$ transversally ($\dot S_i \ne 0$) at the ends of a ramp
     of $u_i$ on a free arc. The ramp lasts $2w / (s_i |\dot S_i|)$. On it,
     $\partial u_i / \partial v = -(s_i^2 / w)\, \partial S_i / \partial v$.
     So the flow's first derivative in the unknowns picks up a term of order 1
     from the ramp: duration $O(w)$ times slope $O(1/w)$. Its second
     derivative picks up a term of order $1/w$, from the ramp's ends moving:
     $(s_i^2 / w)\,(\partial S_i / \partial v)^{\otimes 2} / |\dot S_i|$ at each
     end. So the affine-covariant Lipschitz constant $\omega$ of the shooting
     map (Deuflhard) is $O(1/w)$, and the Newton–Kantorovich radius $2/\omega$
     is $\Omega(w)$.
- **Proof.**
  - (1) is the implicit function theorem applied to $R(v; w) = 0$, given S3.
  - For (2), differentiate the variation-of-constants form of the flow twice
    in $v$ (as in Lemma T(3)). The second derivative of
    $\int \operatorname{clip}(a(\rho, v))\,d\rho$ with $a = -s^2 S / w$ is the
    interior integral of $\partial^2 a$, plus $\pm(\partial a / \partial v)^2 / |\partial a / \partial \rho|$
    at the two band crossings. That is $(s^2 / w)\,(\partial S / \partial v)^2 / |\dot S|$.
    Through the dynamics the kernel multiplies this by a bounded factor.
- **Depends on.** S2, S3, Lemma N.
- **Gap.** (2) bounds the terms at the ramps. It does not show that they
  dominate $\omega$; other terms (riding, $M(q)$) do not scale with $w$.
  - The census says they dominate. On rest 4 the route's failed path steps
    are 148 of 400 at $w = 0.01$, 77 of 217 at 0.03 and 15 of 51 at 0.1.
  - Scans along failed Newton steps at $w = 0.01$ show the linearization error
    growing as $\alpha^2$, concentrated in R7's rate rows, which read the
    arriving control.
- **To formalize.** (1) is routine. (2) needs the transversality of the band
  crossings, which holds away from a measure-zero set of $v$ (a double root,
  as in Lemma T's gap).
- **(3) Any path in the plane.** By (1), every point of the plane $(\log w, o)$ with
  $w \in [w_*, k w_*]$ and offsets $o \ge 0$ is a real problem of the family. So the
  route may take any path from $(\log(k w_*), o_0)$ to $(\log w_*, 0)$:
  - R24's corner path tightens the limits at $k w_*$, then lowers $w$ with every limit
    exact;
  - R45's diagonal path lowers $w$ together with the offsets.
- **Seen with L2 (2026-11-19).** The births at a rate peak where the rate's own jerk
  is saturated (L2) pass at a larger weight. On the first route with R43, the ten
  failures of the census page all reach zero offsets at $k = 100$ except goal 3 at 70%,
  against none at $k = 1$. What remains is the path in $w$:
  - on the corner path at $k = 100$, rests 5 and 12 solve;
  - at $k = 30$, goal 3 at 80% solves;
  - on the diagonal at $k = 100$, rests 1, 5 and 12 solve, in 69 to 110 s.

  The corner path's walk in $w$ meets turning points: on goal 4 at 70%, an arc dying
  with the route's parameter decreasing (R2's width steps).
- **Seen with R29 on (2026-11-20).**
  - Larger $k$ on the diagonal reach more answers: at $k = 300$ rests 10 and 6 solve on the
    first route (14.5 s and 33.9 s), where every other path stalls on the walk.
  - The same path loses rest 1, which only the diagonal at $k = 100$ solves, and rest 5.
  - No path in the plane serves every case. Each route of the portfolio is the only
    solver of some case: the second draw at $k = 1$ (goal 5 at 90%, and goal 4 at 70% with
    torques only), $k = 10$ with the second draw (rest 4 with torques only), $k = 100$ on
    the diagonal (rest 1) and $k = 300$ on the diagonal (rests 6 and 10).
  - The walk's failures are spread evenly along it in $\log w$: about 40% of its solves
    at every weight on goal 3 at 80%. So it is eventful throughout, not only near
    $w_*$. Where it stalls varies by case: goal 0 at 70% at $\log_{10} w = -1.86$ of
    $-2$, rest 4 at $-0.56$.
- **Used by.** R24, R45, and the portfolio's weight routes. Soundness rests on (1)
  only: no answer is accepted on (2)'s account, which only explains why the route is
  shorter.

### S. The route's step: the controller's failures and the predictor's order — proved (elementary)

- **Statement.** Along a stretch of the route with one structure, let Newton converge
  from a predictor $p(h)$ exactly when its error $\|p(h) - v(s + h)\| \le \rho$, Newton's
  radius. For a predictor of order $q$ the error is $C h^q$, the secant has $q = 2$ and
  the quadratic through three solutions $q = 3$. Write $h^* = (\rho / C)^{1/q}$ for the
  largest convergent step.
  1. A controller that multiplies the step by $g > 1$ after a success and by $1/2$ after
     a failure, on a stretch where $h^*$ is constant, fails a fraction
     $\ln g / \ln(2g)$ of its attempts in the long run: 37% for $g = 1.5$.
  2. If $\rho$ shrinks like the weight $w$ (W (2)), then $h^* \propto w^{1/q}$. So a
     higher-order predictor's steps shrink more slowly as $w \to w_*$, and the number of
     steps over a walk of the weight falls.
- **Proof.**
  1. $\log h$ moves by $+\ln g$ or $-\ln 2$ and stays within a bounded band about
     $\log h^*$, since it fails above and succeeds below. Over $N$ attempts with $F$
     failures, the net change $(N - F)\ln g - F\ln 2$ is bounded, so
     $F / N \to \ln g / \ln(2g)$.
  2. Solve $C h^q = \rho$ for $h$.
- **Seen (2026-11-20).**
  - On the weight's walk the failures are spread evenly along it, about 40% of the
    solves on goal 3 at 80%: (1)'s equilibrium, not a property of particular points.
  - The walk's steps average about 0.006 decades of $w$, as (2) with a small $\rho$
    predicts.
  - With the quadratic predictor (R48), rest 12 at $k = 100$ takes 33.3 s instead of
    42.3 s, and goal 3 at 80% 76.4 s instead of 84.3 s, with 201 steps instead of 244 and
    73 failures instead of 100.
  - Remembering the last failed step (R46) cuts goal 3 at 80%'s failures from 100 to 82,
    but not its time.
  - *On the census page.*
    - With R48 on every leg: 84 of 90. Rest 12 is gained, and goal 4 at 70% (torques
      only, 14.2 s before, on a route that never moves the weight) is lost.
    - With R48 only on the legs that move the weight, where (2) applies: 85 of 90,
      with nothing lost and the common solves 7% faster.
  - *Where the hypothesis fails (2026-11-20).* (1) assumes Newton converges exactly
    below a radius. On goal 3 at 80%, most steps with $\Theta \ge 2$ have a first
    iterate outside the residual's domain, or across a held-set kink (Lemma AC), at
    particular points of the route. A controller built on (1), bisecting between the
    last success and the least failure (R59), took 133 s against 47 s: after such a
    point its bracket keeps the steps short. So (1) describes the controller's
    equilibrium, not where the steps are limited.
- **Corollary (an event's cut).** A step shortened to end at a located or predicted
  event (R16, R64) is not a failure of Newton at that length: it says nothing about
  $h^*$, which the accepted steps before it bound from below. So the step after it may
  return to the step planned before the cut; past a birth, Lemma E's square-root growth
  of the young arc's width can make that too long, and the failure is then an ordinary
  one, halved as any other.
- **Used by.** R46, R48, R65 (the corollary).

### AC. Newton's progress is measured in its own norm, not the residual's — proved

- **Statement.** Let $\Psi : \mathbb{R}^n \to \mathbb{R}^n$ be $C^1$ near $v_0$ with
  $J = D\Psi(v_0)$ nonsingular. Let $\Delta v = -J^{-1}\Psi(v_0)$,
  $v_1 = v_0 + \Delta v$, and let $\bar\Delta v = -J^{-1}\Psi(v_1)$ be the simplified
  correction. Write $\Theta = \|\bar\Delta v\| / \|\Delta v\|$ for the contraction.
  1. *(Invariance.)* For every nonsingular $A$, the system $A\Psi = 0$ has the same
     Newton iterates, the same $\Delta v$, $\bar\Delta v$ and $\Theta$. The residual
     ratio $\|A\Psi(v_1)\| / \|A\Psi(v_0)\|$ can take any value in
     $[\Theta/\kappa,\ \kappa\,\Theta]$ with $\kappa = \operatorname{cond}(J)$.
     That is, $$\frac{\|\Psi(v_1)\|}{\|\Psi(v_0)\|} \le \kappa(J)\,\Theta .$$
  2. *(Convergence.)* If $\|J^{-1}(D\Psi(v) - D\Psi(w))\| \le \omega\|v - w\|$ near
     $v_0$ (affine-covariant Lipschitz), then $\Theta \le \tfrac12\omega\|\Delta v\|$.
     If $h_0 = \omega\|\Delta v\| < 2$, the chord (simplified Newton) iteration from
     $v_0$ converges to the solution, with each simplified correction contracted by at
     least $\Theta$ to first order. So $\Theta < \tfrac12$ is a sufficient local test
     of progress, and a test on $\|\Psi\|$ is not: by (1) it can reject a step with
     $\Theta$ small whenever $\kappa(J)\Theta \ge \tfrac12$.
  3. *(Budget.)* The chord iteration keeps $J$, so it contracts linearly, by about
     $\Theta_k$ at step $k$. To go from a residual $e_0$ to the tolerance $\tau$
     within $N$ iterations it needs $\Theta_k \lesssim (\tau/e_0)^{1/N}$. With
     $N = 12$, $e_0 = 10^{-2}$ and $\tau = 10^{-10}$, that is about $0.2$. So a step
     accepted with $\Theta_k > \tfrac14$ is followed by a fresh Jacobian (Newton's
     quadratic rate), as Deuflhard's $\Theta_{\max} = \tfrac14$ prescribes.
  4. *(A carried Jacobian.)* Let $\tilde J = D\tilde\Psi(\tilde v)$ be the Jacobian at
     the last solution $\tilde v$ of a nearby problem $\tilde\Psi$ (the route's
     parameter $\tilde s$, the same structure). The chord with $\tilde J$ for $\Psi$
     (parameter $s$) contracts its corrections by at most about
     $$\Theta \lesssim \|\tilde J^{-1}(D\Psi(v) - \tilde J)\| \le
       \omega\,\|v - \tilde v\| + \tilde\omega\,|s - \tilde s| ,$$
     with $\tilde\omega$ the affine-covariant Lipschitz constant of $D\Psi$ in $s$.
     Along a path both terms are $O(ds)$. So a carried Jacobian serves while
     $\omega\|v - \tilde v\| + \tilde\omega\,ds \lesssim \tfrac14$, and (3)'s test,
     applied to the measured $\Theta$, refreshes it exactly when it no longer does.
     The answer is unchanged: the chord still stops at the tolerance in the residual.
  5. *(No admissible damping.)* Under (2)'s model, the damped step $v_0 + \lambda\Delta v$
     has simplified correction at most $(1 - \lambda + \tfrac12\lambda^2 h_0)\|\Delta v\|$,
     $h_0 = \omega\|\Delta v\|$, and the full step's contraction is
     $\Theta \le \tfrac12 h_0$. Deuflhard's restricted monotonicity test
     $\Theta(\lambda) \le 1 - \lambda/4$ can then hold only for
     $\lambda \le 3/(2h_0) \le 3/(4\Theta)$. The chord's dampings are $1/2, \dots, 1/16$,
     so for $\Theta > 12$ none of them is admissible: its backtracking cannot make
     progress that the model certifies, and the solve fails as it would, with fewer
     Jacobians.
- **Proof.**
  - (1) $D(A\Psi) = AJ$, so $(AJ)^{-1}A\Psi = J^{-1}\Psi$ at every point. The
    corrections and $\Theta$ do not depend on $A$.
  - $\|\Psi(v_1)\| = \|J\bar\Delta v\| \le \|J\|\,\Theta\,\|\Delta v\|$ and
    $\|\Delta v\| \le \|J^{-1}\|\,\|\Psi(v_0)\|$, which gives the bound. Choosing $A$ to
    rotate $\Psi(v_0)$ and $\Psi(v_1)$ onto $J$'s extreme singular directions attains
    the ends of the range.
  - (2) $\Psi(v_1) = \int_0^1 (D\Psi(v_0 + \tau\Delta v) - J)\,\Delta v\,d\tau$, so
    $\|J^{-1}\Psi(v_1)\| \le \int_0^1 \omega\tau\|\Delta v\|^2 d\tau =
    \tfrac12\omega\|\Delta v\|^2$.
  - The convergence statement is the affine-covariant Newton–Mysovskikh theorem for
    the simplified iteration (Deuflhard 2004, Thms 2.5 and 2.10).
  - (3): $N$ linear contractions by at most $\Theta$ take $e_0$ to $\Theta^N e_0$ in
    the natural norm.
  - (4): the chord's error map is $e \mapsto e - \tilde J^{-1}(\Psi(v^* + e) - \Psi(v^*))
    = \tilde J^{-1}\int_0^1 (\tilde J - D\Psi(v^* + \tau e))\,d\tau\; e$, whose norm is at
    most $\sup \|\tilde J^{-1}(D\Psi - \tilde J)\|$ on the segment; split
    $D\Psi(v; s) - D\tilde\Psi(\tilde v; \tilde s)$ through $(\tilde v; s)$.
  - (5): $\Psi(v_0 + \lambda\Delta v) = (1 - \lambda)\Psi(v_0)
    + \int_0^1 (D\Psi(v_0 + \tau\lambda\Delta v) - J)\,\lambda\Delta v\,d\tau$, so the
    simplified correction $-J^{-1}\Psi(v_0 + \lambda\Delta v)$ has norm at most
    $(1 - \lambda)\|\Delta v\| + \tfrac12\omega\lambda^2\|\Delta v\|^2$. The bound meets the
    test exactly when $\lambda \le 3/(2h_0)$, and $h_0 \ge 2\Theta$ by (2). The model
    certifies no damping beyond that; a test passed there is passed by an iterate the
    model does not vouch for. ∎
- **What it means for the route.** Near an L2 touch the path Jacobian is
  ill-conditioned: equilibrated $\sigma_{\min}$ of about $5 \times 10^{-4}$, so
  $\kappa$ is $10^3$ to $10^4$. The chord's old test, $\|\Psi(v_1)\| < \tfrac12
  \|\Psi(v_0)\|$, then rejects steps that Newton takes well.
- **Seen (2026-11-20).** Goal 3 at 80%, $k = 100$, main at 30d6b32:
  - Of the 35 path solves handed to MINPACK, 27 had no held-set change between the
    predictor and the first iterate. Their median $\Theta$ was 0.04 (range
    $4 \times 10^{-4}$ to 2.7), yet the chord's residual did not halve. A typical
    case ended its first step with the residual unchanged at $5 \times 10^{-3}$, then
    backtracked four times, then took 150 to 490 MINPACK residuals.
  - Those 35 solves cost 17.9 s of the route's 42.5 s of path solves.
- **The other causes of failed steps: the domain, and kinks.** The path residual is
  defined only where every riding arc's limits can be ridden within the control
  bounds (the holdable set, Lemma I). Inside that set it is only piecewise smooth: a
  riding arc's held set changes at events, and Lemma R keeps the STM continuous but
  not its derivative in $v$. On goal 3 at 80% (main), 105 chord solves had
  $\Theta \ge 2$:
  - in 76, the first Newton iterate is outside the domain, so the residual is not
    defined there (a riding fails to propagate);
  - in 23, it changes a riding arc's count of held-set events;
  - in 6, neither.
  (2)'s hypothesis fails in both of the first two cases, and AC claims nothing there.
  A large $\Theta$ there is the domain's edge or a kink crossed, not distance
  (R37's failure, `structure_certificates.md`).
- **Seen: (3).** In R55's first version, without the fresh Jacobian, a settle solve
  on rest 10 (route 7) used its twelve iterations at $\Theta \approx 0.4$ and stopped
  at $6 \times 10^{-7}$. The residual test had refreshed $J$ there and reached
  $6 \times 10^{-10}$.
- **Depends on.** Nothing of the problem's; the standard affine-covariant Newton
  theory (Deuflhard 2004, ch. 2).
- **To formalize.** (1) is linear algebra. (2) needs the integral form of the mean
  value theorem, which Mathlib has, and the Newton–Mysovskikh argument.
- **Used by.** R55; R61, through (4); R63, through (5); R37's $\Theta$ (sec. 5.1 of the same reference).

### V1–V5. The route as a one-parameter family

The arguments are in `route_family.md`. A *leg* is a segment
$\theta(s)$ of the route parameters (offsets, weight, smoothing), fixed when
it starts; $S$ is the structure, $\Psi_S(v, s) = 0$ the square shooting
system, and a *monitor* is a scalar that must stay $\ge 0$ (peak, width,
jump, density, gap, order, bound, end, held sign).

- **V1. Acceptance is the monitors — proved, relative to S1.** At $s = 1$,
  `exact_solves.verdict` accepts exactly when every monitor is $\ge 0$. Depends on H.
  - *The resolution of the sampled monitors (update, 2026-11-20).* The peak and density
    monitors are functionals of one extremal, read at the samples of one integration
    of it (801 points over $[0, T]$, by length on each segment). Between samples spaced
    $h$, a limit with $|\ddot g| \le M$ exceeds its larger sampled value by at most
    $M h^2/8$. With the rate $\dot g_i$ at a sample, the bound
    $g \le g_i + \max(\dot g_i, 0)^2/(2M)$ holds up to the next sample.
    - For a rate limit on the jerk chain, $\ddot g = u_j$, so $M$ is the jerk bound
      itself (30 on the census).
    - With $T \approx 1.3$ and 801 samples, $M h^2/8 \approx 10^{-5}$. The check's
      floor is $10^{-6}$ of a rate limit of 0.3 to 2. So the sampled check resolves
      violations to about 5 to 30 times its floor, not to the floor.
    - This bounds what V1 can claim from samples. Using the second bound would
      certify the floor without more samples; it is not done yet.
- **V2. Continuation with a fixed structure — proved.** With $D_v\Psi_S$
  nonsingular and the implicit events transversal, there is a unique $C^1$
  branch; the monitors are continuous along it, and wherever they are all
  positive the branch is a curve of accepted extremals. Depends on S2, S3,
  S7, R, N.
- **V3. Events are isolated, one at a time — sketch.** Under a
  transversality hypothesis (T), for almost every draw of the offsets each
  event is one monitor crossing zero transversally, no two coincide, and
  folds are simple. Depends on S8. *Gap:* (T) is checked only for births
  (Lemma D's mechanism).
- **V4. The event table for order 1 — partly proved.** Birth (E1) and death
  (E2) by Lemma E; fold (E8) by S9; split (E3) and merge (E4) open (outside
  Bonnans–Hermant's strict complementarity); reorder (E5) a sketch from B
  and J; an arc reaching an end (E6) open; constraint regularity failing,
  the corner and saturation cases (E7), open.
- **V5. A leg ends at $s = 1$, or fails visibly — sketch.** From a regular
  start, if every event met has a proved continuation and the curve stays
  bounded, it reaches $s = 1$ after finitely many events. Depends on V2 to
  V4, S8. *Gaps:* the table (V4) and boundedness, which must be detected.
- **V6. A birth is predicted by the secant of its margin — proved, relative to V2.**
  On a branch of one structure (V2), let $m_c(s) = \max_{t \notin A_c} g_c(t; s)$ be the
  margin of a limit $c$ not in the structure ($A_c$: its arcs, here none), in its scale.
  1. $m_c$ is Lipschitz in $s$ (a maximum of a $C^1$ family over a compact set), and
     $C^1$ near an $s$ where the maximizer is unique and nondegenerate, with
     $m_c' = \partial_s g_c(t^*(s); s)$ (Danskin; the envelope theorem).
  2. With accepted points $s_0 < s_1$ and $m_c(s_1) < 0 < \sigma = (m_c(s_1) -
     m_c(s_0))/(s_1 - s_0)$, the secant's zero $\hat s = s_1 - m_c(s_1)/\sigma$ satisfies
     $m_c(\hat s) = O(\sup|m_c''| (\hat s - s_0)(\hat s - s_1))$, so a step to
     $\hat s + \delta/\sigma$ ends with $m_c \approx \delta$ to that order.
  - *Proof.* (1) is Danskin's theorem for $\max_t g_c(t; v(s))$, with $v$ the $C^1$
    branch of V2 and $g_c$ smooth in $(t, z)$. (2) is the interpolation error of the
    linear interpolant through $s_0, s_1$, extended to $\hat s$. ∎
  - *Use (R64).* $\delta$ is R16's target, $0.2$ of `locate_tol`: the step ends inside
    the window in which the settle brings a new limit in (V1's monitor), instead of
    beyond it, where the step is rejected and R16 locates the birth after the fact. If
    the peak jumps (a second local maximum overtakes the first, where (1)'s
    hypothesis fails) the prediction is wrong and the step fails as before.
- **V2′. Correction: a monitor at a fixed time is continuous only away from held-set
  sweeps — proved, relative to P.** V2's monitors are continuous along the branch as
  functionals: the density as a function on the arc, not at one instant. Fix a time
  $t^*$ in an order-1 arc. Its held set at $t^*$ changes at the value $s_h$ where a
  control's saturation boundary $\tau(s)$ passes $t^*$, and $\tau$ is $C^1$ with
  $\dot\tau \ne 0$ by V2's transversal events. By P, $\eta(t^*; s)$ jumps at $s_h$
  by P's jump. So $\eta(t^*; \cdot)$ is $C^1$ on each side of $s_h$, and not across it.
  - *Consequence for R25.* R25 places the step where the secant puts
    $\eta(t^*) = 0.1\,\eta_1(t^*)$. Where $\eta(t^*)$ is continuous, the shorter
    step's end value is about a tenth of the last. Where it jumps at the base
    ($s_h = s_0$), the end value does not shrink, so no shorter step reaches a zero,
    and the locations go on shortening the step forever.
  - *Seen (2026-11-20).* Goal 3 at 80%, $k = 100$, with R51 on: at $s = 0.9398$ of
    the weight's walk, the `tau5_max` arc's density at $t = 0.78501$ "falls from
    3.83 to $-0.95$" in each of 15 consecutive steps, as the step falls by 0.82 each
    time from $1.4 \times 10^{-3}$ to $10^{-4}$. The route then stalls.
  - *Rule R54.* A second location at the same limit and time whose end value is not
    smaller by half is a jump at the base: no more locations, and R5 splits from
    there. With it, the same route solves (63 s).
- **Used by.** R25 (V2, with V2′: the density at a fixed time is $C^1$ in the route
  parameter away from held-set sweeps), R54 (V2′). Phase 2's follower (planned). Today, R1 (V3), R2, R10, R16,
  R17 (E1, E2), R5, R18, R21, R25 (E3) and R11 (E4) are pieces of it, and
  R30 and R31 watch V1's order and jump monitors on the route.

### Observation O4: what the parallel portfolio costs (2026-11-20)

- **Speed per process.** On homebox (8 cores, a laptop i9-11980HK), a CPU-bound process
  runs at 1.0, 1.0, 0.74, 0.56 and 0.51 of its single speed with 1, 2, 4, 7 and 8 busy.
  Seven copies of goal 3 at 80% at $k = 100$ take 106 s each, against 56 s alone. The
  cause is the hardware: with OpenBLAS held to one thread the times are the same.
- **The page's routes.** From the route record (`Diagnostics.routes`), on page 96:
  - Almost no route ends before the winner: on most cases all seven run until one finds
    the answer, at about half speed.
  - The winners are spread over all seven routes: 18, 16, 9, 9, 16, 10 and 7 cases.
  - So no route can be dropped without losing cases.
  - A case that a route solves in $T$ alone takes about $1.9\,T$ on the page: the 60 s
    cap is about 32 s of one core.
- **Consequence.** Goal 3 at 80% (56 s alone on its one solving route) needs a route
  about 1.8 times faster, not a different schedule.

### TB. The route's tolerance budget — proved (the budget), with a census measurement

- **Statement.** On the active-set route, the path problem at each point is solved to a
  residual of $10^{-6}$ (`path_tol`), and the settle's monitors judge at $10^{-6}$ of a
  scale: a density's rise relative to $\max(1, |\mu|)$, a violation relative to the
  limit's scale, the order of junctions to $10^{-8}$ of $T$ (R38). Integrate the route's
  arcs to $\mathrm{rtol} = \mathrm{atol} = \varepsilon$ with DOP853. Then each residual
  and each sampled monitor is off by at most $C\,\varepsilon$, where $C$ is the
  sensitivity of the row (or sample) to the integration error. That is the STM's norm
  along the arcs, of order 10 to $10^2$ on the arm's rows.
  - So $\varepsilon = 10^{-10}$ keeps the integration's part at most $10^{-8}$, two
    orders below every threshold on the route.
  - The exact problem (R4's solve, the acceptance and its checks) keeps its own
    tolerance of $10^{-12}$, so the answers are unchanged.
- **Proof.** DOP853's error per step is controlled to $\varepsilon$ in the mixed norm.
  The global error of a stable flow over a horizon of order 1 is a bounded multiple of
  it: $\|\delta z(t)\| \le \|\Phi\|\,\varepsilon$ to first order, and a row is a
  smooth function of $z$ at the arc's ends. The thresholds are fixed numbers. $\square$
- **What it does not say.** The path itself (its steps, births and splits) depends on
  the iterates, which move by up to the threshold. A looser tolerance can change which
  branch a route takes at an event, with no change in what each solve certifies.
- **Measured.** Census page 116 (release, R72, the route at $10^{-10}$):
  - 70 cases under 5 s against 68, and a mean of 4.287 s against 4.649 s.
  - The same 87 cases solve, in 373.0 s against 404.5 s.
  - Single routes run 8–19% faster with identical counts of Jacobians and residuals
    (goal 9 at 70%, rest 1, vgoal 9 at 70%).
  - Two routes' paths changed: vrest 12 takes 28.1 s against 20.3 s, and vrest 1
    32.5 s against 27.6 s.
  - At $10^{-9}$ some routes took a third more Jacobians, so $10^{-10}$ is kept.
- **Used by.** R74.

### DT. The decoupled tangent's budget — measured, relative to AC 4

- **Statement.** A path problem's Jacobian needs its riding arcs' STMs only to about
  $10^{-6}$ relative. The route tolerates relative Jacobian errors of up to
  $10^{-6}$ without changing its answers, and up to about $10^{-7}$ with its Jacobian
  counts within their own noise. So an STM from FNI's decoupled tangent propagator
  is enough. That means the state integrated alone, and one sixth-order
  Runge–Kutta piece of $\Phi' = (dF_b/dz)\,\Phi$ per accepted step, with $dF_b/dz$
  from the riding kernel at five points of the step. Its accuracy at tangent
  tolerance $10^{-4}$ is within that budget, and the state, the residuals and the
  exact solve are unchanged.
- **Why it suffices (AC 4).** A chord iteration with $\tilde J$ converges at the rate
  $\sup\|\tilde J^{-1}(D\Psi - \tilde J)\|$. A relative error $\delta$ in the STM
  blocks adds at most about $\kappa\,\delta$ to that rate. For the route the
  amplification was measured directly, not bounded through $\kappa$:
  - 84 runs: 14 cases' winning routes, with relative errors $\delta$ injected
    elementwise into every Jacobian.
  - All solved, with the same final times, for $\delta \le 10^{-6}$.
  - At $10^{-5}$ goal 2 at 70% took 814 Jacobians against 351.
- **The propagator's error** (vs. a $10^{-13}$ reference, 60 riding segments each):

  | case | current STM, max | order 4 at $10^{-4}$, max | order 6 at $10^{-4}$, max |
  |---|---|---|---|
  | goal 3 at 70% | $7.3 \times 10^{-10}$ | $6.1 \times 10^{-6}$ | $1.3 \times 10^{-7}$ |
  | vrest 3 | $7.0 \times 10^{-10}$ | $1.2 \times 10^{-5}$ | $5.8 \times 10^{-7}$ |

  The tail errors of a fixed-step offline test (up to $4 \times 10^{-3}$, at
  held-set changes) disappear, because the integrator's steps end at those changes.
- **Why it is cheaper.** A riding Jacobian evaluation costs about as much as one
  stage of the STM's right-hand side (about 23 µs on homebox), and the current STM
  is evaluated at all 12 stages of DOP853. The sixth-order piece needs four new
  Jacobians per step. On the 60 segments: 19.1 ms against 37.3 ms (goal 3 at 70%),
  and 75.2 ms against 94.5 ms (vrest 3).
- **Measured on routes** (13 cases' winning routes, alone on node-1): 44.2 s against
  54.5 s, every one faster (0.57× to 0.94×), with the same final times.
- **Used by.** R75.

### HE. A held-set change inside one step — proved, with a census case

- **Setting.** With held-set events (R22), a riding arc is integrated with its held
  set fixed between events. Each control's guard (its gap to its bound, or a held
  control's multiplier) marks where the set changes, and the step restarts there.
- **Statement.**
  - **The defect.** Let a guard be positive at both ends of an accepted step, but
    negative inside it: a control reaches its bound and leaves it within one step.
    Then it has an even number of roots in the step, and a test at the step's ends
    sees none. The held set stays fixed through the excursion. Its control leaves the
    box, so the flow integrated is not the riding law's.
  - **The fix.** Test the guards also at $n$ points inside each step, on the
    interpolant. An excursion that contains one of those points is then found.
  - **Its reach.** That is every excursion longer than $h/(n+1)$ in a step of length
    $h$. Testing more points never loses a root that the ends find.
- **Proof.** A continuous guard with the same sign at both ends of an interval
  crosses zero an even number of times there. The scan reports a root only between
  test points of opposite sign. With more test points every sign change between the
  ends is still bracketed, and an excursion that contains a test point makes a
  bracket of its own. $\square$
- **Why it matters.** The residual and its Jacobian integrate the same arc with
  different steps. With the STM the steps are shorter, because its entries are under
  error control too. One evaluation can then see an excursion that the other steps
  over. Newton converges the Jacobian evaluation's residual, while the acceptance
  checks sample the plain one. A solution can be rejected for a flow it does not have.
- **Seen.** Rest 2 with rate and position limits (route 2), on census page 122.
  - The exact solve converged: residual $6.8 \times 10^{-12}$ evaluated with the
    Jacobian, but $7.2 \times 10^{-3}$ evaluated without it.
  - The split was one stretch of the `tau1_max` arc, on $[0.502, 0.631]$. There
    control 1 reaches its bound at 0.532 and leaves it.
  - With the STM the integration saw both changes. Without it there were 122
    evaluations, no reset, and an end state $4.85 \times 10^{-4}$ away from the
    riding law's, which the integration without events also gives.
  - The trajectory checks then saw `w3_min` violated by $2.1 \times 10^{-6}$ and
    rejected the solution.
  - With R78 the case solves in 7.2 s, at the final time of the solution that was
    rejected.
- **Tested.** On the two-link arm at rtol $10^{-6}$, so that steps are long:
  - 800 draws of riding arcs, each half a second long.
  - Ends only: one arc lost both resets and ended $1.2 \times 10^{-2}$ from the law,
    and on two arcs the state alone and the state with its STM saw different resets.
  - With 4 interior points: every arc within $10^{-5}$ of the law, with the same
    resets in both.
  - At rtol $10^{-10}$ no arc of the 564 is affected. The interior tests cost 19%
    more evaluations of the riding right-hand side there.
- **Used by.** R78.

### Observation O9: what is still not analytic, and where the time goes (2026-11-25)

- **The map of the arm's problem.**
  - **Joints:** six chains $q' = w$, $w' = a$, $a' = j$, with the jerks in a box.
  - **Cost:** $1 + \sum r_i j_i^2 / 2$.
  - **Limits:** torques $\tau = M(q) a + c(q, w) + G(q)$ at order 1, rates at order
    2, angles at order 3.

  | Piece | Status | By |
  |---|---|---|
  | Free arcs: flow, costates, STM, cost | closed form | T |
  | Arcs riding rate (or angle) limits, alone or together | closed form | T″ |
  | Touches, jumps, junction rows | algebraic in the closed forms | J, Q, H2 |
  | Arcs riding a torque limit (alone or with rate limits) | integrated | none |

- **Measured on single routes, each alone on its machine**, with every segment
  timed:

  | Case (route), machine | Route time | Riding torque limits | Free arcs | Rate-only arcs |
  |---|---|---|---|---|
  | vrest 12 (2), node-1 | 29.0 s | 70% | 1.4% | 0.9% |
  | rest 4 (6), node-1 | 8.5 s | 67% | 1.9% | none |
  | vgoal 4 at 70% (4), core | 34.8 s | 46% | 1.6% | 1.0% |
  | vgoal 3 at 80% (5), core | 47.3 s, unsolved there | 63% | 1.3% | 0.9% |

  Core runs Python more slowly than node-1, so its glue takes a larger share.
  Vgoal 3 at 80% solves on node-1's route 5 in 15.8 s but not on core's: the
  routes are sensitive to the machines' small numerical differences.

  - Residuals without the STM are called 4 to 6 times as often as Jacobians (the
    chord steps of AC). The two halves of the torque riding cost about the same.
  - The rest of each route is Python glue and the closed forms' own calls.
- **Torque arcs are long and never saturated.**
  - In the answers they cover 51 to 80% of $t_f$ (vrest 12: 1.358 s of 1.692 s).
  - Riding them leaves 2 to 5 jerks free: every jerk is held at a bound or pinned
    by a ridden row for at most 1% of a torque arc's time.
  - So the state flow on them always depends on the costates, and no reduction to
    the state alone applies.
- **Where the routes spend their steps** (vrest 12, route 2: 522 step lines):
  - **Halving cascades at three points, about 110 steps.** At $s = 0.457$ they are
    coincident rate touches (Lemma RS). At $s = 0.847$ and $0.92$, Newton's iterates
    give arcs that run far past $t_f$, such as `tau1_max` on $[0.21, 6.27]$. 337 of
    358 riding failures are of this kind, in the annealing stage.
  - **R2's one-by-one offset moves, about 120 steps.**
  - **The rest** are 1 to 3 steps per change of structure.
  - Time is spent where the torque arcs are: 25.7 of 28.5 s at structures with two
    torque arcs.
- **Consequence.** The work left to remove is torque riding, times the number of
  evaluations. Analysis can still reduce the evaluations (steps that fail, iterates
  that leave the domain), not the integration itself: no torque arc of this arm has
  a closed form, since one joint riding $\tau = T$ is a pendulum-type equation.

### RS. Reflection symmetry of decoupled chains — proved

- **Statement.** Take Lemma T's chains, $s_0' = s_1, \dots, s_{L-1}' = u$, and any cost
  $L(u)$. Map
  $$\tilde s_m(t) = (-1)^{m+1} s_m(T - t) + \delta_{m0}\,c, \qquad \tilde u(t) = (-1)^{L+1} u(T - t).$$
  - **What it preserves.** The dynamics, the cost, and any box symmetric under
    $u \mapsto (-1)^{L+1} u$ (every box when $L$ is odd, as for the jerk chain,
    where $\tilde u(t) = u(T - t)$).
  - **Ends.** With $c = q_0 + q_f$ it maps rest-to-rest motions from $q_0$ to $q_f$
    to themselves.
  - **Limits it keeps.** Two-sided limits on odd-index states (rates); limits
    symmetric about 0 on even-index states above 0 (accelerations); and angle
    limits centered on $(q_0 + q_f)/2$.
  - **The conclusion.** Where the problem's minimizer is unique, it is symmetric.
    Each chain's $s_1$ (the joint rate) is even about $T/2$, so its extremum is at
    $T/2$, for every joint at once.
- **Proof.** Differentiating, $\tilde s_m' = (-1)^{m+2} s_{m+1}(T - t) = \tilde s_{m+1}$,
  and the last equation gives $\tilde u$. The cost is a time integral of $L$, so it is
  invariant. The ends and the limits are checked term by term. A unique minimizer
  equals its image. $\square$
- **What breaks it.** Torque limits: $q \mapsto c - q$ changes $M(q)$, $c$ and
  $G$. So do angle limits that are not centered, and ends that are not at rest.
- **Consequence for the route.** Until a torque arc is born, the route's path
  problems are of this kind: their offsets move the limits' levels, not the
  symmetry.
  - Every rate-limit touch is then born at $t = T/2$, coincident in time.
  - Lemma D's random offsets separate these births in $s$, but not in $t$.
  - Vrest 12's first cascade is this: `w3_max` and `w4_max` touched at $0.65661 =
    t_f/2$, then `w1_max` failing to be born at the same instant, for 40 steps.
  - It costs little, since only closed-form arcs are integrated before a torque arc
    is born (1.7 s of 28.5 s). It is a known degeneracy for any rule that seeds
    coincident touches.
- **Used by.** None yet; it explains the cascade.

### Observation O10: torque limits are not acceleration limits at a frozen pose (2026-11-25)

- **The idea tested.** At a frozen pose $\bar q$, each torque limit becomes an
  acceleration limit
  $(-T_i - G_i(\bar q))/M_{ii}(\bar q) \le a_i \le (T_i - G_i(\bar q))/M_{ii}(\bar q)$.
  That is a limit on one chain state, so every arc of the resulting decoupled
  problem would be closed form (T″). Solved with the same machinery, it could seed
  the true problem near its structure.
- **Measured** with $\bar q = (q_0 + q_f)/2$:

  | Case | Surrogate $t_f$ | True $t_f$ |
  |---|---|---|
  | vrest 12 | 2.134 | 1.692 (26% shorter) |
  | rest 1 | 2.463 | 1.684 (46% shorter) |

  The surrogate's structure is the base joint's acceleration limits alone, with none
  of the true rate arcs. Four other cases had no surrogate answer.
- **Why.** The true answers reshape the arm. The shoulder and elbow fold it in to
  cut the base joint's inertia $M_{11}(q)$, which is also why so many answers swing
  past their start-to-goal range (Observation O8's cases). The couplings in $\tau_1$
  are what makes the motion fast, not a perturbation of it.
- **Consequence.** No seed from a single pose. An analytic surrogate would have to
  carry $M(q)$ along the motion, which makes it the true problem.

### Observation O11: what stops Newton on the weight's walk (2026-11-25)

- **Where the time goes.** Single routes, each alone, with every evaluation timed
  (homebox-core):

  | Case (route) | Route | Jacobians | Residuals | Failed evaluations |
  |---|---|---|---|---|
  | rest 4 (6) | 15.6 s | 715 (5.6 s) | 2,366 (4.6 s) | 519 (2.4 s) |
  | vrest 12 (7) | 19.1 s | 530 (8.4 s) | 2,225 (6.7 s) | 219 (1.5 s) |

  - Rest 4 reaches its final structure (`tau1_max`, `tau1_min`) after 1 s and 70
    residuals. The other 14 s are the same structure, with no event on it, along the
    walk of $s$ from 0.34 to 1 (V2: nothing to settle).
  - Over $s \in [0.7, 1]$ the steps are 0.003 to 0.007, and the controller cycles:
    a step fails, the half step converges, it grows by 1.5 and fails again (Lemma S (1)).
- **Iterates outside the domain are a symptom.** Out-of-domain iterates (junctions out of
  order, or past $t_f$) cost 10% of vrest 12's evaluation time and 1% of rest 4's.
  - Of rest 4's 483 failed rides, 255 fail at the entry: the riding law is undefined
    there, with relative margins down to $-1.4 \times 10^3$, median $-0.008$.
  - The answer's `tau1_max` entry is near the edge: relative margin 0.07, falling to 0
    about 0.03 s earlier.
  - Riding past the edge on R14's held set (R81, in `structure_certificates.md`) makes
    69 to 296 of them ride through, but the route takes the same steps and fails them
    all the same.
- **The failed steps are Newton's, from a good predictor.** On rest 4, at failed steps
  late in the walk, the true solution at the step's target was reached by 12 substeps
  and the residual scanned along the segment to the guess:
  - The guess's error is 97% in one unknown, `tau1_max`'s entry time ($3.3 \times 10^{-4}$).
  - The nonlinearity grows exactly as $\alpha^2$: $7.4 \times 10^{-4}$ at $\alpha = 0.01$,
    7.4 at $\alpha = 1$. It is smooth, not a kink.
  - Newton's natural-norm ratio reaches 0.08 at $\alpha = 0.01$, a step of
    $3 \times 10^{-6}$ s in $t_{\rm in}$.
  - It shows in the rows after the arc: `tau1_min`'s entry row and terminal rows 12 and 13.
    The arc's own entry row stays linear.
  - The entry is regular: $g \approx -510\,\delta t^2$ before it. The Jacobian's smallest
    singular value ($1.9 \times 10^{-2}$, against $6.7 \times 10^5$) is `tau1_max`'s exit
    time, not its entry.
- **Multiple shooting does not help.** The same scan with 2, 4 and 8 nodes per stretch
  cuts the raw nonlinearity tenfold per doubling. In Newton's norm the ratio at
  $\alpha = 1$ is 81 (single), 103, 43 and 16. With nodes it sits in one row, joint 2's
  acceleration at the first node inside the arc. There its linear term along the error is
  $-6.7 \times 10^{-6}$, against a quadratic term of $2.1 \times 10^{-2}$.
- **Consequence.** The walk is limited by a local defect at the torque arc's entry
  (Lemma JL), not by the length of the arcs. Projecting the entry times onto their rate
  rows rescues the steps whose error lies in them (5 of 7 scanned on rest 4). Done before
  every retry on the route (R84), it rescues few and costs more than it saves.
- **What the step controller can and cannot gain** (`structure_certificates.md`, R82 and
  R85). Dropping the lower-order guesses after a failed one, and a cubic predictor, each
  speed most slow routes. But each also sends a few routes onto much longer paths
  (goal 4 at 70%: 47.0 s against 2.9 s; vrest 10: 27.8 s against 11.7 s), and on the census
  neither is a net gain. What decides those routes is a handful of steps beside changes
  of structure, where Lemma S's single smooth stretch does not hold.

### JL. The entry time is Newton's worst unknown where a jerk ramps into the entry — sketch, with a census scan

- **Setting.** An order-1 arc's entry, under C1–C2, with tangential junctions (Lemma J:
  the control is continuous there). A free control $u_k = -s_k^2 S_k / w$ is on its ramp
  as the arc is entered: joint 1's jerk on the census's torque arcs (O3).
- **Statement.**
  - Moving the entry time by $\delta$ moves the motion after it by first-order terms:
    the costate jump's dependence on $x(t_{\rm in})$, and the rate row's $\ddot g$.
  - At second order it moves it by $\tfrac12 G (\dot u^- - \dot u^+)\,\delta^2$, through the
    jump of the control's derivative at the entry.
  - On the ramp $\dot u_k^- = -s_k^2 \dot S_k / w$, while the riding law's $\dot u^+$ is
    $O(1)$. So the second-order term overtakes the first at $|\delta| = O(w)$, and that
    is Newton's radius in $t_{\rm in}$. It is Lemma W (2)'s mechanism, but the ramp ends at
    the junction, so its effect does not average out over a short ramp.
- **Proof sketch.** Write the motion after the entry as $\Phi_b(t, t_{\rm in})$ applied to
  $\Phi_f(t_{\rm in}, t_0) z_0$ with the jump. Differentiate twice in $t_{\rm in}$: the
  first derivative carries $F_f - F_b$ at the junction, which Lemma J's continuity makes
  vanish in its control part. The second carries $\dot F_f - \dot F_b$, whose control part
  is $G(\dot u^- - \dot u^+)$.
- **Gap.** The size of the first-order terms that remain is not bounded. The scan above
  measures the ratio, and the radius it implies is only checked on rest 4's walk.
- **Consequence.** The rate row restricted to $t_{\rm in}$ is a scalar function along the
  free arc, so a secant (or a bracket) finds its root whatever the ramp's slope. That
  repairs a guess whose error lies in the entry times. Most of the route's failed guesses
  have their error elsewhere (O11).
- **Used by.** None (R84 and R87 tried). Observation O12 confirms the consequence on the
  route's own guesses.

### WS. The secondary weight scales out of the extremal field — proved (elementary)

- **Setting.** The running cost is $L_0(t) + w L_1(t, x, u)$ with $L_0$ free of the states
  and the controls (the minimum time's $L_0 = 1$), and $w$ appears nowhere else: not in
  the dynamics, the limits, the terminal cost or the boundary conditions. The unknowns
  $v$ are the states and times (the free initial states, the junction and final times)
  and the multipliers (the costates $\lambda$, the boundary multipliers $\nu$, the
  entries' jumps $\pi$, the touches' multipliers). $P$ is the diagonal projector onto
  the multipliers.
- **Statement.**
  1. With $\mu = \lambda / w$ (and $\nu, \pi$ and the riding multipliers $\eta$ divided by
     $w$ too) the extremal field does not depend on $w$. The optimal and riding controls,
     the states' and the scaled costates' flows, and the jumps are those of the running
     cost $L_1$. $w$ is left only in the constant $L_0 / w$ of $H / w$.
  2. So every residual row is of degree 0 or 1 in (multipliers, $w$) jointly. Degree 0:
     the states' boundary rows, tangency, the limits' rates. Degree 1: the costates'
     rows, the jumps, the multiplier rows, and $H$ continuity, where $L_0$ cancels. The
     exception is the row of $H(t_f) = 0$, which keeps $L_0(t_f)$. Write $D_\alpha$ for the
     scaling of the multipliers by $\alpha$. Then
     $R(D_\alpha v;\ \alpha w) = W_\alpha R(v; w) + (1 - \alpha)\, c$, where $W_\alpha$ is
     $1$ or $\alpha$ by row and $c$ is that constant (plus any part of a terminal cost
     that does not scale).
  3. At a solution, $w\, \partial R / \partial w = -(J P v + c)$. So along the weight,
     $dv / d\ln w = P v + J^{-1} c$, exact with the Jacobian the solver has.
  4. The limits' offsets enter only the limits' values, not the flow (Lemma OF).
- **Proof.** $u^\star$ minimizes $L_0 + w L_1 + \lambda \cdot f = w (L_0 / w + L_1 + \mu \cdot f)$,
  and the term $L_0 / w$ is free of $u$. Riding's quadratic program scales in the same
  way, with $\eta / w$. The costate equation is $\dot\mu = -\partial_x (L_1 + \mu \cdot f)$,
  because $L_0$ is free of $x$, and the jumps are linear in the multipliers. That gives
  (1) and (2). Differentiating (2) in $\alpha$ at $\alpha = 1$ gives
  $J P v + w\, \partial_w R = W' R - c$, and $R = 0$ at a solution, which gives (3). The
  constant $c$ comes from the boundary kernel alone, $c = 2 R_b(1) - R_b(2)$ at the
  multipliers scaled by 1 and 2, since that row is affine in $\alpha$ and the states' flow
  is the same.
- **Consequence.** The path's exact tangent $dv/ds$ in the weight costs one Jacobian and
  no extra integration, and in the offsets nothing more (Lemma OF). A Hermite predictor
  through two solutions and their tangents has error $O(h^4)$, where the secant's is
  $O(h^2)$. The rate of any event time, which is an unknown, is the tangent's
  component.
- **Used by.** R95, R96, R97.

### OF. The offsets move only the limits' values — proved (elementary)

- **Setting.** The regularized limit $c$ is $g_c(t, x) - o_c \le 0$, with its penalty
  weight $\rho_c$ zero in the exact problem the route solves at each step. $R$ is the
  multi-arc residual at fixed unknowns $v$.
- **Statement.** $\partial R / \partial o_c$ is $-1$ on each row that holds $g_c - o_c$ (the
  first tangency row of an entry onto $c$ or a touch of it), the boundary kernel's
  $\partial R_b / \partial o_c$ on its rows, and zero on every other row.
- **Proof.** With $\rho_c = 0$ the free arcs' $H$ has no term in $o_c$, so neither has
  their flow. A boundary arc of order $q$ rides $\frac{d^q}{dt^q}(g_c - o_c) = 0$, which
  is $g_c^{(q)} = 0$: its control, multiplier and flow are free of $o_c$. So the state
  and costates at every event are, for fixed $v$, free of $o_c$. Of the rows, the
  tangency rows $N_j = (g_c - o_c)^{(j)}$ have $\partial N_0 / \partial o_c = -1$ and are free of
  $o_c$ for $j \ge 1$; the jumps $-N_x^T \pi$, the rates, the multiplier rows, $H$
  continuity, the ties and the nodes' rows have no $o_c$; the boundary kernel's rows
  have their own $\partial R_b / \partial p$, generated with the rest. Events that only
  restart the integration where $g_c = o_c$ on a free arc change nothing, since the
  flow is the same on both sides.
- **Consequence.** R95's offset part is a sparse vector and one call of the boundary
  kernel's Jacobian: no integration, where a difference of residuals cost one.
- **Used by.** R95 (`tangents.offset_rows`, `MultiArcShooting.limit_rows`).

### MR. A margin moves at the envelope theorem's rate — proved (elementary)

- **Setting.** A structure fixed along the route, a limit $c$ not in it, and its margin
  $M(s) = \max_t g_c(t, x(t; s)) - o_c(s)$ over the stretches where $c$ is not ridden.
  $v(s)$ is the branch, $dv/ds$ its exact tangent (Lemmas WS and OF), and $D(t) = dz(t)/dv$
  the sensitivity, integrated with the STM from its segment's start.
- **Statement.**
  1. Where the peak $t^\star$ is inside a segment and nondegenerate ($\dot g = 0$,
     $\ddot g < 0$), $M'(s) = g_{c,x}(t^\star)\, \dot x^\star - o_c'$ with
     $\dot x^\star = D_x(t^\star)\,(dv/ds - \ln 10\, \ell' P v)$, $\ell = \log_{10} w$.
  2. Where the peak is at an event (a segment's end), $t^\star$ moves with the event and
     $D$ is the moving end's, $D + F \otimes dt^\star/dv$.
  3. From a time $\hat t$ near the peak, $t^\star = \hat t - \dot g / \ddot g$ to second order,
     $M = g(\hat t) - \dot g^2 / (2 \ddot g)$, and $M' = \partial_s g(\hat t) + (t^\star - \hat t)\,
     \partial_s \dot g(\hat t)$ with $\partial_s \dot g = \dot g_z D\,(dv/ds - \ln 10\, \ell' P v)$.
- **Proof.** (1) is the envelope theorem: $M = g(t^\star(s), s)$ and $\partial_t g = 0$ at
  $t^\star$, so only $\partial_s g$ is left. The states' flow is unchanged when the
  multipliers and $w$ scale together (Lemma WS 1), so $w\, \partial_w x = -D_x P v$ at fixed
  $v$; the offsets do not move the flow (Lemma OF), only $g_c - o_c$. In (2) $t^\star$ is an
  event time, an unknown, and $\partial_t g \ne 0$ there. (3) is one Newton step on $\dot g$
  and Taylor's theorem; $\dot g$ is unchanged under the scaling too, which cancels its own
  $w$-dependence against the costates', so the same direction serves.
- **Consequence.** A margin's rate costs one evaluation with the Jacobian and one
  integration of the segments that hold a peak, up to it, where a difference costs two
  evaluations and is contaminated by the samples' motion: a sampled maximum moves with
  the event times that place the samples.
- **Used by.** R64 and R16 under R95 (`event_margins.margin_rates`), R97's births.

### PS. A single arc's residual has an exact parameter derivative — proved (elementary)

- **Setting.** One arc from $t_0(p)$ to $t_f$ (free, or fixed at $t_f(p)$), started at
  $z_0 = (x_0(p), \lambda_0)$, with bang-bang switches inside it; $R = R_b(z_0, z_f, \nu, t_f; p)$.
- **Statement.** $dR/dp = R_{b,p} + R_{b,z_0} z_{0,p} + R_{b,z_f}\, (\Phi z_{0,p} + \Psi
  - \Phi F(t_0)\, t_{0,p} + F(t_f)\, t_{f,p})$, where $\Psi' = A \Psi + F_p$ from $\Psi(t_0) = 0$,
  with the saltation $\Psi^+ = \Psi^- + (F^+ - F^-)(S_z \Psi^- + S_p) / \dot S$ at each switch.
  Every term is generated: $F_p$, $S_p$ and $R_{b,p}$ by the kernels, and $x_{0,p}$, $t_{0,p}$,
  $t_{f,p}$ from the problem's expressions (`Kernels.start_gradients`).
- **Proof.** The chain rule through the flow map $z_f = \varphi(t_f; t_0, z_0, p)$, whose
  derivatives are $\Phi$ (in $z_0$), $\Psi$ (in $p$), $-\Phi F(t_0)$ (in $t_0$) and $F(t_f)$ (in
  $t_f$). At a switch the time $t_s$ solves $S(t_s, z(t_s); p) = 0$, which gives the saltation.
- **Consequence.** Along a continuation in the parameters, $dv/ds = -J^{-1} (dR/dp)\, dp/ds$
  exactly, for one integration with $\Phi$ and $\Psi$ (`SingleShooting.parameter_jacobian`).
- **Used by.** R100.

### Observation O12: the walk's failed guesses are outside Newton's radius, and the reduced map is not (2026-11-25)

Rest 4's route 6, at failed path steps on its walk of the weight. At each step the true
solution at the step's target was reached by substeps, as in O11. Measured on core.

- **Not the Jacobian's error.** With the route's loose path Jacobian (`PATH_JACOBIAN_RTOL`,
  R75's tangent) and with a tight one (the variational equations at the integration's
  tolerance):
  - The two agree to $2 \times 10^{-7}$ relative, or $1.6 \times 10^{-7}$ after
    equilibrating rows and columns. Their Newton steps from the guess agree to
    $10^{-7}$.
  - $\mathrm{cond}\,J$ is $2 \times 10^7$ to $7 \times 10^8$, and $10^4$ to
    $4 \times 10^5$ equilibrated.
  - The Newton step from the guess is 30 to 2,000 times longer than the guess's error
    (0.6 against $3 \times 10^{-4}$ late in the walk) and points away from the truth:
    cos −0.2 to −0.4. Damped down to 1/16, it lowers the residual at none of the late
    guesses.
- **The reduced map (Lemma JL: each order-1 entry's time solved from its rate row),
  with the Jacobian at the guess.** On the late guesses (four of seven), Newton converges
  quadratically in 4 steps: for example $5.1 \times 10^{-2}$, $3.5 \times 10^{-4}$,
  $1.9 \times 10^{-8}$, $1.7 \times 10^{-12}$. The route's own chord on that map succeeds
  from 5 of the 7 guesses, where on the full map it succeeds from none.
- **Consequence.** Lemma JL's defect is what stops these steps, and the elimination
  removes it there. As a rule on the whole route (R87, `structure_certificates.md`) it
  changes the route's path elsewhere, and loses.

### Observation O13: where the four unsolved cases stop (2026-11-26)

Each route of prest 4, vrest 4, vgoal 0 at 70% and vgoal 3 at 70%, alone and narrated,
then probed where it stops. Measured on node-1 and core.

- **Prest 4: a split that is nearly degenerate at the policy's weight.** Route 3 reaches
  the weight (forward and reversed). The exact answer is rejected by Lemma H: on the
  `tau1_min` arc $[1.1708, 1.3684]$, $\mu$ falls from 0.0102 to 0 at 1.1817, is negative
  to 1.20 (down to $-7 \times 10^{-4}$), rises to $1.2 \times 10^{-3}$ at 1.274 and falls
  to 0 at the exit.
  - Joint 2's jerk leaves its bound (+30) at 1.1818, where $\mu$ reaches 0. They coincide
    to $10^{-4}$ at every weight on the walk. The held control's law is
    $-R^{-1}(G^\top\lambda + \mu a)_2$ with $R^{-1} = 1/w$, so it is released at a
    multiplier of order $w$, near zero. This is Lemma U's case with $\mu(t_s) \approx 0$.
  - On the path ($s \approx 0.59$), R5's split converges ($3 \times 10^{-10}$), but its
    gap closes to $7 \times 10^{-5}$. The first piece's tail $[t_s, t_{\rm out}]$
    carries $\mu \approx -7 \times 10^{-6}$, no force, so its exit time is almost free.
    R28 refuses the split for that rise. With R28's tolerance loosened, the next step's
    residual falls only in proportion to the step (6.1 at $10^{-2}$, 0.08 at
    $1.6 \times 10^{-4}$): the split's Jacobian is nearly singular.
  - At the weight, the split's seed has a residual of 23. A multiplier of $10^{-3}$ moves
    the controls by $10^{-3} a / w$, so the gap cannot be jumped open there.
- **Vrest 4: a riding failure with the margin open.** Route 5's walk brings in a
  `w3_max` touch $10^{-5}$ after `tau1_max`'s exit. Both orders converge. From then on,
  every guess fails to ride `tau1_min` after the `w2_max` touch, at any step down to
  $1.4 \times 10^{-4}$. Along the last solution the margin of Lemma K is at least 0.38
  of the jerks' reach on that arc, so the failure is not Lemma I's edge. R9 does not
  change it.
- **Vgoal 0 at 70%: two loops in settle.** On route 6:
  - A step's solution has `tau3_min`'s exit before its entry. With R30 off, the
    violation monitor repairs that solution, and each repair converges back to it:
    about 150 rounds in 10 s. Rule R89 (`structure_certificates.md`) ends this loop, but
    loses on the census.
  - Then, at $s \approx 0.856$, a `tau4_min` touch is born, settles, and is undone at
    the next step, as the step halves towards it until the route stalls.
- **Vgoal 3 at 70%: MINPACK's fallbacks.** On route 5, 38 path solves fall back to
  MINPACK in 45 s and take 10.9 s, and 6 of them succeed. Several stop at once, with the
  residual unchanged ($4.1 \times 10^{-4}$ after 13 evaluations).
- **Consequence.** Three different events, none with a lemma yet:
  - a split whose piece ends at its own control's release with $\mu \approx 0$ (prest 4);
  - riding that fails with the margin open (vrest 4);
  - a touch that is born and undone at the same $s$ (vgoal 0 at 70%).

  Rule R90 (`structure_certificates.md`) solves prest 4 on another route (route 4, in
  31.4 s): its path solves stop failing where MINPACK did, and that route reaches an
  answer that passes. It does not reach the event above. The other three cases are
  still unsolved.

### ZC. Above its own cost's scale, the smoothing makes zero costates an extremal — proved (elementary), sketch (the degeneracy)

*Setting.* A bang-bang control $u \in [\ell, h]$ (mid $c$, half-width $r$) enters the
running cost as $a\,u$ with $a$ free of $u$, and the regularized problem adds
$\varepsilon\,((u - c)/r)^2/2$ (`regularize`). Its law is
$u^* = \mathrm{clip}(c - r^2 (a + \lambda^\top f_u)/\varepsilon)$.

1. *At zero costates* $u^* = \mathrm{clip}(c - a r^2/\varepsilon)$, a constant. It is
   strictly inside $[\ell, h]$ when $\varepsilon > |a|\,r$, and at the bound
   $\ell$ ($a > 0$) or $h$ ($a < 0$) when $\varepsilon \le |a|\,r$. *Proof:*
   $|a| r^2/\varepsilon < r$ exactly when $\varepsilon > |a| r$.
2. *A minimum-fuel transfer* (`orbits.low_thrust_transfer(objective="fuel")`):
   $a = T/c$, $r = 1/2$, the direction is $-b/\|b\|$ and $S = (T/c)(1 - \lambda_m)
   - (T/m)\|b\|$, with $\lambda_m' = -\delta T\|b\|/m^2$ along an extremal. Then
   $S' = -(T/m)\,\|b\|'$ exactly: the mass terms cancel. A throttle constant along an
   extremal is $\|b\|$ constant.
3. *Sketch (the degeneracy).* Where $\varepsilon > |a| r$ and the constant throttle of
   (1), steered by any direction, meets the ends, a family of extremals has
   $\|\lambda\| \to 0$: the direction depends only on $\lambda / \|\lambda\|$, the
   throttle on $\|\lambda\|$ only at order $\|\lambda\| r^2/\varepsilon$. The shooting
   map's Jacobian loses rank along $\|\lambda\|$ there, and the continuation in
   $\varepsilon$ stalls where the throttle of (1) falls below what the ends need.
   From $\varepsilon_0 \le |a| r$ the ends must be met through the costates, and
   that branch does not arise.

*Use.* `ProblemFamily.first_eps` starts the smoothing at `FIRST_EPS_FRACTION` $|a| r$ (0.06)
for a control with such a term; others start at 1 as before (Observation O14).

### FX. A free candidate's answer is an extremal however early it is tried — proved, relative to the kernels' switch events

*Setting.* `exact_candidates.attempt` builds, from a reading, candidates whose items are the
special arcs (boundary, touch, singular) and, for a control with singular arcs, the
switches between its held bounds. A candidate without items is the exact problem's
single shooting, on kernels whose bang-bang controls switch at the zeros of their
switching functions, located as events (`Switching`).

*Claim.* An accepted answer satisfies the maximum principle's first-order conditions,
and readiness (`READY_RAMPS`, `READY_EARLY`) changes only which readings are tried.
*Proof.* Without items the control is the law $\arg\min_u H$ at every instant: the
integration switches at each zero of $S$ it meets, whatever the reading said, and the
residual is the boundary conditions. A converged solve is therefore an extremal. With
items, the verdict (`exact_solves.verdict`) checks the multipliers, the Legendre condition and
the held signs, as for a late reading. Neither depends on when the reading was taken.
$\square$

*Cost.* A candidate tried before it is ready fails its exact solve and spends that
solve's evaluations (`attempt_evaluations`); rule R91 is judged on that trade.

### AV. The averaged transfer's Hamiltonian is the average of the minimized one — proved (elementary)

*Setting.* `averaged.averaged_transfer`: mean elements $\bar x = (p, f, g, h, k, \lambda, m)$,
quadrature nodes $s_j = -\pi + 2\pi(j + \tfrac12)/N$ with equal weights $\omega_j = 1/N$
(the trapezoid rule for the mean over a period), the eccentric longitude
$K_j = s_j$ (fixed: the window is any period, so it need not follow $\lambda$), and one control $u_j$ per node (a unit vector, and a throttle for
minimum fuel). The dynamics and the running cost are
$\bar F = \sum_j w_j(\bar x)\, F(\bar x, L_j, t_j, u_j)$ and
$\bar\ell = \sum_j w_j \ell(u_j)$ with $w_j = \omega_j D_j$,
$D_j = 1 - f\cos K_j - g\sin K_j$.

1. *Time weight (A1).* Along a Keplerian orbit $\lambda = K - f\sin K + g\cos K$ and
   $\lambda' = n$, so $dt = D\,dK/n$ and the time average over one period $2\pi/n$ of
   any $\phi$ is $\frac{1}{2\pi}\int D(K)\,\phi\,dK$ over any window of length $2\pi$ in
   $K$. The nodes' $w_j$ are this rule's weights; at a node the time is
   $t + \operatorname{wrap}(\lambda(K_j) - \lambda)/n$, within half a period of now (the wrap,
   into $[-\pi, \pi)$, is a kink of a time-dependent force's average). *Proof:*
   differentiate Kepler's equation; a periodic integrand's mean over a period does not
   depend on where the period starts.
2. *True longitude (A2).* $L(K) = K + 2\arctan\big(e_s / (1 + \beta - e_c)\big)$ with
   $e_s = f\sin K - g\cos K$, $e_c = f\cos K + g\sin K$, $\beta = \sqrt{1 - f^2 - g^2}$,
   and $dL/dK = \beta / D$. *Proof:* the equinoctial form of
   $\tan\frac{\nu - E}{2} = e\sin E/(1 + \sqrt{1-e^2} - e\cos E)$ and
   $d\nu/dE = \sqrt{1-e^2}/(1 - e\cos E)$, rotated by $\omega + \Omega$.
3. *The mean longitude's rate (A3).* With $\lambda(f, g, L)$,
   $\lambda' = n + \partial_L\lambda\,L'_{\text{pert}} + \partial_f\lambda\,f' + \partial_g\lambda\,g'$,
   where $L'_{\text{pert}} = L' - \sqrt{\mu p}\,(q/p)^2$ and, at fixed $L$,
   $\partial_L\lambda = D^2/\beta$, $\partial_f\lambda = -\sin K + D\,\partial_f K$,
   $\partial_g\lambda = \cos K + D\,\partial_g K$, $\partial_{f,g} K = -\partial_{f,g}L|_K / (dL/dK)$.
   *Proof:* the chain rule; $\partial_L\lambda\,\sqrt{\mu p}(q/p)^2 = n$ is Kepler's
   second law.
4. *Separation (the lemma).* $\bar H = \sum_j w_j\,(\ell(u_j) + \lambda^\top F(\bar x, L_j, t_j, u_j))$
   is a sum of terms each in one $u_j$, and $w_j > 0$ (for $f^2 + g^2 < 1$, $D > 0$,
   and the weights are positive). So
   $\min_{u_1..u_N} \bar H = \sum_j w_j \min_{u_j} H_j$: the problem's Hamiltonian,
   minimized over its controls, is the quadrature of the osculating Hamiltonian
   minimized pointwise, the averaged Hamiltonian of Geffroy & Epenoy (1997), and the
   minimizer at each node is the osculating law there ($u_j = -b_j/\|b_j\|$; the
   throttle by the sign of its switching function). *Proof:* minimization of a sum of
   functions of disjoint variables, each scaled by a positive weight.

5. *Short-periodic map (A5).* To first order the osculating elements are
   $x = \bar x + \eta(\bar x, \lambda, t)$ with $d\eta/d\lambda = (F - \bar F)/n$ and $\eta$ of
   zero mean over the revolution in time; $\eta$ at $x$ instead of $\bar x$ differs at second
   order. For a $2\pi$-periodic $g$ of zero mean, $G(\lambda) = \frac{1}{2\pi}\int_0^{2\pi}(s - \pi)\,
   g(\lambda + s)\,ds$ has $G' = g$ and zero mean. *Proof:* integrate by parts,
   $G' = \frac{1}{2\pi}[(s - \pi)g]_0^{2\pi} - \frac{1}{2\pi}\int g = g$, and
   $\int G\,d\lambda = \frac{1}{2\pi}\int(s - \pi)\,ds \int g = 0$. In the eccentric longitude
   $d\eta/dK = h = (F - \bar F) D/n$ (zero mean in $K$), so $H(K_0) = \frac{1}{2\pi}\int_0^{2\pi}
   (s - \pi) h(K_0 + s)\,ds$ is its zero-mean antiderivative in $K$, and zero mean in time
   (weight $D$) is $\eta = H - c$, $c = \frac{1}{2\pi}\int H D\,dK = (f b_1 - g a_1)/2$ with
   $a_1, b_1$ the first Fourier coefficients of $h$ (since $H$'s are $(a_1 \sin K - b_1\cos K)$).
   The integrand of $H$ is smooth but not periodic in $s$: Gauss-Legendre points, spectral.
   `averaged.mean_elements` gives $x - \eta(x)$; against the mean of a J2 flight over the
   revolution centred on now its error is under $10^{-3}$ of each element's short-period
   swing (the second order). The map is as smooth in $x$ as the forces are along the
   orbit: a force with a kink in position (an eclipse's edge, an atmosphere's table)
   moves a quadrature point across it as $x$ moves, so $\eta$ has a kink too; and a
   field's terms above the rule's degree in $K$ alias. A target in such a mean is rough
   at the solver's tolerance, so a target held through a continuation uses the zonal
   terms alone (`target="zonal_mean"`, the conventional mean elements, with their own
   $\bar J_n$): smooth, and fixed while $J_n$ and $w$ move.

*Consequences.* The maximum principle of the averaged problem is the canonical system of
the quadrature of the averaged Hamiltonian, with no change to `pontryagin.derive`. As
$N \to \infty$ the quadrature converges to the time average for smooth integrands,
spectrally: the trapezoid rule over a period is exact for harmonics below the $N$-th
(those of order a multiple of $N$ alias to the mean), so the averaged rates depend on
where the window sits, $\lambda$, only through the $N$-th harmonic and above. A rule
exact for polynomials instead (Gauss-Legendre) leaves a ripple in $\lambda$ whose
following cost 5870 right-hand sides per day's raise at $N = 8$ against 218 at
$N = 16$ (the ripple's size falls fast with $N$). A throttle switch inside the window is
a kink, where convergence is algebraic. Time-dependent forces make the integrand
non-periodic by their change over one revolution; the rule's error is then of second
order in the node spacing times that change.

*Use.* `averaged.averaged_transfer` builds the problem; `averaged.warm_start` takes its
extremal's costates and final time as the osculating transfer's first draw (the mean
longitude's costate for the true longitude's), and `averaged.through_average` runs both.
`orbits.low_thrust_transfer(target="mean")` targets $x - \eta(x)$ (A5), and
`averaged_transfer(start="mean")` starts from $x_0 - \eta(x_0)$: both ends in mean elements;
`target="zonal_mean"` holds the zonal terms' mean through the raise's continuation to the
full forces. Tests:
`tests/test_averaged.py` (A1-A3 against Kepler's equation and the osculating
equations, A4 on the derived control law, A5 against a J2 flight's window mean).

### SE. At a shadow's edge the variational equation's coefficient is unbounded but integrable — proved (elementary); the step-size consequence a sketch

*Setting.* Radiation pressure with a conical shadow (`analytical_astro_prop.radiation`):
the lighting ratio $\nu$ is the part of the Sun's disk (apparent radius $r_s$) that the
occulting body's disk ($r_o$, at the separation $\sigma$) leaves in view, and the
propagation restarts at its guards, the penumbra's edge $\sigma = r_o + r_s$ and the
umbra's $\sigma = r_o - r_s$ (`Kink` events).

1. *The lens (SE1).* Two disks of radii $R_1, R_2$ whose boundaries overlap to the depth
   $\delta$ (the sum of the radii less the separation) share the area
   $A(\delta) = c\,\delta^{3/2} + O(\delta^{5/2})$, $c = \tfrac{4\sqrt2}{3}\sqrt{R_1R_2/(R_1+R_2)}$.
   At the inner tangency (the umbra's edge, $R_1 = r_o > R_2 = r_s$) the Sun's sliver
   still in view is the same with $R_1 + R_2$ replaced by $R_1 - R_2$. *Proof:* a disk's
   segment of height $h$ has area $\tfrac43\sqrt{2R}\,h^{3/2}(1 + O(h/R))$; the chord's
   half-length $a$ gives $a^2 = 2R_1h_1 + O(h^2) = 2R_2h_2 + O(h^2)$, so
   $h_1 = \delta R_2/(R_1+R_2)$ to leading order, and the two segments sum to $c\,\delta^{3/2}$.
2. *Orders (SE2).* So $1 - \nu \propto \delta^{3/2}$ on the shadow's side of each edge
   and is constant on the other: $\nu$ is $C^1$, $\nu_x = O(\delta^{1/2})$ and
   $\nu_{xx} = O(\delta^{-1/2})$, the separation being smooth in the state. Along an
   extremal that crosses the guard transversally ($\dot\sigma \ne 0$ there), $\delta$ is
   proportional to $|t - t_g|$. The extremal's flow $F = (f, -H_x)$ holds $\nu_x$: it is
   continuous, of order $|t - t_g|^{1/2}$ at the edge. Its Jacobian $F_z$ holds $H_{xx}$
   and with it $\nu_{xx}$: of order $|t - t_g|^{-1/2}$, unbounded but integrable, so the
   state transition matrix $\dot\Phi = F_z\Phi$ exists and is continuous (Carathéodory).
   *Proof:* differentiate SE1.
3. *Steps (SE3, sketch).* An explicit Runge–Kutta step of length $h$ from the restart at
   $t_g$ integrates polynomials exactly, not $\int_0^h a\,s^{-1/2}\,ds = 2a\,h^{1/2}$: its
   local error on $\Phi$ is of order $|a|\,h^{1/2}\,\|\Phi\|$, so a relative tolerance
   $\rho$ needs $h \lesssim (\rho/|a|)^2$, which at $\rho = 10^{-12}$ falls below the
   spacing of the floating-point times (about $10^{-14}$ at $t \sim 10^2$). The state's
   flow, of order $|t - t_g|^{1/2}$ in $F$, needs only $h \lesssim (\rho/|b|)^{2/3}$. At the
   umbra's edge the Sun's segment angle $u \to 2\pi$ also leaves $1 - \cos u$ (the
   derivative of `_u_minus_sin`) to cancellation, of absolute size $\varepsilon$ against
   $u$'s distance from $2\pi$ squared. *Gap:* the constant $|a|$ is not bounded a priori;
   the order is what the observation below checks.
4. *Inexact Newton (SE4).* With the residual $R$ exact and a Jacobian $\tilde J$ of
   $\|J^{-1}(\tilde J - J)\| \le \kappa < 1$, Newton's iteration with $\tilde J$ contracts at
   least at the rate $\kappa/(1 - \kappa)$ near a regular root and converges to the same
   root (Ortega & Rheinboldt 1970, 10.1.5; Deuflhard 2004, §2.1): the answer is the
   residual's, its tolerance is the residual's. A matrix integrated to $\rho_J$ has
   $\|\tilde J - J\| \lesssim \rho_J\|J\|$, so $\kappa \lesssim \operatorname{cond}(J)\,\rho_J$ at worst.

*Observation (2026-12-12, the raise's step 2, `benchmarks/full_force_raise.py --resolve`).*
From the J2 extremal of the mean target (tf 108.52) the residual alone propagates at every
point of the continuation (J2 to zero, the forces' weight to one), at 2.3 s; the residual
with the STM at the state's tolerance $10^{-12}$ stops with `STEP_TOO_SMALL` at
$t = 59.0431$ ($s = 0.0625$, on the Earth's umbra guard, entering) and $t = 26.7443$
($s = 0.5$, on its penumbra guard, leaving); at $\rho_J = 10^{-9}$ and $10^{-6}$ both
pass, in fewer evaluations (75,714 and 53,670 against the failed run's 71,258 before it
stopped). Every failed exact attempt of the continuation on 2026-12-05 was this: MINPACK,
handed the failure's stand-in residual, threw $t_f$ to $-179$ or stalled. Plain Newton
at $s = 1$ from the osculating target's J2 extremal contracts at $\Theta = 0.086$ on its
first step and then meets the same failure.

*A remedy not yet built:* past a guard, integrate in $\tau = \sqrt{|t - t_g|}$, where
$d\Phi/d\tau = 2\tau F_z\Phi$ is bounded (SE2): the exact matrix at the state's tolerance.

*Used by:* R105 (`SingleShooting.tangency_jacobians`: an STM integration that stops with
steps below round-off is taken again at $10^{-9}$, then $10^{-7}$; the residual stays exact).
Only on problems with kinks of their own (`OptimalControlProblem.kinks`, the force guards):
a clipped law's corner has a bounded $F_z$, and there SE says nothing. On minimum fuel's J2
raise (no kinks of its own) an unscoped R105 retried 8 matrices where they otherwise fail
3 times, for no gain (226 s against 186 s, one run each); the arm census is unchanged by
construction (the page of 2026-12-12: the same 115 cases, final times to $10^{-13}$).
Then, after R105, the re-solve of step 2 succeeds for minimum time to both targets (623 s
osculating, 842 s mean); minimum fuel to the mean target (93 switches) still fails within
its hour.

### Observation O14: minimum fuel on the orbit census's raise (2026-11-27)

The coplanar raise from 1.1 to 1.3 Earth radii (`orbit_census.py`, family `fuel`), with
the throttle in $[0, 1]$ and $t_f$ fixed at 1.2, 1.5 and 2 times the minimum time, at
0.05, 0.01 and 0.002 g. Measured on node-1, one case at a time, a 300 s cap.

- **The first probe: 2 of 9.** The other seven stopped where the continuation in
  $\varepsilon$ stalled. At the stall the throttle was constant along the whole
  transfer, to every digit at 2001 samples: 0.4065 (0.05 g, 1.5 times), 0.2284
  (0.05 g, 2 times), 0.4933 (0.01 g, 2 times), 0.49987 (0.002 g, 2 times). This is
  Lemma ZC's degenerate branch: the smoothing started at $\varepsilon = 1$, above
  $|a| r = T/(2c)$ (0.0067 at 0.05 g). The two that solved are the ones whose ends
  need more than the constant throttle at the start.
- **Where the smoothing starts.** $\varepsilon_0 = k\,T/c$, the same nine cases, each
  case's time after the exact kernels were built:

  | $\varepsilon_0$ | Solved | Mean of the solved |
  |---|---|---|
  | $1$ (before) | 2 of 9 | |
  | $0.25\,T/c$ | 7 of 9 | 83 s |
  | $0.03\,T/c$ | 9 of 9 | 127 s |
  | $0.25\,T/c$ with R91 | 9 of 9 | 67 s |

  `FIRST_EPS_FRACTION` is 0.06, i.e. $0.03\,T/c$ here.
- **Where the time went.** Below $\varepsilon \approx 10^{-5}$, a continuation step
  takes 10 to 75 s: MINPACK solves of about 60 propagations at 0.2 s each, the
  smoothed throttle steeper at every step. Candidates came only near
  $\varepsilon = 10^{-7}$. On one case (0.01 g, 1.2 times) the ramps still took 12.6% of
  the horizon at $\varepsilon = 3 \times 10^{-8}$, so no candidate was ever read: the
  switching function grazes zero there. Rule R91 reads candidates once the ramps take
  under 30%; Lemma FX makes that safe.
- **The first fuel solve paid for the exact kernels.** They are built on first use,
  and their singular-arc derivation for the throttle took about 8 minutes on node-1,
  inside the first case's cap. The census builds them before timing. The throttle has
  no singular-arc kernels in the end (`SINGULAR_ARCS = [False]`).
- **Three accepted answers missed their target.** The first census of the family (18
  cases) accepted `fuel2`, `fuel7` and `jfuel4` with residuals of $10^{-13}$, but
  replayed they ended 0.2, $4.6 \times 10^{-3}$ and 0.055 from the target. `fuel2`
  replayed spent no propellant. Their residuals evaluated again were the same large
  numbers. The solve converged on propagations with the STM. Without it, on the same
  kernels, from the same point:

  | Case | With the STM | Without it |
  |---|---|---|
  | `fuel2` | switches at 1.715, 2.493, 5.869, 6.601; 546 evaluations | none; 62 evaluations |
  | `fuel7` | 14 switches | 12: the pair at 24.18, 24.81 missing |
  | `jfuel4` | 1.913, 7.307, 7.802, 9.974 | 1.913, 11.06 |

  On a coast the elements barely move, so without the STM's error control the steps grew
  to over 1 time unit, and a whole burn fell inside one step. The switching functions'
  guards were tested only at the steps' ends: the kernels tested inside every step only
  when the problem had path constraints. They now test inside every step when it has
  bang-bang controls too. `exact_solves.verdict` now evaluates an exact answer's residual again
  without the STM, and rejects one that disagrees ("replay disagrees",
  `REPLAY_TOLERANCE`).
- **The census of the family**, with all of the above and R91 (18 cases): 15 of 18,
  every answer within $4.3 \times 10^{-8}$ of its target and spending 2.029 to 2.286% of
  the mass (the Hohmann transfer: 2.028%). The three left were the 0.002 g cases with J2.
  A step below $\varepsilon = 10^{-7}$ took 234 s on one of them. Starting each J2 case
  from its two-body twin's exact answer (`Homotopy.solve(start=)`, a continuation in the
  parameters with the structure held) solves two of them, in 24.5 and 31.2 s: 17 of 18,
  a mean of 70.6 s. Where J2 changes the number of switches the continuation fails, and
  the case goes on from the draws.
- **What is not guaranteed.** Four interior tests per step find a switch pair whose
  burn is longer than a fifth of the step. A shorter one could still be stepped over by
  both propagations. Events on the switching functions' rates would split each step at
  $S$'s extrema, as the path constraints' rates do for $g$; they cost a right-hand side
  at every test.

### RP. A riding arc's flow has an exact parameter derivative — proved (elementary)

- **Setting.** A riding arc of a set of limits, its law $y = (u, \mu, \nu)$ the solution of
  the riding system $r(z, y; p) = 0$: $R u + c + A^T \mu + \nu = 0$ (the controls'
  stationarity), $\mathrm{sign}_l\, (A_l u + b_l) = 0$ (the limits' $g^{(q)}$), and $u_i = \beta_i(p)$ for
  the held controls, with $K = \partial r / \partial y$ regular (the riding's own condition).
  Its flow is $F_b = (f(x, u; p),\ -H_x - (\sum_k \mu_k\, g_k^{(q_k)})_x)$.
- **Statement.** With the held set fixed, $dy/dp = -K^{-1} \partial r / \partial p$, where
  $\partial r / \partial p = ((H_u + L_u)_p;\ \mathrm{sign}_l (g_l^{(q_l)})_p;\ -\beta_p)$ at fixed
  $(z, y)$, $L = \sum_k \mu_k g_k^{(q_k)}$; and $dF_b/dp = \partial F_b / \partial p + \partial F_b / \partial y;
  dy/dp$. Along the arc $\Psi' = (dF_b/dz) \Psi + dF_b/dp$, continuous through held-set changes.
- **Proof.** The implicit function theorem on $r = 0$, as for $dy/dz$ (which the riding
  already solves with the same factors). At a change of held set the flow is
  continuous and the change's time is a root of a guard of $(z, p)$, so the saltation
  $(F^+ - F^-)(\ldots)$ is zero.
- **Consequence.** One more right-hand side of the factored system per parameter. The
  parts are generated: the problem's own $f_p$, $(H_x)_p$, $(H_u)_p$ and the bounds' $\beta_p$
  symbolically, and $(L_x)_p$, $(L_u)_p$ and the rates' $(g^{(q)})_p$ on the limits' tape.
  `boundary_dfdp`, and `propagate_boundary(param_sensitivity=True)` for $\Psi$; on symbolic
  arcs, the closed-form law's $dF_b/dp$. The census arm's kernels build in 55.3 s against
  54.6 s.
- **Used by.** Lemma PM.

### PM. The multi-arc residual has an exact parameter derivative — proved (elementary)

- **Setting.** The event evaluator's residual: free and riding segments between junctions
  at times that are unknowns, entries, exits and touches with their rows and costate
  jumps, nodes, and the boundary kernel's rows; the start $x_0(p)$, $t_0(p)$ and a fixed $t_f(p)$.
- **Statement.** $dR/dp$ is the chain rule through the evaluation with $D_p = dz/dp$ carried
  beside $D = dz/dv$: on each segment $D_p \to \Phi D_p + \Psi$ (Lemmas PS and RP), with the
  segment ends' time directions $t_{0,p}$ and $t_{f,p}$ where the times move; at a jump
  $\lambda^+ = \lambda^- - N_x^T \pi$, $D_{p,\lambda} \mathrel{-}= \sum_r \pi_r (N_{xx,r} D_{p,x} + N_{xp,r})$; each
  row adds its own explicit part (the tangency's $N_p$, a rate's $N_{xp}^T F + N_x F_p$, a
  multiplier's $\mu_p$, $H_p$ on either side, the boundary kernel's $R_{b,p}$).
- **Proof.** The chain rule; the event times are unknowns, so they do not move with $p$ at
  fixed $v$. Every partial is generated: $N_p$, $N_{xp}$, $H_p$ and the symbolic arcs' $\mu_p$
  by SymPy, run-time riding's $\mu_p$ and $H_p = H_p|_u + H_u u_p$ from the riding system's
  $dy/dp$ (Lemma RP).
- **Consequence.** `MultiArcShooting.parameter_jacobian`: the parameters' columns appended
  to the Jacobian, as the start's are (no second evaluator). Where Lemma WS does not apply
  (a bang-bang problem's smoothing weight, a secondary cost of the states) R95's tangent
  is $-J^{-1} R_p\, dq/ds$. Not covered yet: switches and singular arcs (the legacy
  evaluator), held bang-bang controls, riding past an edge.
- **Used by.** R95, R2 and Lemma X's rates where Lemma WS does not apply.

### Observation O22: vgoal 0 and 3 at 70% from their 80% answers (R102, R103) (2026-11-30)

R102 starts the active-set route from a neighbour's answer at the offsets that make this
problem the neighbour's (its limits' values differ by constants), and lowers them to zero
with every rule of the route; R103 offers splits of an order-1 arc to the exact problem
where its answer's only fault is a rising multiplier, and, where the rise is a jump at
one instant, a short gap about it, a hand-over and a start there. On homebox-core:

- **vgoal 0.** From 80% in one leg the route reaches the 70% limits (no route from the
  unconstrained motion does). The exact answer converges (residual 1.4e-11, no
  violation, no control past its bound) with one fault: tau5_max's multiplier jumps up
  by 0.021 at t = 0.56107, where tau1_max enters. R103's gap there converges and takes
  the jump away (2e-12), leaving one of 3.3e-5 on tau1_max's multiplier at the same
  instant: the gap's width went to zero, so tau5_max's exit, tau1_max's entry and
  tau5_max's re-entry coincide.
- **A ladder of rungs** (80, 77.5, 75, 72.5, 70%, each from the last answer): vgoal 0
  solves 77.5, 75 and 72.5% (7.1, 23.6 and 76.9 s) and fails at 70% (R103 448 times);
  vgoal 3 solves 77.5% (95.5 s) and fails at 75%. Plain continuation with the
  structure held fails for both.
- **What it asks for.** The difficulty is one level of the limits, where the answer has
  coincident junctions of two limits: a joint junction (one time, both limits' rows, one
  jump with both multipliers), which neither R39's tie nor a gap represents. R102 and
  R103 stay off.

### Observation O21: deciding junction meetings at first order (R101) does not pay yet (2026-11-29)

R101 lands on a meeting of two junctions (Newton on $[R; t_b - t_a]$ in $(v, s)$, exact),
compares the two orders' exact tangents there, and swaps or ties; a second form ties a
pair (and the group tied to it) when each order's converged solve has put them the other
way; a structure reached a third time stops the settle. On homebox-node-1, the page's
configuration with R101 on, against the same tree with it off:

- 153 of 162 solved against 157, 101 under 5 s against 113, and the 153 solved by both
  take 808.8 s against 774.6 s. Vgoal 0 and vgoal 3 at 70% still fail. Lost: goal 4 and
  vgoal 4 at 70%, vgoal 5 and pvgoal 5 at 70% (2.1 and 2.4 s before). Rest 12 with rate
  and position limits falls from 57.2 to 19.7 s, rest 10 with them and vrest 10 from
  about 28 to 18 s.
- On vgoal 0's first route R101 decides 51 meetings, mostly swaps (the other order's gap
  opens), and ties w5_min's and tau5_max's entries at s = 0.8687 as Observation O19
  found. The stall moves: three entries (w5_min, w4_max, tau5_max) where w5_min's entry
  jumps by 0.1 of T within a step, not a smooth meeting the tangent sees.
- The ties are where it loses. R39's tie drops a junction row (route_family.md, E5′:
  refuted as a junction), the evidence form takes it from Newton's converged attempts
  on hard steps, and ties are keyed by labels, so a limit's second arc can be tied in
  place of its first. A correct joint junction (one time, both limits' rows, one jump
  with both multipliers), ties of named junctions, and the jump itself are what it
  would need. R101 stays off.

### Observation O20: no finite differences left in the solver (2026-11-29)

The last were replaced by exact forms:

- **A rate row's t-derivative** (`junctions.rate_of`): $N_{xt} F + N_x F_t$, with
  $F_t$ generated for free arcs (`dfdt`), symbolic riding arcs and run-time riding (time
  as one more column of the riding system's right-hand sides, as the parameters are). On
  an autonomous problem it is zero, exactly, where the difference was rounding.
- **R93's tangent**: R95's exact one. **Lemma X's rates and R2's width step**: Lemmas WS,
  OF and PM; where none applies they decline instead of differencing.
- **R36's order-2 split** and **R27's gap**: $\dot\mu$ and $\eta$ from the multiplier's generated
  gradient on the riding flow.
- **The anchors' Newton** (`generation.py`): the free law's gradient $du^\star/dz$, and
  $\ddot g$ along the free flow with its gradient, generated where the flow is small; the
  arrival side from $\dot g$ and $\ddot g$ exactly.

What remains numerical is root finding (bisections on a riding edge and on a split's
level) and the integration itself, not derivatives.

On homebox-node-1, with the multi-arc dR/dp (Lemma PM) too: the arm census's 162 cases
have the same 157 solved and every answer the same, 113 under 5 s against 114 (block 1,
5.0 s against 4.8 s), and the 157 take 846.6 s against 830.9 s (1.9% more). The orbit
census is the same in every answer and in time (987.6 s against 987.9 s).

### Observation O19: vgoal 0 at 70% stalls on two junctions of one joint crossing, not at a fold (2026-11-29)

Route 1 of vgoal 0 at 70% on homebox-core, with the page's rules, every accepted solution
probed: J's smallest singular value after row and column scaling, that of the augmented
$[J \mid R_s]$, and the gaps between consecutive junction times with their exact rates
(R95's tangent).

- **No fold.** J's smallest singular value falls steadily along the route, from 3e-4 at
  s = 0.34 to 1.4e-6 at s = 0.87 (the structure grows to 26 junctions), and the
  augmented matrix's falls with it, within a factor of 1.5. At a fold J goes singular
  while $[J \mid R_s]$ stays regular; that happens once, at s = 0.481 (9e-7 against 2e-4),
  just after a touch is born, as at any birth, and the route passes it.
- **Two junctions of joint 5 cross.** The forward route ends where w5_max and tau5_max
  exit 6.5e-5 apart, the gap closing at -0.15 per unit s. The reversed problem ends
  where the entries of w5_min and tau5_max are 8.5e-6 apart, closing at a steady -0.77:
  a crossing at a finite rate, not a tangency. Past it the settle flips between the
  two entry orders, about forty times a second, until the budget runs out; neither
  order settles.
- **What it asks for.** The two limits act through one joint's jerk. Whether the pair
  can be ridden at once, or must hand over at one instant, follows from their rows in
  the controls (Lemma B's rank, symbolically). At the crossing the structure is a
  joint junction of both: one time, both limits' tangency rows, one costate jump with
  both multipliers. R39's tie stands in for it with a gap of 1e-12 T. The structure
  beyond follows from the signs at that junction.

### Observation O18: exact parameter tangents on the orbit ladders do not pay yet (2026-11-29)

R100 (Lemma PS) on twelve orbit cases (raise 0 to 5, jraise 3 and 4, fuel 0 to 3), on
homebox-core with four cores, against the page's configuration.

- Every answer is the same, and the steps fall where the secant needed several: raise 4
  from 4 steps to 3, fuel 1 from 4 to 2 (1.9 s to 0.5 s).
- But the twelve take 16.8 s against 11.6 s. Raise 4 rises from 4.9 to 10.0 s and fuel 3
  from 0.8 to 2.5 s. Each tangent integrates $\Phi$ and $\Psi$ ($2n(2n + N_p)$ components)
  over the whole transfer, up to a hundred revolutions, which costs more than the steps
  it saves. With the tangent taken lazily (only after the last answer fails as a guess,
  and not after the last step) the one-step cases cost nothing more; the first version
  took 18.2 s.
- What would make it pay: the sensitivity along the one direction $dp/ds$ ($2n$
  components, not $2n N_p$), and the solver's last Jacobian at the answer in place of a
  new one. R100 stays off.

### Observation O17: exact forms in place of differences (2026-11-29)

The items of the audit, on homebox-node-1 with the page's configuration, against the
page with R95 (Observation O16).

- **First version: slower.** 154 solved, 108 under 5 s, and the 151 solved by both took
  674.8 s against 600.4 s. On rest 4 (routes in one process, homebox-core) the margins'
  rates took 2.06 s against the sampled margins' 0.05 s: they sampled every segment
  again and evaluated a second Jacobian. The densities took 1.5 s against 0.8 s: 15,000
  kernel calls one sample at a time.
- **The same forms, cheaper.** The peaks are located on the samples the checks take
  (memoized), the Jacobian evaluation is R95's own at that solution, and the densities
  come from one C loop over the samples (`boundary_multiplier_rate_batch`). Rest 4 then
  took 12.3 s against 12.8 s before the exact forms; the margins' rates 0.54 s.
- **The census.** 157 of 162 solved against 154, 114 under 5 s against 117; the 154 solved
  by both take 729.3 s against 693.5 s. Goal 4 and vgoal 4 at 70% and vrest 4 now
  solve, nothing is lost, and every answer is the same but block 7's (6 µs longer).
- **A sampled maximum is not a margin.** Before the peaks were refined, the exact rate
  and a difference of the sampled margins disagreed by up to 26%. The difference was
  wrong: the samples sit at fixed fractions of segments whose ends are event times, so
  a sampled maximum moves with the events by $\dot g$ at the sample. Refined to its time
  (Lemma MR 3), the margin's difference and its exact rate agree to 0.5%.

### Observation O16: exact tangents on the arm census (2026-11-28)

These are R95 to R99, measured on homebox-core with 4 cores. Every arm has R90 on and
runs the page's rules, on the 117 cases of the page's first three sections. Core is
slower than node-1, so the absolute times are above the page's, and only the arms
compare.

- **The tangent is the path's.** From a route's solution, the Euler step $v + d\,t$ was
  checked against the path solved at $d$. On vrest 4's diagonal legs, which move the
  weight and the offsets together, the error relative to the step fell tenfold with $d$:
  $4.8 \times 10^{-3}$, $4.8 \times 10^{-4}$ and $4.8 \times 10^{-5}$ at $d = 10^{-3}$,
  $10^{-4}$ and $10^{-5}$. That is Lemma WS (3) on the arm. On offset-only legs the
  error falls the same way until the solver's tolerance, about $10^{-4}$ of the step,
  stops it. The tangent took 1.3 s of a 43 s route, and 4.8 s of 72 s.
- **The census arms.**

  | arm | solved | under 5 s | both-solved total vs R90 alone |
  |---|---|---|---|
  | R90 alone | 113 | 86 | — |
  | R95 | 111 | 84 | 501 s vs 537 s |
  | R95 + R97 | 110 | 87 | 492 s vs 539 s |
  | R95 + R96 | 113 | 83 | 482 s vs 540 s |
  | R95 + R96 + R97 + R99 | 112 | 82 | 584 s vs 540 s |
  | R99 | 112 | 85 | 595 s vs 589 s |
  | R95 + R96 + R97 with births, first version | 112 | 70 | 694 s vs 540 s |

  The first version took two residuals for the offsets' part and sampled a trajectory
  each step for R97's births. Its losses were on cases as small as goal 4 at 70%, which
  went from 3.7 s to 16.5 s. That is the steps' cost, so the births went behind
  `events_ahead_births`, and the tangent now uses the Jacobian's own residual.
- **What moved.**
  - R95 + R96 solves vrest 4 in the census, in 39.6 s, and pvrest 12, in 20.8 s. R90
    alone fails both at the cap. It loses vgoal 4 at 70% and prest 4, which R90 alone
    solves in 52 s and 53 s, near the cap.
  - R95 alone more than halves several of the slowest cases: rest 4 16.5 → 6.7 s,
    vrest 12 31.4 → 13.8 s, pvrest 5 23.7 → 13.1 s. It loses goal 4 at 70%, whose route 1
    reaches the end of its leg on a branch where tau6's multiplier rises, and the exact
    check rejects it.
  - Single cases move both ways by more than any arm's mean. These are the branches of
    path chaos, as in the earlier A/Bs.
- **The two vgoal cases at 70%** stay unsolved under every arm. Route 1 of vgoal 0
  alone shows the settle's cycle.
  - First two entries, tau4_max and tau5_min, at one instant trade places every round,
    for about 2,000 structure changes. R98 ties such pairs. It fired twice, on
    out:w5_max with out:tau5_max, and on in:tau5_max with in:w5_min.
  - After those ties, w3_max's entry passes back and forth through the tied pair. The
    route rocks between s = 0.882 and 0.892, each step overshooting a birth of
    tau5_max at about t = 0.56 or crossing the entries. Neither R97's landing nor R98's
    tie ends it.
- **R99** (one converged guess ends the step's guesses on an overshoot) is neutral.
- **On the page's machine R95 is a gain, and it is in `rules.CENSUS_RULES`.** On
  homebox-node-1, all 162 cases (eight cores, the page's configuration): 154 solved
  against 155, 117 under 5 s against 114, a mean of 4.503 s against 5.138 s, and the 153
  solved by both take 669.6 s against 755.3 s. node-1's noise is far below core's: three
  runs of the configuration before R95 gave 155, 114 and means of 5.138 to 5.171 s. Lost:
  goal 4 at 70% (as on core) and vgoal 4 at 70%; gained: wall 11.

### Observation O15: the orbit census from its neighbours (2026-11-27)

`Homotopy.solve(start=)` continues an exact answer at other parameters to these, its
structure held, before the costate draws; `orbit_census.py` gives each case its two-body
twin and the case before it on its ladder. Node-1, six cores, a 300 s cap.

| | From the draws (2026-11-26) | From the neighbours |
|---|---|---|
| Minimum time | 31 of 36, mean 51.7 s, 22 under 60 s | 36 of 36, mean 14.7 s, 34 under 60 s |
| Minimum fuel | 17 of 18 (twins only), mean 70.6 s | 17 of 18, mean 51.0 s |

- **Most continuations take one to five steps.** A J2 case from its twin takes one
  (`jraise8`, 92.8 revolutions: 6.7 s against 242 s from the draws). Down a ladder the
  revolutions grow with $1/T$, and a step's Newton starts from the secant through the
  last two answers: without it `incl2` took 13 steps (65 s), with it 4 (17.8 s). `incl4`
  (98 revolutions, from 30) takes 7 steps and 263 s, of which 82 s go to the first,
  failed, full steps.
- **A structure that changes on the way ends the continuation.** Minimum fuel at 0.01 g
  switches 4 times two-body and 3 times with J2: those continuations fail and the cases
  go to the draws.
- **Switches born and dying on the way (2026-11-28).** Two things stopped a fuel
  continuation where its switching changed:
  - **The intermediate steps were held to the end's tolerance.** `fuel1`'s first burn is
    nearly singular ($S$ within $4 \times 10^{-6}$ of zero along it), and a step $10^{-3}$
    of the way to J2 converged to a residual of $2.5 \times 10^{-9}$ and no lower; at
    $10^{-10}$ that counted as a failure, at every step length down to $1/1024$. The steps
    on the way now stop at $10^{-8}$ (`NEIGHBOUR_PATH_TOL`); the last is solved to the
    solve's own tolerance.
  - **The secant misleads across a birth.** From `fuel0` to `fuel1` single solves at 0.53,
    0.54 and 0.55 of the way each converge from the last answer, but the continuation
    stalled at 0.544. With switching functions, a failed predicted step is retried from
    the last answer before the step is halved. On the plane change (no switching) the
    retry cost `incl4` its cap, so it is not made there.

  `fuel1` now comes from `fuel0` (2 switches to 4) in 1.4 s, `jfuel1` from `fuel1` (4 to
  3) in 5.9 s, and the fuel rungs from the rung above (`fuel3` in 0.6 s against 176 s).
  Minimum fuel: 17 of 18 in a mean of 27.0 s (51.0 s before), 13 from a neighbour.
  `fuel7` (14 switches, from 6 or 4) still comes from the draws.
- **A sweep chooses among the neighbours' extremals (`--sweeps 2`).** Each case again
  from all its solved neighbours, either way, keeping the least (`solve(start_least=True,
  start_only=True)`): 7 of 53 changed, `jgto1` by 3.4% (to the least known, 91.13), four
  more by 0.3 to 0.4%, three by under 0.03%. `gto3` stays at 904.7: its 892.2 is reached
  by no continuation from its neighbours. The sweep took up to the cap on `incl3` and
  `incl4`.
- **On the arm the continuation does not carry over** (2026-11-28, node-1, the page's
  configuration, each `@80` and `@70` case seeded from the same motion one limit looser).
  The continuation converges (`goal0@90` to `goal0@80` in one step, a residual of
  $5 \times 10^{-13}$), but the answer is rejected: tightening a torque limit makes it
  active where the looser answer had no arc. 58 "limit violated off its arcs"
  rejections, against none unseeded, 0 cases from a neighbour, 288 s more on the 47
  cases. The arm needs the active-set route started from the neighbour, with offsets
  that make the looser limits its start, not a continuation that holds the structure.
- **The extremum reached depends on the route.** Every answer passes; which extremal it
  is varies. From the draws, `gto1` and `gto2` took 125.7 and 361.0 time units;
  continued, 89.8 and 263.9. With and without the secant, `gto3` reached 904.7 and
  892.2, `jgto1` 94.3 and 91.1, `incl2` 82.83 and 82.59.

### KD. With a diagonal control Hessian, the riding system is an $s \times s$ system — proved (elementary)

- **Setting.** A riding solve (riding.py) for a set of $s$ limits, with the controls in
  $H$ held at bounds and the rest, $F$, free:
  $$R u + A^\top \mu + E_H^\top \nu = f, \qquad A u = g, \qquad E_H u = h,$$
  with $R = \partial^2 H / \partial u^2$. In the arm's cost $1 + \sum_i r_i j_i^2 / 2$,
  $R = \mathrm{diag}(r)$ with every $r_i > 0$.
- **Statement.** With $R$ diagonal and $r_F > 0$, the system has a unique solution
  exactly when $S = A_F R_F^{-1} A_F^\top$ is nonsingular. It is
  $$S \mu = A_F R_F^{-1} f_F + A_H h - g, \quad u_H = h, \quad u_F = R_F^{-1}(f_F - A_F^\top \mu), \quad \nu = f_H - R_H h - A_H^\top \mu.$$
- **Proof.** The held rows give $u_H$. The free rows of the first block give $u_F$ in
  terms of $\mu$, since $R_F$ is diagonal and positive. Putting that into $A u = g$
  gives the system in $\mu$. The held rows of the first block then give $\nu$. Each
  step is forced, so the solution is unique exactly when $S$ is nonsingular. $\square$
- **Cost.** $O(s^2 m + s^3)$ for the factors and $O(s m)$ for each further right-hand
  side, against $O(d^3)$ and $O(d^2)$ for a dense LU of the $d = m + s + |H|$ system
  (7 to 14 for the arm). A riding Jacobian solves it for every column of $z$ (Lemma SP).
- **Used by.** R86, for a single limit ($s = 1$). For $s \ge 2$, forming $S$ squares the
  conditioning of the rows of $A_F$, a loss the dense LU of the whole system avoids.

### Observation O8: the census's position limits are touched, as order 3 predicts (2026-11-22)

- **The cases.** 27 census answers swing a joint past its start-to-goal range: 17
  torque-limited and 10 rate-limited (`benchmarks/position_cases.py`). Each is repeated
  with the overshooting joints capped at the case's `p` of their overshoot.
- **Measured (census page 121):**
  - 24 of the 27 solve, 16 of them under 5 s.
  - Every solved answer touches the limits it was given, as order-3 touch points. For
    example, pgoal 2 at 70% caps joints 3 and 6 and touches `q3_min` and `q6_max`, and
    prest 5 caps joints 2 to 5 and touches all four.
  - None rides a position limit, as Jacobson, Lele & Speyer's result for order 3 with a
    smooth control law says.
  - Prest 4, pvrest 2 and pvrest 10 are not solved: their routes stall in tightening.
- **Consequence.** The route's order-3 handling, touch points only, carries the arm's
  position limits without new rules. The cases that fail, and the slow ones (pvrest 12
  at 47.9 s), are where its touch-point events interact with the torque and rate arcs.
- **Used by.** Nothing yet: a measurement of the census.

### Observation O7: each route alone on every case, and staged starts (2026-11-21)

- **Measured.** Each of R15's seven routes ran alone over all 90 cases (release rules
  with R28, 60 s each), seven processes at once on homebox, as on the page.
  - The best route per case is spread over the portfolio: routes 1 to 7 are best on 19,
    25, 5, 8, 10, 12 and 8 cases. No route solves vgoal 0 at 70%, vgoal 3 at 70% or
    vrest 4.
  - Even each case's best route takes over 5 s on 23 cases at that load.
- **Simulated schedules.** The model converts each route's time to its own speed (a
  factor 0.6 for the run's load) and runs a schedule under O4's speed curve: 1.0 with up
  to two busy cores, then 0.87, 0.74, 0.67, 0.6, 0.56 and 0.51 for three to eight.
  - It reproduces the page: all seven at once gives 60 cases under 5 s and 87 solved
    (page 113: 60 and 87).
  - The best route alone at full speed would give 79 under 5 s. That is the bound for
    any schedule of these routes.
  - Starting four routes and the other three after 6 s (or when one of the four ends)
    gives 68 under 5 s, still 87 solved, and 404 s in total against 434 s. Two at a time
    gives 65, and one at a time 48.
- **Consequence.** The schedule is worth about eight cases under 5 s (R72). The rest
  must come from faster routes.
- **Measured again with R74 and R75 (2026-11-22).**
  - The routes are faster, and the best route alone at full speed would give 82
    cases under 5 s.
  - The model's best first wave is routes 1, 2, 5 and 6, with the rest after 6 s.
  - Census page 119 with it gives the same 76 cases under 5 s and a mean of 3.437 s
    against 3.551 s (page 118). The 87 take 299.0 s against 309.0 s.
  - Cases won by routes 5 to 7 gain: rest 4 takes 11.8 s against 18.0 s, vrest 1
    13.6 s against 20.2 s, and vrest 5 7.9 s against 12.3 s. Vgoal 4 at 70%, won only by
    route 4, takes 40.0 s against 30.1 s.
- **Page-to-page noise.** Page 118's configuration run again (page 120): per-case times
  within 2–3%, the total within 1% (306.1 s against 309.0 s), and the same 76 under
  5 s. Differences of a few percent in total, or of tens of percent in one case, are
  the schedule's, not noise.

### Observation O5: where the path rules act (2026-11-21)

The path-level rules now sit behind one interface (`pipeline.py`): a rule names the hook
it acts at and answers `act(ctx)` from a context of that hook. The route runs each hook's
active rules in order (the first answer wins, or for the predictor, all guesses are
collected). The hook map in `pipeline.py` lists each hook, its rules and the ones still
inline.

| Hook | Rules |
| --- | --- |
| predict | R48 quadratic, secant, last solution |
| step failed: size | R16 located birth, R37 contraction cut, R46 halve |
| step accepted: size | R46 and R37 growth |
| settle start, settle | R25, R30/R38/R39 order, R44 fold, history, violation, dead arc (R18), bounds |
| step failed: split, rescue | R25 split, arcs to the ends, R17 deaths, R2 widths, R39 tie, fold turn |
| exact rejected | R20 collapsed touches, exact splits and births |

- **Behaviour.** The verbose route logs of rest 4, goal 9 at 70% and vgoals 1 and 3 at 80%
  are identical before and after, step for step. Page 105 solves the same 84 cases
  in 690 s against 689 s.
- **Cost.** The path rules act once per step or settle round: a few hundred times a solve.
  The rules that act once per residual evaluation (R7, R10b, R22, R23, R39's ties, R43,
  R55, R60) act thousands of times, so they stay in the shooting code, which is the part
  to compile next.

### Observation O6: where a solve's time goes once the free arcs are closed (2026-11-21)

Measured on one route, warm, with every kernel call timed (vgoal 1 at 80%, 2.1 s; vgoal 3
at 80%, 26.5 s):

| Part | vgoal 1 @80 | vgoal 3 @80 |
| --- | --- | --- |
| Riding with the STM (Jacobians) | 29% | 45% |
| Riding without it (residuals) | 12% | 13% |
| Closed-form chains, other kernels | 28% | 22% |
| Python and NumPy | 31% | 20% |

- **A riding STM evaluation.** About 23 µs against 1.9 µs without the STM. In C
  (the generated code, timed at recorded states): the Lagrangian Hessian
  $\nabla^2(\mu \cdot g^{(q)})$ of the torque limits takes 9.6 µs, the rest of the riding
  Jacobian 5.6 µs, $A\Phi$ (508 of 1296 entries nonzero) about 4 µs, the integrator about
  3 µs.
- **Tried: holding the Hessian over a window.** With the STM out of step control
  (its tolerance changes nothing for the exact Hessian: the steps follow $z$), a
  Hessian held over a window of 0.03 makes the STM calls 1.7 times faster with
  relative STM errors near $10^{-4}$, and $z$ is unchanged. But the routes then lose
  vgoal 1 at 80% (window 0.01) and vgoal 3 at 80% (0.03, and once per call). The
  Jacobian steers more than Newton: the path's tangent, the predictor, the step
  control by $\Theta$ and the location of births all read it. Not adopted.
- **Tried: per-root Hessians** (Lemma SP2 extended to $L_{xx}$). The page was 0.4%
  faster, the build took 52 s instead of 33. The six torques share one recursion,
  so one torque's Hessian costs nearly all of it. Not adopted.
- **Consequence.** The Hessian is exact or absent. What remains is the Python glue,
  and fewer Jacobians.
- **Compiled since (page 107).** With identical solutions (bit for bit, on the cases
  timed): R7's corner test and the regular-junction test in C; first-order tangency for
  residuals (no Hessians); the chains' law held as one compiled object; control bounds
  and boundary-arc samples batched (FNI's stepper from C, the same steps); the checks
  reuse the last residual's arcs, which 91% of their calls hit. Single routes are 10–17%
  faster. The Python left inside evaluations is then 9–14% of a solve: a fully compiled
  evaluator is worth at most that, so the next work is on the number of Jacobians.

### Observation O3: what the direct comparison shows for the unsolved cases

The direct transcription (`auto_optimal_control.direct`) was run at 120 and 240
intervals. It is a comparison only, never a seed. Final times agree to about
1e-4 between the grids, and the total multiplier of each limit agrees to a few
percent.

- **Rest 12** has two base-joint arcs: `tau1_max` on [0.111, 0.410] and
  `tau1_min` on [1.008, 1.482]. Joint 1's own jerk is interior on both. It
  leaves its bound just before each entry and reaches it again just after each
  exit, as Lemma P requires.
- **Rest 1 and rest 11** each have an isolated `tau1_max` contact. Its
  multiplier, 0.0016 and 0.0011, is the same on both grids, so it is an atom of
  the measure: an order-1 touch, or an arc shorter than the grid.
  - At the contact every jerk that moves `tau1` is at a bound **except one**
    (joint 2, in the middle of a switch).
  - So Lemma L's hypothesis (every control with $a_k \ne 0$ saturated after
    the touch) fails. The jump moves the interior control, and the touch rows
    are not singular.
  - R12 was refuted on the drift toy, where the single control is saturated.
    It has not been tried on the arm.
  - Lemma Q settles which it is: with a strictly convex Hamiltonian it is an
    arc. R20 carries it as a touch on the route only, and gives the exact
    problem the arc. Rest 11 and rest 12 solve with it.
- **Rest 4's contact is not settled.** Its multiplier halves from 120 to 240
  intervals.
- **Goal 9 at 80%** has a short `tau6_min` arc, [0.282, 0.287]. Its multiplier
  is stable, and joint 6's jerk switches at its start.
- **Reading the solver's logs.** The route's last structures in a failed solve
  belong to the time-reversed problem (R4). Map them back by $t \to t_f - t$
  before comparing.
