# Problem zoo

The arm and orbit censuses are one family of problems each. The zoo asks the other
question: does a problem someone else wrote down solve with no help? Its 22 problems are
those of [OptimalControlProblems.jl](https://github.com/control-toolbox/OptimalControlProblems.jl)
(control-toolbox, MIT), with the catalogue's default parameters, written in SymPy in
`benchmarks/zoo.py` as close to the catalogue's statement as `OptimalControlProblem`
allows. Each case lists what its port had to change, and why.

Every problem gets the same inputs: a box of initial costates, `[-10, 10]` in every
component, and for a free final time the range `[tf / 3, 3 tf]` around the catalogue's own
initial guess of `t_f`. The solver runs with the library's defaults (not the arm census's
rules), with 60 s per solve. The reference is the catalogue's objective: JuMP, the
trapezoidal rule and Ipopt on 200 to 600 steps, so a discretization, which agrees with the
exact optimum to about the square of its step.

```bash
python benchmarks/zoo.py zoo.jsonl --workers 4 --cap 60 [--costates sphere]
```

## First run (2026-12-02, homebox-node-1)

| Outcome | Problems |
|---|---|
| **Solved** (8) | beam, bryson_denham, double_oscillator, electric_vehicle, mountain_car, robot, rocket, vanderpol |
| **No first solve** (5) | cart_pendulum, ducted_fan, insurance, jackson, moonlander: no costate draw solved the smoothed problem |
| **No structure accepted** (1) | robbins (an order-3 limit, touched infinitely often) |
| **Derivation failed** (7) | balanced_field, brachistochrone, space_shuttle, steering (`H` nonlinear in a bounded control: a heading or an angle of attack); chain (two roots of `dH/du = 0`, one spurious); dielectrophoretic_particle, glider (`d2H/du2` has a sign SymPy cannot prove) |
| **Not statable** (1) | bioreactor (bounds on the initial state) |

Every solved objective agrees with the reference to 1.3e-4 or better. Seven are below
it, as an exact optimum should be against a discretized one (the exact Bryson–Denham
cost is 4, the beam's 80/9); double_oscillator is 1.2e-4 above it.

What the failures say:

- **The control law is the largest gap: 7 of 21.** `derive` needs `u*` in closed form: a
  Box control's `H` linear or quadratic, an unconstrained one's `dH/du = 0` solvable with
  a provably positive Hessian. Headings (`sin u`, `cos u`), aerodynamic angles and
  quadratics whose curvature depends on a costate's sign fail. The riding solver already
  minimizes `H` at run time for quadratic `H` with bounds; a law solved at run time
  (Newton on `dH/du = 0` with the bounds held, `du/dz` by the implicit function theorem)
  would cover the rest of the regular cases.
- **Single shooting cannot start some problems, whatever the draw.** On jackson the
  costates grow by about `1e18` over the horizon: a Hamiltonian flow's costates are
  unstable at the rate its states are stable, and with `k2 = 10` over `t_f = 4` the
  shooting Jacobian's condition number is about `1e19`. Multiple shooting in the first
  stage would bound the growth per segment. On ducted_fan, moonlander and cart_pendulum
  the Jacobian is as singular without any growth: the draws saturate the smoothed controls
  over the whole horizon, so the end state does not see the costates.
- **The statement's features.** Static parameters (cart_pendulum's `ddx`, insurance's
  `P`), a cost with `t_f` in its integrand (ducted_fan), algebraic controls (insurance),
  bounds on the initial state (bioreactor) and terminal inequalities (mountain_car) had to
  be rewritten by hand, or could not be.

**Tabled (2026-12-02).** The failures above are set aside for now and will be taken up
at a later date. `tests/test_zoo.py` runs the eight solved problems against the catalogue
(`--runslow`, within 2e-4) and marks the other fourteen xfail, not run, with what stops
each.

## Normalized costates

`--costates sphere` draws `lambda = d / p0` with `(p0, d)` uniform on the unit sphere and
`p0 > 0`: every direction at every scale, after the geometric preconditioning of Caillau,
Cots and Gergaud (the cost multiplier and the costates are one point of a projective
space). Against the box: the same 8 solved, and faster on the ones that continue
(rocket 8.3 to 1.2 s, robot 6.2 to 1.8 s, beam 0.81 to 0.38 s, Bryson–Denham 0.97 to
0.38 s); mountain_car 48.8 to 52.9 s; moonlander now gets past the first solve and stops
at the structure instead. Neither distribution starts jackson, ducted_fan, cart_pendulum
or insurance.

## Conjugate times

`auto_optimal_control.conjugate.conjugate_times` is the second-order check: the Jacobi
fields from the initial Lagrangian subspace, from the STM the shooting integrates, and the
times where their state parts become dependent. On `min int (u^2 - x^2)` it finds the
multiples of pi to 1e-13. It covers single-arc extremals with a fixed final time and no
switches: here electric_vehicle (fixed final state: a strong local minimum), vanderpol and
double_oscillator (free final state: no conjugate time inside, the necessary part). The
free-final-time reduction (`H = const`), switching times and constrained arcs are not
covered yet.
