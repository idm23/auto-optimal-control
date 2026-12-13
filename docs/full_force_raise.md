# A raise optimal under J2, flown through the full forces

How much does the force model the solver optimizes with matter? An electric
spacecraft (1 mN/kg, Isp 3000 s; 150 kg, 1.5 m²) raises its circular orbit from
400 to 550 km at 53°, from 0h UTC on 1 June 2026, as a rideshare satellite does
on its way to its slot. The target is the altitude and the inclination; the node is
free (`low_thrust_transfer(free_node=True)`: J2 turns it by about 5° a day, so
holding it would cost far more than the raise).

**Step 1.** AOC solves the transfer under J2, in minimum time and in minimum fuel
with the time fixed at 1.5 times the minimum. The problem is posed in the Earth's
equator at the epoch, so the 53° are to the real equator and AOC's J2 acts about the
Earth's real pole. Its thrust, as a function of time
(direction in the radial / transverse / normal frame and magnitude), is then flown
open loop by
[analytical-astro-prop](https://github.com/idm23/analytical-astro-prop)'s compiled
propagator, from the same start, under:

- J2 alone, in the problem's frame: the check. It lands on AOC's answer to under a
  millimetre. (EIGEN-6S's J2 term about the Earth's moving pole, in the GCRF, lands
  within 6 mm and 0.014 mdeg of it; it is the J2 under each force below.)
- The full force models, each checked against Orekit: the EIGEN-6S field to
  30 × 30 turning with the Earth; the Sun and Moon from DE440; NRLMSISE-00 drag
  with CSSI space weather; solar radiation pressure with the Earth's and Moon's
  shadows; and the Schwarzschild, Lense-Thirring and de Sitter terms.
- J2 with each of those alone, to see which moves the answer.

The miss is the orbit's elements averaged over one more revolution, coasting,
against the J2 flight's:

| force set | minimum time: a, e, i | minimum fuel: a, e, i |
|---|---|---|
| all | −160 m, 5.5e-5, −1.85 mdeg | −163 m, −5.0e-5, −2.74 mdeg |
| field 30 × 30 | −57 m, 5.4e-5, −1.79 mdeg | −50 m, −4.7e-5, −2.68 mdeg |
| drag | −103 m, 1.8e-6, 0.00 mdeg | −113 m, −3.8e-6, 0.00 mdeg |
| Sun, Moon | +0.6 m, −0.05 mdeg | +0.6 m, −0.04 mdeg |
| radiation pressure | 1 cm | 1 cm |
| relativity | 5 mm | 5 mm |
| *J2 about the GCRF's pole* | *+0.4 m, +12.8 mdeg* | *+0.4 m, +18.8 mdeg* |

- **The orbit arrives about 160 m low.** Drag takes two thirds of that and the
  field's higher harmonics the rest.
- **The plane turns by 2 to 3 mdeg,** the field's higher harmonics.
- **The frame matters more than any force but drag.** Posed in the GCRF (`--frame
  gcrf`), AOC's J2 acts about its z axis, 0.15° from the Earth's pole in 2026
  (precession since J2000): that plan, flown under the real J2, misses by 12.8 mdeg
  more in minimum time and 18.8 in minimum fuel (the last row: the same plan, the
  other way about).
- **The rest is small:** the Sun and Moon move it by under a metre, radiation
  pressure by a centimetre, relativity by millimetres.

**Step 2.** AOC solves the transfer again with every one of those forces in its own
dynamics (`low_thrust_transfer(perturbation=...)` with
`orbit_forces.perturbation`): the forces' compiled graph, differentiated exactly
(the field to its third derivatives), their per-day data as functions of the time,
and their jumps and kinks as the problem's `kinks`. It continues from the J2
answer, `J_2` to zero while the forces' weight goes to one, in one step. Both plans
are then flown through the same forces:

| | minimum time | minimum fuel |
|---|---|---|
| J2 plan, flown: arrival against the target | −76 m, −0.41 mdeg | −249 m, −2.89 mdeg |
| re-solved plan, flown | 0.04 mm | 0.45 mm |
| transfer time | 3.4 s shorter | fixed |
| propellant | the same | 0.17% more |
| throttle switches | none | 3 (the J2 plan: 5) |
| steering against the J2 plan, largest / rms | 0.86° / 0.37° | 0.56° / 0.35° |
| AOC's re-solve, from the J2 answer | 410 s | 461 s |

- **The optimum barely moves; the arrival does.** With the forces in its dynamics
  AOC lands on the target to millimetres, against tens to hundreds of metres for
  the J2 plan, for seconds of transfer time and under a degree of steering.
- **In minimum fuel the structure changes:** the J2 plan's 2.4-minute coast at
  22.8 h is gone, and the other switches move by up to an hour.
- **The arrival is osculating.** AOC targets the elements at the final instant; under
  the 30 × 30 field these differ from the revolution-averaged ones by tens of metres
  at a given point, so the re-solved orbits' mean semi-major axes differ from the
  J2 plans' under J2 by −22 m (minimum time) and +56 m (minimum fuel). Targeting mean
  elements is the next refinement.
- **Through the average, and to a mean target (2026-12-12).** With `--averaged 8`
  minimum time's J2 answer comes from the averaged problem (`through_average`). Until
  rule R105 the re-solve failed from it, for the osculating target (tf 0.9752 d, a
  faster extremal that rides J2's short-period swing) and for the mean one
  (`--target mean`, tf 1.0134 d): past the Earth's shadow edges the state transition
  matrix cannot be integrated to 1e-12 (Lemma SE in `notes/lemma_register.md`). R105
  takes it at 1e-9, and both re-solve exactly, in 623 s and 842 s; flown through the
  forces, the osculating plan arrives within 0.04 mm and the mean plan's mean semi-major
  axis is 29 m short of 550 km (the J2 plan's: 143 m). Minimum fuel to the mean target
  (93 throttle switches, against 5 to the osculating one) still does not re-solve within
  the hour.
- **Drag and radiation pressure divide by the mass as it burns**, in AOC (its mass
  state) and in the flights; at a fixed 150 kg the J2 plans' arrivals would be 8 cm
  (minimum time) and 15 cm (minimum fuel) higher.

The page shows each transfer: the plan around the Earth, and beside it where the
spacecraft flown under all the forces, under drag alone and under the field alone
really is, as its offset from the planned spacecraft, along-track and cross-track
(it runs ahead: a lower orbit is a faster one); then the elements over the transfer,
averaged over the local period, and the misses of every force set. `#fuel` and
`#t=0.7` in the page's address open minimum fuel, or pause at that fraction of the
transfer. It is drawn
from the data in `_static/full_force_raise/data`:

```bash
python benchmarks/full_force_raise.py OUT --resolve --export docs/_static/full_force_raise/data
```

It needs analytical-astro-prop 0.2.0 or later (its full force models) and their
data (`python -m analytical_astro_prop.data fetch`, about 40 MB).

<iframe src="_static/full_force_raise/index.html" title="A raise optimal under J2, flown through the full forces"
        loading="lazy" style="width: 100%; height: 2200px; border: 0;"></iframe>

[Open the page on its own](_static/full_force_raise/index.html).
