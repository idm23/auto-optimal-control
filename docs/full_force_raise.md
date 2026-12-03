# A raise optimal under J2, flown through the full forces

How much does the force model the solver optimizes with matter? An electric
spacecraft (1 mN/kg, Isp 3000 s; 150 kg, 1.5 m²) raises its circular orbit from
400 to 550 km at 53°, from 0h UTC on 1 June 2026, as a rideshare satellite does
on its way to its slot. The target is the altitude and the inclination; the node is
free (`low_thrust_transfer(free_node=True)`: J2 turns it by about 5° a day, so
holding it would cost far more than the raise).

**Step 1.** AOC solves the transfer under J2, in minimum time and in minimum fuel
with the time fixed at 1.5 times the minimum. Its thrust, as a function of time
(direction in the radial / transverse / normal frame and magnitude), is then flown
open loop by
[analytical-astro-prop](https://github.com/idm23/analytical-astro-prop)'s compiled
propagator, from the same start, under:

- J2 alone: the check. It lands on AOC's answer to under a millimetre.
- The full force models, each checked against Orekit: the EIGEN-6S field to
  30 × 30 turning with the Earth; the Sun and Moon from DE440; NRLMSISE-00 drag
  with CSSI space weather; solar radiation pressure with the Earth's and Moon's
  shadows; and the Schwarzschild, Lense-Thirring and de Sitter terms.
- J2 with each of those alone, to see which moves the answer.

The miss is the orbit's elements averaged over one more revolution, coasting,
against the J2 flight's:

| force set | minimum time: a, e, i | minimum fuel: a, e, i |
|---|---|---|
| all | −159 m, 5.5e-5, −14.7 mdeg | −162 m, −5.2e-5, −21.5 mdeg |
| field 30 × 30 | −57 m, 5.4e-5, −14.6 mdeg | −50 m, −4.9e-5, −21.5 mdeg |
| drag | −103 m, 1.8e-6, −0.01 mdeg | −113 m, −3.8e-6, −0.01 mdeg |
| Sun, Moon | +0.6 m | +0.6 m |
| radiation pressure | 1 cm | 1 cm |
| relativity | 1 mm | 1 mm |

- **The orbit arrives about 160 m low.** Drag takes two thirds of that and the
  field's higher harmonics the rest.
- **The inclination's miss is mostly not a force.** AOC's J2 acts about the GCRF's
  pole, and the Earth's pole of date stands 0.15° from it in 2026 (precession since
  J2000). Flown under J2 about the real pole, the plan misses by 12.8 of the
  14.7 mdeg (18.8 of 21.5 in minimum fuel). Posing the problem in a frame of the
  pole of date removes it.
- **The rest is small:** the Sun and Moon move it by under a metre, radiation
  pressure by a centimetre, relativity by a millimetre.

**Step 2** (to come): AOC solves the transfer with the full forces in its dynamics,
and the two answers (time, propellant, steering) are compared.

The page shows each transfer: the plan around the Earth, and beside it where the
spacecraft flown under all the forces, under drag alone and under the field alone
really is, as its offset from the planned spacecraft, along-track and cross-track
(it runs ahead: a lower orbit is a faster one); then the elements over the transfer,
averaged over the local period, and the misses of every force set. `#fuel` and
`#t=0.7` in the page's address open minimum fuel, or pause at that fraction of the
transfer. It is drawn
from the data in `_static/full_force_raise/data`:

```bash
python benchmarks/full_force_raise.py OUT --export docs/_static/full_force_raise/data
```

It needs analytical-astro-prop with its full force models (its `main` branch; the
release on PyPI has the two-body and zonal models only).

<iframe src="_static/full_force_raise/index.html" title="A raise optimal under J2, flown through the full forces"
        loading="lazy" style="width: 100%; height: 1900px; border: 0;"></iframe>

[Open the page on its own](_static/full_force_raise/index.html).
