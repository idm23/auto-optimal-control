# API reference

## Posing a problem

```{eval-rst}
.. automodule:: auto_optimal_control.problem
```

## The necessary conditions

```{eval-rst}
.. automodule:: auto_optimal_control.pontryagin
```

## Compiled kernels

```{eval-rst}
.. automodule:: auto_optimal_control.build
```

The functions of the compiled module itself (`propagate`, `trajectory`,
`propagate_batch`, `jacobian`, `switching`, `stm_jump` and the rest) are
reached as attributes of {class}`~auto_optimal_control.build.Kernels`, and
each carries its own docstring: use `help(kernels.propagate)`.

## Shooting

```{eval-rst}
.. automodule:: auto_optimal_control.shooting
```

## Solving from a costate distribution

```{eval-rst}
.. automodule:: auto_optimal_control.homotopy
```

Its switches and tolerances are a `Homotopy`'s `settings`:

```{eval-rst}
.. automodule:: auto_optimal_control.route.settings
```

## Generating extremals

```{eval-rst}
.. automodule:: auto_optimal_control.generation
```

## An embedding of extremals

```{eval-rst}
.. automodule:: auto_optimal_control.embedding
```

```{eval-rst}
.. automodule:: auto_optimal_control.polishing
```

## NumPy evaluation

```{eval-rst}
.. automodule:: auto_optimal_control.numeric
```

## Code generation

```{eval-rst}
.. automodule:: auto_optimal_control.codegen
```

## Examples

```{eval-rst}
.. automodule:: auto_optimal_control.examples
```

## Robot arms

```{eval-rst}
.. automodule:: auto_optimal_control.robot
```

## Orbit transfers

```{eval-rst}
.. automodule:: auto_optimal_control.orbits
```

```{eval-rst}
.. automodule:: auto_optimal_control.averaged
```

## Problems without a unique solution

```{eval-rst}
.. automodule:: auto_optimal_control.policy
```

## Conjugate times

```{eval-rst}
.. automodule:: auto_optimal_control.conjugate
```

## The rules of the search

```{eval-rst}
.. automodule:: auto_optimal_control.route.rules
```
