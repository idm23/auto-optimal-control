"""The residual of a structure of arcs and touch points that may overlap, and its Jacobian."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import EdgeReachedError, Segment, SegmentStart, ShootingError

if TYPE_CHECKING:
    from auto_optimal_control.arcs.multi_arc import MultiArcShooting
    from auto_optimal_control.kernels.kernel_types import ArcPropagation


class EventEvaluation:
    """One evaluation of the residual, walking the structure's events in time order.

    Between consecutive events the active limits are fixed and the
    segment follows their kernels (free, one limit, or a set ridden at
    once). Entering a limit adds its tangency conditions, the costate
    jump ``-dN/dx^T pi`` and ``H`` continuity; leaving one adds ``H``
    continuity; a touch point adds ``g = g' = 0`` and its jump.

    Parameters
    ----------
    shoot : MultiArcShooting
        The structure and its settings.
    v : ndarray
        The unknowns.
    jac : bool
        Whether to carry ``dz/dv`` and return the Jacobian.
    record : bool
        Whether the propagations keep their dense output.
    """

    def __init__(self, shoot: "MultiArcShooting", v: NDArray[np.float64], jac: bool, record: bool) -> None:
        self.shoot, self.v, self.jac, self.record = shoot, v, jac, record
        k, p = shoot.kernels, shoot.params
        # With param_columns (and the Jacobian) the parameters' columns come last: dz/dp
        # is carried with dz/dv, each row adds its own dR/dp, and the start, t0 and a fixed
        # tf move with the parameters as their symbolic expressions say.
        self.with_p = with_p = bool(jac and shoot.param_columns)
        self.po = po = shoot.n_unknowns + len(shoot.start_columns)
        self.n = n = k.N_STATES
        self.n_vec = n_vec = po + (k.N_PARAMS if with_p else 0)
        shoot._param_offset = po if with_p else None
        x0, lam0, self.nu, self.tf = shoot.unpack(v)
        self.z0 = np.concatenate([x0, lam0])
        m = shoot.n_free
        d0 = np.zeros((2 * n, n_vec))
        d0[shoot.free_states, np.arange(m)] = 1.0
        d0[n + np.arange(n), m + np.arange(n)] = 1.0
        # The fixed start states differentiated too (columns after the unknowns).
        d0[list(shoot.start_columns), shoot.n_unknowns + np.arange(len(shoot.start_columns))] = 1.0
        # (no parameters' columns: their gradients are empty)
        dx0p, self.t0p, self.tfp = (
            k.start_gradients(p) if with_p else (np.zeros((n, 0)), np.zeros(0), np.zeros(0)))
        if with_p:
            fixed = np.setdiff1d(np.arange(n), shoot.free_states)
            if not shoot._x0_given:           # a given start does not move with them
                d0[fixed, po:] = dx0p[fixed]
        self.d0 = d0
        dt0 = np.zeros(n_vec)
        if with_p:
            dt0[po:] = self.t0p
        #: The rows after the boundary kernel's, and their gradients (None without the Jacobian).
        self.rows: list[float] = []
        self.grads: list[NDArray[np.float64] | None] = []
        self.segments: list[Segment] = []
        #: ``(index in rows, c)``: the rows holding ``g_c`` (Lemma OF).
        self.limit_rows: list[tuple[int, int]] = []
        #: Per segment, ``dz/dv`` at its start and ``dt/dv`` of its ends.
        self.starts: list[SegmentStart] = []
        # Where the walk is: the state and its derivative, the time and its gradient.
        self.z, self.d, self.t, self.dt = self.z0, d0, shoot.t0, dt0
        self.flags = dict(shoot.frozen)
        self.active = {shoot.arcs[i][1] for i in shoot._started}
        self.node_index = 0
        # A tie replaces an event's H continuity or rate row, never its multiplier row:
        # that one is the control's continuity at the junction (Lemma J), which a
        # hand-over keeps. When the earlier event's row is a multiplier row, the tie
        # moves to the later event; when both are, the two are not one junction.
        self.tie_pending: int | None = None

    def run(self) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, list[Segment]]:
        """Walk the events and assemble the residual.

        Returns
        -------
        tuple
            The residual, the Jacobian (None without it) and the segments propagated.
        """
        self.shoot.tie_rows = []
        for j_ev, (ev, i) in enumerate(self.shoot.events):
            self.reach(j_ev)
            if ev == "out":
                self.leave(j_ev)
            else:
                self.arrive(j_ev, i)
        return self.finish()

    # -- gradients -------------------------------------------------------------

    def pcol(self, vp: NDArray[np.float64]) -> NDArray[np.float64]:
        """A row's explicit parameter part, as a full gradient row.

        Parameters
        ----------
        vp : ndarray
            The row's derivatives in the parameters.

        Returns
        -------
        ndarray
            The gradient row, zero in every other column.
        """
        e = np.zeros(self.n_vec)
        if self.with_p:
            e[self.po:] = vp
        return e

    def unit(self, j: int) -> NDArray[np.float64]:
        """The gradient of the unknown ``v[j]`` itself.

        Parameters
        ----------
        j : int
            The unknown's index.

        Returns
        -------
        ndarray
            The ``j``-th unit row.
        """
        e = np.zeros(self.n_vec)
        e[j] = 1.0
        return e

    # -- the walk --------------------------------------------------------------

    def event_time(self, j: int) -> tuple[float, NDArray[np.float64]]:
        """When an event happens.

        Parameters
        ----------
        j : int
            Its index in the structure's events.

        Returns
        -------
        tuple
            The time and its gradient.
        """
        ev, i = self.shoot.events[j]
        sl = self.shoot._arc_slices[i]
        at = (0 if i in self.shoot._started else 1) if ev == "out" else 0
        return float(self.v[sl][at]), self.unit(sl.start + at)

    def propagate(
        self, seg: str | None, aid: int | None, t_end: float, d_end: NDArray[np.float64],
    ) -> "ArcPropagation":
        """One segment from where the walk is to ``t_end``; the walk's state stays at its start.

        Parameters
        ----------
        seg : str or None
            ``"boundary"``, or None for a free segment.
        aid : int or None
            The kernel of the limits ridden, None for a free segment.
        t_end : float
            The segment's end.
        d_end : ndarray
            The end's gradient.

        Returns
        -------
        ArcPropagation
            The segment's propagation; ``d`` holds ``dz/dv`` at its end.
        """
        d_in = self.d
        r, self.d = self.shoot._segment(seg, aid, self.t, self.dt, self.z, self.d, t_end, d_end,
                                        self.jac, self.record, self.flags)
        self.segments.append((seg, aid, self.t, t_end, self.z, dict(self.flags) if aid is None else None, r))
        self.starts.append((d_in, self.dt, d_end))
        return r

    def stretch(self, t_end: float, d_end: NDArray[np.float64]) -> None:
        """Move the walk to ``t_end`` under the active limits, through the stretch's nodes.

        Parameters
        ----------
        t_end : float
            The stretch's end.
        d_end : ndarray
            The end's gradient.
        """
        shoot, n, jac = self.shoot, self.n, self.jac
        aid = shoot._arc_id(self.active)
        seg = None if aid is None else "boundary"
        ta, dta = self.t, self.dt
        for j in range(1, shoot.nodes):
            frac = j / shoot.nodes
            t_j, d_j = ta + frac * (t_end - ta), (1 - frac) * dta + frac * d_end
            r = self.propagate(seg, aid, t_j, d_j)
            start = shoot.n_arcs_end + 2 * n * self.node_index
            self.node_index += 1
            if shoot._filling is not None:
                shoot._filling.append(r.z.copy())
                self.z = r.z
            else:
                z_next = self.v[start:start + 2 * n]
                self.rows.extend(r.z - z_next)
                if jac:
                    g_mat = self.d.copy()
                    g_mat[np.arange(2 * n), start + np.arange(2 * n)] -= 1.0
                    self.grads.extend(g_mat)
                    self.d = np.zeros((2 * n, self.n_vec))
                    self.d[np.arange(2 * n), start + np.arange(2 * n)] = 1.0
                else:
                    self.grads.extend([None] * (2 * n))
                self.z = z_next.copy()
            self.t, self.dt = t_j, d_j
        self.z = self.propagate(seg, aid, t_end, d_end).z
        self.t, self.dt = t_end, d_end

    def reach(self, j_ev: int) -> None:
        """Move the walk to an event, along the free law past a riding's edge if it must.

        Riding past the edge of the holdable set (Lemma I) has no control. Up
        to an exit there, R7's row is -margin under the corner control; past
        it the motion continues on that control's free law (rule R9), so the
        residual is defined on both sides and crosses zero at the edge.

        Parameters
        ----------
        j_ev : int
            The event's index.

        Raises
        ------
        ShootingError
            If the segment cannot be propagated and rule R9 does not apply.
        """
        shoot = self.shoot
        ev, i = shoot.events[j_ev]
        kind, c, q = shoot.arcs[i]
        t_ev, d_ev = self.event_time(j_ev)
        before = self.z, self.d, self.t, self.dt
        try:
            self.stretch(t_ev, d_ev)
        except (ShootingError, EdgeReachedError):
            if not (shoot.past_edge and ev == "out" and kind == "boundary" and q == 1
                    and self.active == {c} and shoot.nodes == 1):
                raise
            if self.with_p:
                raise ShootingError("no parameter Jacobian past a riding edge", "other") from None
            self.z, self.d, self.t, self.dt = before
            t_e = shoot._riding_edge(c, self.t, self.z, t_ev)
            if t_e is None:
                raise
            zero = np.zeros(self.n_vec)
            self.z = self.propagate("boundary", c, t_e, zero).z
            self.t, self.dt = t_e, zero
            self.z = self.propagate(None, None, t_ev, d_ev).z
            self.t, self.dt = t_ev, d_ev

    # -- the rows of the junctions -----------------------------------------------

    def tie_row(self, j: int, back: bool) -> None:
        """Rule R39: event ``j`` and the next are one junction, a hair apart.

        Parameters
        ----------
        j : int
            The event's index.
        back : bool
            Tie it to the event before instead.
        """
        shoot = self.shoot
        t_ev, d_ev = self.t, self.dt
        # tie_gap (tf - t0): t0 and a fixed tf move with the parameters.
        tie_p = (self.pcol(-shoot.tie_gap * ((0.0 if shoot.kernels.FREE_FINAL_TIME else self.tfp) - self.t0p))
                 if self.with_p else 0.0)
        gap = shoot.tie_gap * (self.tf - shoot.t0)
        if back:
            t_prev, d_prev = self.event_time(j - 1)
            self.rows.append(t_ev - t_prev - gap)
            self.grads.append(d_ev - d_prev + tie_p if self.jac else None)
        else:
            t_next, d_next = self.event_time(j + 1)
            self.rows.append(t_next - t_ev - gap)
            self.grads.append(d_next - d_ev + tie_p if self.jac else None)

    def tied(self, j_ev: int, side: str, rate_here: bool, mult_here: bool) -> bool:
        """Add the tie's row where the event is tied (rule R39), and say whether it was.

        Parameters
        ----------
        j_ev : int
            The event's index.
        side : str
            ``"in"`` or ``"out"``, for the log of tie rows.
        rate_here, mult_here : bool
            Whether the event's own row is a rate row or a multiplier row.

        Returns
        -------
        bool
            True if the tie took the place of the event's row.
        """
        tied_here = j_ev in self.shoot.tied and j_ev + 1 < len(self.shoot.events)
        tied_back = self.tie_pending == j_ev - 1 and j_ev >= 1
        if (tied_here or tied_back) and mult_here:
            self.tie_pending = j_ev if tied_here else None
            return False
        if not (tied_here or tied_back):
            return False
        self.tie_row(j_ev, back=tied_back)
        self.shoot.tie_rows.append((side, "rate" if rate_here else "H"))
        return True

    def rate_row(self, c: int, side: int | None) -> None:
        """Add ``dg/dt = 0`` of a limit under the control of one side of the junction.

        Parameters
        ----------
        c : int
            The limit.
        side : int or None
            The kernel of the limits ridden on that side (None: free).
        """
        t, z, flags = self.t, self.z, self.flags
        val, gt, gz = self.shoot._rate_of(c, side, t, z, flags, grad=self.jac)
        self.rows.append(val)
        self.grads.append(gt * self.dt + gz @ self.d
                          + (self.pcol(self.shoot._rate_p(c, side, t, z, flags)) if self.with_p else 0.0)
                          if self.jac else None)

    def leave(self, j_ev: int) -> None:
        """Add an exit's row, and drop its limit from the active ones.

        Parameters
        ----------
        j_ev : int
            The event's index.
        """
        shoot, t, z, jac = self.shoot, self.t, self.z, self.jac
        kind, c, q = shoot.arcs[shoot.events[j_ev][1]]
        aid, after = shoot._arc_id(self.active), shoot._arc_id(self.active - {c})
        rate_here = shoot._rate_row_here(kind, q, aid, c, t, z)
        mult_here = not rate_here and (shoot._regular_junction(kind, q, after, t, z)
                                       or shoot._multiplier_row_here(kind, q))
        if self.tied(j_ev, "out", rate_here, mult_here):
            pass
        elif rate_here:
            # The departure is tangential: under the control that follows the
            # exit, dg/dt = 0 (Lemma J). At the edge of the holdable set, with
            # the riding control at the box's corner, it holds with mu_c > 0,
            # where mu_c = 0 cannot (Lemma K).
            self.rate_row(c, after)
        elif mult_here:
            # mu_c vanishes at the exit of an order-1 limit: when H is regular,
            # and, under C2, at every exit off the corner, where a control that
            # moves dg/dt is interior on the arc and continuity of the control
            # forces mu_c a_k = 0 (Lemma J). A simple root, where H continuity
            # has a double one.
            assert aid is not None, "an exit leaves an arc"
            val, mt, mz = shoot._multiplier_of(aid, c, t, z, grad=jac)
            self.rows.append(val)
            self.grads.append(mt * self.dt + mz @ self.d
                              + (self.pcol(shoot._multiplier_p(aid, c, t, z)) if self.with_p else 0.0)
                              if jac else None)
        else:
            self.hamiltonian_row(aid, after, z, self.d)
        self.active.discard(c)

    def hamiltonian_row(
        self, before: int | None, after: int | None, zp: NDArray[np.float64], dp: NDArray[np.float64],
    ) -> None:
        """Add ``H(before, z-) = H(after, z+)``.

        Parameters
        ----------
        before, after : int or None
            The kernels of the limits ridden on each side (None: free).
        zp : ndarray
            The state and costates after the junction.
        dp : ndarray
            Their derivative.
        """
        shoot, t, z, flags, jac = self.shoot, self.t, self.z, self.flags, self.jac
        h1, h1t, h1z = shoot._set_hamiltonian(before, t, z, flags, grad=jac)
        h2, h2t, h2z = shoot._set_hamiltonian(after, t, zp, flags, grad=jac)
        self.rows.append(h1 - h2)
        if not jac:
            self.grads.append(None)
            return
        at_time = (h1t - h2t) * self.dt
        # Without a jump the two sides share the state, and their difference is taken first.
        row = at_time + (h1z - h2z) @ self.d if dp is self.d else at_time + h1z @ self.d - h2z @ dp
        if self.with_p:
            row = row + self.pcol(shoot._hamiltonian_p(before, t, z, flags) - shoot._hamiltonian_p(after, t, zp, flags))
        self.grads.append(row)

    def arrive(self, j_ev: int, i: int) -> None:
        """Add the rows of an entry or a touch, and take its jump of the costates.

        Parameters
        ----------
        j_ev : int
            The event's index.
        i : int
            Its arc's index.
        """
        shoot, t, z, d, d_ev, n, jac = self.shoot, self.t, self.z, self.d, self.dt, self.n, self.jac
        k, p = shoot.kernels, shoot.params
        kind, c, q = shoot.arcs[i]
        sl = shoot._arc_slices[i]
        w = self.v[sl]
        n_v = k.tangency(c, t, z, p)
        n_xx = n_xt = None
        if jac:
            n_t, n_x, n_xx, n_xt = k.tangency_gradient(c, t, z, p)
        else:
            n_t, n_x = k.tangency_first(c, t, z, p)
        n_p, n_xp = (k.tangency_pgradient(c, t, z, p) if self.with_p
                     else (np.zeros((len(n_v), 0)), np.zeros((len(n_v), n, 0))))
        for r in range(1 if kind == "touch" and q == 1 else 2 if kind == "touch" else q):
            if r == 0:
                self.limit_rows.append((len(self.rows), c))
            self.rows.append(n_v[r])
            self.grads.append(n_t[r] * d_ev + n_x[r] @ d[:n] + (self.pcol(n_p[r]) if self.with_p else 0.0)
                              if jac else None)
        if kind == "touch" and q == 1:
            # An order-1 touch (Lemma L): at the edge, with the control at the corner on
            # both sides, the one-sided rates are both -margin, so dg/dt = 0 under the
            # arriving control.
            self.rate_row(c, shoot._arc_id(self.active))
        used = slice(0, 1) if kind == "touch" else slice(0, q)
        mult = w[1:2] if kind == "touch" else w[len(w) - q:]
        mult_cols = [sl.start + 1] if kind == "touch" else list(range(sl.stop - q, sl.stop))
        zp = z.copy()
        zp[n:] -= n_x[used].T @ mult
        dp = d
        if jac:
            assert n_xx is not None and n_xt is not None
            dp = d.copy()
            for r, mu in enumerate(mult):
                dp[n:] -= mu * (n_xx[r] @ d[:n] + np.outer(n_xt[r], d_ev))
                if self.with_p:
                    dp[n:, self.po:] -= mu * n_xp[r]
            dp[n:, mult_cols] -= n_x[used].T
        if kind == "boundary":
            self.entry_row(j_ev, zp, dp, float(mult[q - 1]), mult_cols[q - 1])
            self.active.add(c)
        self.z = zp
        if jac:
            self.d = dp

    def entry_row(
        self, j_ev: int, zp: NDArray[np.float64], dp: NDArray[np.float64], pi: float, pi_col: int,
    ) -> None:
        """Add the row that places an entry: a rate, a multiplier or ``H`` continuity.

        Parameters
        ----------
        j_ev : int
            The event's index.
        zp : ndarray
            The state and costates after the entry's jump.
        dp : ndarray
            Their derivative.
        pi : float
            The entry's last jump multiplier.
        pi_col : int
            Its index among the unknowns.
        """
        shoot, t, z, jac = self.shoot, self.t, self.z, self.jac
        kind, c, q = shoot.arcs[shoot.events[j_ev][1]]
        aid, after = shoot._arc_id(self.active), shoot._arc_id(self.active | {c})
        rate_here = (shoot._rate_row_here(kind, q, after, c, t, zp)
                     or shoot._regular_junction(kind, q, aid, t, z))
        mult_here = not rate_here and shoot._multiplier_row_here(kind, q)
        if self.tied(j_ev, "in", rate_here, mult_here):
            pass
        elif rate_here:
            # The arrival is tangential: g peaks there along the arc
            # before, so dg/dt = 0 (a simple root in t_in, where g = 0
            # alone has a double one).
            self.rate_row(c, aid)
        elif mult_here:
            # Off the corner, under C2, the entry carries mu_c(t_in+) = pi: a
            # control that moves dg/dt is interior on the arc, and continuity of
            # the control at the junction forces (mu_c - pi) a_k = 0 (Lemma J).
            # Order 1: pi; order 2 (R43, Lemma H2): pi_2, the second coefficient.
            assert after is not None, "an entry starts an arc"
            val, mt, mz = shoot._multiplier_of(after, c, t, zp, grad=jac)
            self.rows.append(val - pi)
            if jac:
                g = mt * self.dt + mz @ dp
                if self.with_p:
                    g = g + self.pcol(shoot._multiplier_p(after, c, t, zp))
                g[pi_col] -= 1.0
                self.grads.append(g)
            else:
                self.grads.append(None)
        else:
            # H continuous at the entry: H(before, z-) = H(after, z+).
            self.hamiltonian_row(aid, after, zp, dp)

    # -- the end ---------------------------------------------------------------

    def finish(self) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, list[Segment]]:
        """The last segment (free, or the limits still ridden at ``t_f``) and the assembly.

        Returns
        -------
        tuple
            The residual, the Jacobian (None without it) and the segments propagated.
        """
        shoot, n, jac, n_vec, flags, tf = self.shoot, self.n, self.jac, self.n_vec, self.flags, self.tf
        k, p, m, z0, nu = shoot.kernels, shoot.params, shoot.n_free, self.z0, self.nu
        d_tf = self.unit(m + n + k.N_MULTIPLIERS) if k.FREE_FINAL_TIME else np.zeros(n_vec)
        if self.with_p and not k.FREE_FINAL_TIME:
            d_tf[self.po:] = self.tfp                # a fixed final time that the parameters move
        aid = shoot._arc_id(self.active)
        self.stretch(tf, d_tf)
        zf, d = self.z, self.d
        base_rows = k.residual(z0, zf, nu, tf, p)[shoot._rows]
        fix = None
        if aid is not None and k.FREE_FINAL_TIME:
            # H(t_f) is the last residual row, written at the free law: on an arc
            # it is H at the riding control.
            h_f, hft, hfz = shoot._set_hamiltonian(None, tf, zf, flags, grad=jac)
            hb, hbt, hbz = shoot._set_hamiltonian(aid, tf, zf, flags, grad=jac)
            base_rows[-1] += hb - h_f
            fix = (hbt - hft, hbz - hfz) if jac else None
        res = np.concatenate([base_rows, self.rows])
        shoot.limit_rows = [(len(base_rows) + i, c) for i, c in self.limit_rows]
        #: Per segment of the last evaluation, ``(dz/dv at its start, dt/dv of its start,
        #: dt/dv of its end)`` (``dz/dv`` is None without the Jacobian): an integration
        #: from there to any time inside it gives ``dz/dv`` at that time.
        shoot.segment_starts = self.starts
        if not jac:
            if not self.record and shoot._filling is None:
                # The checks sample the extremal at the iterate Newton stopped at, whose
                # residual was the last evaluated: they reuse its segments.
                shoot._last_segments = (shoot.memo_key(self.v), self.segments)
            return res, None, self.segments
        jb = k.residual_jacobian(z0, zf, nu, tf, p)
        jbase = jb.z0[shoot._rows] @ self.d0 + jb.zf[shoot._rows] @ d
        if k.N_MULTIPLIERS:
            jbase[:, m + n:m + n + k.N_MULTIPLIERS] += jb.nu[shoot._rows]
        if k.FREE_FINAL_TIME:
            jbase += np.outer(jb.tf[shoot._rows], d_tf)
        if fix is not None:
            jbase[-1] += fix[0] * d_tf + fix[1] @ d
        if self.with_p:
            # The boundary kernel's own dR/dp; its z0 and zf parts are in D0 and D.
            jbase[:, self.po:] += jb.p[shoot._rows]
            if fix is not None:
                jbase[-1] += self.pcol(shoot._hamiltonian_p(aid, tf, zf, flags)
                                       - shoot._hamiltonian_p(None, tf, zf, flags))
        grads = [g[None, :] for g in self.grads if g is not None]
        return res, np.vstack([jbase, *grads]) if grads else jbase, self.segments


def evaluate_events(
    shoot: "MultiArcShooting", v: NDArray[np.float64], jac: bool, record: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, list[Segment]]:
    """The residual over boundary arcs and touch points that may overlap.

    Parameters
    ----------
    shoot : MultiArcShooting
        The structure and its settings.
    v : ndarray
        The unknowns.
    jac : bool
        Whether to return the Jacobian too.
    record : bool
        Whether the segments keep their dense output.

    Returns
    -------
    tuple
        ``(R(v), dR/dv or None, segments)``.
    """
    return EventEvaluation(shoot, v, jac, record).run()
