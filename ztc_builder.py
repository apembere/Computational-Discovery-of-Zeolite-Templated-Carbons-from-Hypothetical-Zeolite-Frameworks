#!/usr/bin/env python3
"""
ztc_builder.py -- build zeolite-templated carbon (ZTC) models from zeolite CIF files.

A simplified, open re-implementation of the idea in
    E. Braun et al., "Generating carbon schwarzites via zeolite-templating",
    PNAS 115, E8116 (2018).
It is NOT the authors' in-house code; see "Differences" below.

Pipeline (per zeolite)
  1. Read the CIF, apply the symmetry operations, keep framework atoms
     (T atoms are treated as Si, O as O; cations/water/templates are dropped).
  2. Reduce the cell and, if needed, build a supercell so that periodic images
     are handled correctly.
  3. On a periodic grid, pre-compute
       U(r)  UFF Lennard-Jones energy of one C atom with the framework
             (Lorentz-Berthelot mixing, 7 A cutoff, as in Braun et al.)
       D(r)  distance to the nearest framework atom
       W(r)  a smooth wall field whose gradient gives the local surface normal
  4. Accessible pore space = grid points with D >= --probe (default 3.0 A,
     which lets carbon pass 8-ring windows but not 6-rings), restricted to
     channel systems that percolate through the crystal (needs scipy;
     otherwise all pockets are kept). Binding sites = accessible points with
     U < --bind-frac * min(U).
  5. Monte Carlo-style growth of an sp2 carbon network on the binding shell,
     starting from a 4-atom sp2 seed:
       * ring closure: bond two nearby under-coordinated carbons
         (only if the new ring has >= 5 members)
       * insertion: add a carbon at the ideal 120-degree position around an
         under-coordinated carbon, moved onto the U minimum along the surface
         normal, bonded to any other under-coordinated carbon it lands next to
       * each move is followed by a local FIRE relaxation (valence force field
         + framework LJ) and rejected if it leaves strained bonds/angles,
         pyramidal centres, clashes, or carbon outside the binding shell
     New seeds are planted until no uncovered binding sites remain.
  6. Close remaining gaps, prune dangling atoms, relax with the zeolite,
     remove the zeolite and relax the free carbon (cell kept fixed).
  7. Write <name>_ztc.cif (carbon only, P1) and a line in ztc_summary.csv.

Differences from Braun et al.
  * carbon-carbon interactions use a simple sp2 valence force field
    (harmonic bonds, cos-harmonic angles, a planarity term, soft repulsion)
    instead of the Lee-Hwang force field;
  * moves are accepted by geometric/strain tests rather than a Metropolis
    criterion at 2000 K, and there are no bond-switching moves;
  * no DFT/AIREBO step: the cell is NOT relaxed. For publication-quality
    structures relax the output further (e.g. LAMMPS/AIREBO, DFTB, or DFT
    with CP2K PBE-D3 as in the paper) and run high-temperature MD checks.

Requirements: Python 3.8+, numpy. scipy is optional (percolation analysis).

Usage
  python ztc_builder.py Zeolites/AFI.cif -o ZTC_out
  python ztc_builder.py Zeolites -o ZTC_out --workers 4        # whole folder
  python ztc_builder.py Zeolites -o ZTC_out --workers 4 --limit 50
Run with -h for all options. Finished structures are skipped on restart.
"""

import argparse
import csv
import glob
import math
import os
import re
import sys
import time
import traceback

import numpy as np

try:
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None

KCAL2EV = 0.0433641
# UFF Lennard-Jones parameters: sigma (A), epsilon (kcal/mol)
UFF = {"C": (3.431, 0.105), "O": (3.118, 0.060), "Si": (3.826, 0.402)}
T_ATOMS = {"Si", "Al", "P", "Ge", "B", "Ga", "Ti", "Zn", "Be", "Fe", "Co",
           "Mg", "Mn", "As", "V", "Sn", "Zr", "Cr", "Ni", "Cu", "In", "Sb"}
ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr
Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn
Sb Te I Xe Cs Ba La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir
Pt Au Hg Tl Pb Bi""".split())
COS120 = -0.5


# --------------------------------------------------------------------------
# CIF reading
# --------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"""'[^']*'(?=\s|$)|"[^"]*"(?=\s|$)|\S+""")


def _cif_tokens(text):
    """Return a list of (token, quoted) pairs; ;-text fields become one token."""
    out = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            buf = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                buf.append(lines[i])
                i += 1
            out.append(("\n".join(buf), True))
            i += 1
            continue
        for m in _TOKEN_RE.finditer(line):
            t = m.group(0)
            if t.startswith("#"):
                break
            if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
                out.append((t[1:-1], True))
            else:
                out.append((t, False))
        i += 1
    return out


def parse_cif(path):
    """Minimal CIF parser for the first data block: (items, loops)."""
    with open(path, errors="ignore") as fh:
        toks = _cif_tokens(fh.read())
    items, loops = {}, []
    k, ndata = 0, 0
    while k < len(toks):
        t, q = toks[k]
        tl = t.lower()
        if not q and tl.startswith("data_"):
            ndata += 1
            if ndata > 1:
                break
            k += 1
            continue
        if not q and tl == "loop_":
            k += 1
            tags = []
            while k < len(toks) and not toks[k][1] and toks[k][0].startswith("_"):
                tags.append(toks[k][0].lower())
                k += 1
            vals = []
            while k < len(toks):
                t2, q2 = toks[k]
                t2l = t2.lower()
                if not q2 and (t2.startswith("_") or t2l == "loop_"
                               or t2l.startswith("data_")):
                    break
                vals.append(t2)
                k += 1
            if tags:
                nt = len(tags)
                rows = [vals[r * nt:(r + 1) * nt] for r in range(len(vals) // nt)]
                loops.append((tags, rows))
            continue
        if not q and t.startswith("_"):
            if k + 1 < len(toks):
                items[tl] = toks[k + 1][0]
            k += 2
            continue
        k += 1
    return items, loops


def _num(s):
    s = s.strip().strip("'\"")
    s = re.sub(r"\(\d+\)$", "", s)
    return float(s)


def parse_symop(s):
    """'x,-y+1/2,z' -> (R, t) acting on fractional coordinates."""
    s = s.replace(" ", "").lower()
    parts = s.split(",")
    if len(parts) != 3:
        raise ValueError("bad symmetry operation: %r" % s)
    R = np.zeros((3, 3))
    t = np.zeros(3)
    for k, p in enumerate(parts):
        if not re.fullmatch(r"[xyz0-9+\-*/.]+", p):
            raise ValueError("bad symmetry operation: %r" % s)
        p = re.sub(r"(\d)([xyz])", r"\1*\2", p)

        def f(x, y, z, _p=p):
            return eval(_p, {"__builtins__": {}}, {"x": x, "y": y, "z": z})
        c0 = f(0.0, 0.0, 0.0)
        t[k] = c0
        R[k] = [f(1.0, 0, 0) - c0, f(0, 1.0, 0) - c0, f(0, 0, 1.0) - c0]
    return R, t


def cellpar_to_matrix(a, b, c, al, be, ga):
    al, be, ga = (math.radians(x) for x in (al, be, ga))
    va = [a, 0.0, 0.0]
    vb = [b * math.cos(ga), b * math.sin(ga), 0.0]
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    cz = math.sqrt(max(c * c - cx * cx - cy * cy, 1e-12))
    return np.array([va, vb, [cx, cy, cz]])


def matrix_to_cellpar(cell):
    a, b, c = np.linalg.norm(cell, axis=1)

    def ang(u, v):
        return math.degrees(math.acos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
    return a, b, c, ang(cell[1], cell[2]), ang(cell[0], cell[2]), ang(cell[0], cell[1])


def _element(sym):
    m = re.match(r"([A-Za-z]{1,2})", sym)
    if not m:
        return None
    s = m.group(1)
    s2 = s[0].upper() + s[1:].lower()
    if s2 in ELEMENTS:
        return s2
    if s[0].upper() in ELEMENTS:
        return s[0].upper()
    return None


def load_framework(path):
    """Return (cell 3x3, cartesian positions (N,3), species list 'O'/'Si', dropped dict)."""
    items, loops = parse_cif(path)
    try:
        cell = cellpar_to_matrix(*[_num(items["_cell_length_" + x]) for x in "abc"],
                                 *[_num(items["_cell_angle_" + x]) for x in ("alpha", "beta", "gamma")])
    except KeyError as e:
        raise ValueError("missing cell parameter %s" % e)
    ops, sites = [], None
    for tags, rows in loops:
        for key in ("_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz"):
            if key in tags:
                ix = tags.index(key)
                ops = [parse_symop(r[ix]) for r in rows]
        if "_atom_site_fract_x" in tags:
            sites = (tags, rows)
    if sites is None:
        raise ValueError("no _atom_site_fract_x loop")
    if not ops:
        ops = [(np.eye(3), np.zeros(3))]
    tags, rows = sites
    ix = [tags.index("_atom_site_fract_" + c) for c in "xyz"]
    if "_atom_site_type_symbol" in tags:
        isym = tags.index("_atom_site_type_symbol")
    else:
        isym = tags.index("_atom_site_label")
    Rs = np.array([o[0] for o in ops])
    ts = np.array([o[1] for o in ops])
    frac_all, spec_all, dropped = [], [], {}
    for r in rows:
        el = _element(r[isym])
        if el == "O":
            sp = "O"
        elif el in T_ATOMS:
            sp = "Si"
        else:
            dropped[el] = dropped.get(el, 0) + 1
            continue
        f0 = np.array([_num(r[i]) for i in ix])
        orb = (np.einsum("kij,j->ki", Rs, f0) + ts) % 1.0
        uniq = []
        for p in orb:
            ok = True
            for q in uniq:
                d = p - q
                d -= np.round(d)
                if np.linalg.norm(d @ cell) < 0.1:
                    ok = False
                    break
            if ok:
                uniq.append(p)
        frac_all.extend(uniq)
        spec_all.extend([sp] * len(uniq))
    frac = np.array(frac_all) % 1.0
    return cell, frac @ cell, spec_all, dropped


# --------------------------------------------------------------------------
# Cell helpers
# --------------------------------------------------------------------------
def perp_widths(cell):
    V = abs(np.linalg.det(cell))
    return np.array([V / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3]))
                     for i in range(3)])


def reduce_cell(cell):
    """Greedy pairwise (Gauss/LLL-like) lattice reduction."""
    c = cell.copy()
    for _ in range(200):
        changed = False
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                m = round(float(c[i] @ c[j]) / float(c[j] @ c[j]))
                if m != 0:
                    c[i] = c[i] - m * c[j]
                    changed = True
        if not changed:
            break
    if np.linalg.det(c) < 0:
        c = -c
    # put it in a "standard" orientation (a along x) for nicer CIF output
    return cellpar_to_matrix(*matrix_to_cellpar(c)), c


def prepare_cell(cell, cart, min_width):
    std, red = reduce_cell(cell)
    frac = (cart @ np.linalg.inv(red)) % 1.0          # fractional in reduced basis
    reps = np.maximum(1, np.ceil(min_width / perp_widths(std) - 1e-9)).astype(int)
    shifts = np.array([[i, j, k] for i in range(reps[0]) for j in range(reps[1])
                       for k in range(reps[2])], float)
    fr = ((frac[None, :, :] + shifts[:, None, :]) / reps).reshape(-1, 3)
    sc = std * reps[:, None]
    return sc, fr @ sc, reps


# --------------------------------------------------------------------------
# Framework field on a periodic grid
# --------------------------------------------------------------------------
class Field:
    def __init__(self, cell, cart, species, args, log=print):
        t0 = time.time()
        self.cell = cell
        self.icell = np.linalg.inv(cell)
        self.n = np.maximum(8, np.ceil(np.linalg.norm(cell, axis=1) / args.grid)).astype(int)
        frac = (cart @ self.icell) % 1.0
        sC, eC = UFF["C"]
        sig = np.array([0.5 * (sC + UFF[s][0]) for s in species])
        eps = np.array([math.sqrt(eC * UFF[s][1]) * KCAL2EV for s in species])
        rc = args.lj_cutoff
        wl = 1.5

        def lj_w(r, i_atoms):
            s = sig[i_atoms]
            e = eps[i_atoms]
            rr = np.maximum(r, 0.8)
            x6 = (s / rr) ** 6
            return 4.0 * e * (x6 * x6 - x6), np.exp(-r / wl)

        U, W = self._stamp_sum(frac, rc, lj_w, nout=2)
        self.U = np.minimum(U, args.u_clip).astype(np.float32)
        self.W = W.astype(np.float32)
        self.D = self._stamp_min(frac, max(args.probe + 1.5, 7.0)).astype(np.float32)
        self.gU = self._grad(self.U)
        self.gW = self._grad(self.W)

        acc = self.D >= args.probe
        self.percolation_checked = False
        if args.percolation and ndimage is not None and acc.any():
            acc = percolating(acc)
            self.percolation_checked = True
        self.accessible = acc
        # carbon may sit a bit closer to the wall than the probe centre:
        # allowed = within --reach of accessible space and >= --c-min from atoms
        steps = max(1, int(round(args.reach / args.grid)))
        reach = acc.copy()
        for _ in range(steps):
            r2 = reach.copy()
            for ax in range(3):
                r2 |= np.roll(reach, 1, ax) | np.roll(reach, -1, ax)
            reach = r2
        acc = reach & (self.D >= args.c_min)
        self.allowed = acc
        if acc.any():
            self.Umin = float(self.U[acc].min())
        else:
            self.Umin = 0.0
        self.U_bind = args.bind_frac * self.Umin
        self.binding = acc & (self.U < self.U_bind)
        # binding points (cartesian) for coverage checks, sub-sampled
        idx = np.argwhere(self.binding)
        if len(idx) > 60000:
            idx = idx[np.random.default_rng(0).choice(len(idx), 60000, replace=False)]
        self.bind_pts = (idx / self.n) @ cell
        self.bind_U = self.U[tuple(idx.T)] if len(idx) else np.zeros(0)
        voxel = abs(np.linalg.det(cell)) / np.prod(self.n)
        self.accessible_volume = float(self.accessible.sum() * voxel)
        # largest included sphere diameter (IZA convention, O radius 1.35 A)
        self.Di = float(2 * (self.D.max() - 1.35))
        log("    grid %s, Umin=%.3f eV, U_bind=%.3f eV, accessible volume %.0f A^3%s (%.1fs)" %
            ("x".join(map(str, self.n)), self.Umin, self.U_bind, self.accessible_volume,
             "" if self.percolation_checked else " [no percolation filter]", time.time() - t0))

    # --- grid building -------------------------------------------------
    def _template(self, rc):
        n = self.n
        h = np.ceil(rc / perp_widths(self.cell) * n).astype(int) + 1
        g = np.stack(np.meshgrid(*(np.arange(-x, x + 1) for x in h), indexing="ij"), -1).reshape(-1, 3)
        vox = np.linalg.norm(self.cell / n[:, None], axis=1).sum()
        keep = np.linalg.norm((g / n) @ self.cell, axis=1) < rc + vox
        return g[keep]

    def _iter_stamp(self, frac, rc, batch=1_200_000):
        n = self.n
        off = self._template(rc)
        M = len(off)
        B = max(1, batch // M)
        strides = np.array([n[1] * n[2], n[2], 1])
        for s in range(0, len(frac), B):
            f = frac[s:s + B]
            base = np.floor(f * n).astype(int)
            idx = base[:, None, :] + off[None, :, :]
            d = (idx / n - f[:, None, :]) @ self.cell
            r = np.sqrt((d * d).sum(-1))
            m = r < rc
            flat = ((idx % n) * strides).sum(-1)
            atom = np.broadcast_to(np.arange(s, s + len(f))[:, None], m.shape)
            yield flat[m], r[m], atom[m]

    def _stamp_sum(self, frac, rc, func, nout):
        G = int(np.prod(self.n))
        outs = [np.zeros(G) for _ in range(nout)]
        for flat, r, atom in self._iter_stamp(frac, rc):
            vals = func(r, atom)
            for o, v in zip(outs, vals):
                o += np.bincount(flat, weights=v, minlength=G)
        return [o.reshape(self.n) for o in outs]

    def _stamp_min(self, frac, rc):
        G = int(np.prod(self.n))
        out = np.full(G, rc)
        for flat, r, _ in self._iter_stamp(frac, rc):
            np.minimum.at(out, flat, r)
        return out.reshape(self.n)

    def _grad(self, G):
        n = self.n
        dfr = [(np.roll(G, -1, axis=k) - np.roll(G, 1, axis=k)) * (n[k] / 2.0) for k in range(3)]
        ic = self.icell
        return np.stack([ic[x, 0] * dfr[0] + ic[x, 1] * dfr[1] + ic[x, 2] * dfr[2]
                         for x in range(3)], -1).astype(np.float32)

    # --- lookups ---------------------------------------------------------
    def interp(self, G, x):
        """Periodic trilinear interpolation of grid G at cartesian points x (m,3)."""
        n = self.n
        f = (x @ self.icell) * n
        i0 = np.floor(f).astype(int)
        t = f - i0
        i0 %= n
        i1 = (i0 + 1) % n
        out = 0.0
        for dx in (0, 1):
            wx = t[:, 0] if dx else 1 - t[:, 0]
            ix = i1[:, 0] if dx else i0[:, 0]
            for dy in (0, 1):
                wy = t[:, 1] if dy else 1 - t[:, 1]
                iy = i1[:, 1] if dy else i0[:, 1]
                for dz in (0, 1):
                    wz = t[:, 2] if dz else 1 - t[:, 2]
                    iz = i1[:, 2] if dz else i0[:, 2]
                    w = wx * wy * wz
                    v = G[ix, iy, iz]
                    out = out + (w[:, None] * v if v.ndim == 2 else w * v)
        return out

    def is_allowed(self, x):
        idx = np.round((x @ self.icell) * self.n).astype(int) % self.n
        return self.allowed[tuple(idx.T)]


def percolating(acc):
    """Keep only connected regions of a periodic boolean grid that percolate."""
    lab, nl = ndimage.label(acc)
    if nl == 0:
        return acc
    adj = [[] for _ in range(nl + 1)]
    for d in range(3):
        s_end = np.take(lab, -1, axis=d)
        s_beg = np.take(lab, 0, axis=d)
        m = (s_end > 0) & (s_beg > 0)
        if not m.any():
            continue
        e = np.zeros(3, int)
        e[d] = 1
        for a, b in np.unique(np.stack([s_end[m], s_beg[m]], 1), axis=0):
            adj[a].append((b, e))
            adj[b].append((a, -e))
    comp = np.zeros(nl + 1, int)
    pos = [None] * (nl + 1)
    perc = {}
    cid = 0
    for s in range(1, nl + 1):
        if comp[s]:
            continue
        cid += 1
        comp[s] = cid
        pos[s] = np.zeros(3, int)
        perc[cid] = False
        stack = [s]
        while stack:
            a = stack.pop()
            for b, e in adj[a]:
                p = pos[a] + e
                if comp[b] == 0:
                    comp[b] = cid
                    pos[b] = p
                    stack.append(b)
                elif not np.array_equal(pos[b], p):
                    perc[cid] = True
    keep = np.zeros(nl + 1, bool)
    for l in range(1, nl + 1):
        keep[l] = perc[comp[l]]
    return keep[lab]


# --------------------------------------------------------------------------
# Carbon network
# --------------------------------------------------------------------------
class Network:
    def __init__(self, field, args, rng):
        self.f = field
        self.a = args
        self.rng = rng
        self.cell = field.cell
        self.icell = field.icell
        cap = 512
        self.x = np.zeros((cap, 3))
        self.alive = np.zeros(cap, bool)
        self.excl = np.zeros((cap, cap), bool)
        self.nb = []
        self.n = 0
        self.dirty = True
        self.diag = []   # DIAG: one dict per plant_seed call

    # --- basic geometry ----------------------------------------------------
    def mic(self, d):
        f = d @ self.icell
        f -= np.round(f)
        return f @ self.cell

    def deg(self, i):
        return len(self.nb[i])

    def alive_idx(self):
        return np.nonzero(self.alive[:self.n])[0]

    def dists_from(self, p, idx=None):
        if idx is None:
            idx = self.alive_idx()
        d = self.mic(self.x[idx] - p)
        return idx, np.sqrt((d * d).sum(1))

    def normal(self, p):
        g = self.f.interp(self.f.gW, p[None])[0]
        nn = np.linalg.norm(g)
        if nn < 1e-8:
            v = self.rng.normal(size=3)
            return v / np.linalg.norm(v)
        return -g / nn

    # --- topology editing --------------------------------------------------
    def _grow_cap(self):
        cap = len(self.x) * 2
        x = np.zeros((cap, 3)); x[:self.n] = self.x[:self.n]
        al = np.zeros(cap, bool); al[:self.n] = self.alive[:self.n]
        ex = np.zeros((cap, cap), bool); ex[:self.n, :self.n] = self.excl[:self.n, :self.n]
        self.x, self.alive, self.excl = x, al, ex

    def add_atom(self, p):
        if self.n == len(self.x):
            self._grow_cap()
        k = self.n
        self.x[k] = p
        self.alive[k] = True
        self.nb.append([])
        self.n += 1
        self.dirty = True
        return k

    def _update_excl(self, atoms):
        aff = set(atoms)
        for a in atoms:
            aff.update(self.nb[a])
        n = self.n
        for a in aff:
            self.excl[a, :n] = False
            self.excl[:n, a] = False
        for a in aff:
            s = set(self.nb[a])
            for b in self.nb[a]:
                s.update(self.nb[b])
            s.discard(a)
            if s:
                l = list(s)
                self.excl[a, l] = True
                self.excl[l, a] = True

    def add_bond(self, i, j):
        self.nb[i].append(j)
        self.nb[j].append(i)
        self._update_excl([i, j])
        self.dirty = True

    def remove_bond(self, i, j):
        self.nb[i].remove(j)
        self.nb[j].remove(i)
        self._update_excl([i, j])
        self.dirty = True

    def remove_atom(self, k):
        for j in list(self.nb[k]):
            self.remove_bond(k, j)
        self.alive[k] = False
        self.excl[k, :self.n] = False
        self.excl[:self.n, k] = False
        self.dirty = True

    def pop_last(self):
        k = self.n - 1
        self.remove_atom(k)
        self.nb.pop()
        self.n -= 1

    def graph_dist_le(self, i, j, maxd):
        """True if j is reachable from i in <= maxd bonds."""
        frontier = {i}
        seen = {i}
        for _ in range(maxd):
            nxt = set()
            for a in frontier:
                for b in self.nb[a]:
                    if b == j:
                        return True
                    if b not in seen:
                        seen.add(b)
                        nxt.add(b)
            frontier = nxt
        return False

    def topo(self):
        if not self.dirty:
            return
        bonds, ang, pla = [], [], []
        for i in range(self.n):
            if not self.alive[i]:
                continue
            nb = self.nb[i]
            for j in nb:
                if j > i:
                    bonds.append((i, j))
            for a in range(len(nb)):
                for b in range(a + 1, len(nb)):
                    ang.append((nb[a], i, nb[b]))
            if len(nb) == 3:
                pla.append((i, nb[0], nb[1], nb[2]))
        self.B = np.array(bonds, int).reshape(-1, 2)
        self.A = np.array(ang, int).reshape(-1, 3)
        self.P = np.array(pla, int).reshape(-1, 4)
        self.dirty = False

    # --- force field ---------------------------------------------------------
    def forces(self, mob, wzeo):
        a = self.a
        n = self.n
        X = self.x[:n]
        self.topo()
        mm = np.zeros(n, bool)
        mm[mob] = True
        F = np.zeros((n, 3))
        B = self.B
        if len(B):
            s = mm[B[:, 0]] | mm[B[:, 1]]
            i, j = B[s, 0], B[s, 1]
            d = self.mic(X[j] - X[i])
            r = np.sqrt((d * d).sum(1))
            fv = (a.kb * (r - a.r0) / r)[:, None] * d
            np.add.at(F, i, fv)
            np.add.at(F, j, -fv)
        A = self.A
        if len(A):
            s = mm[A[:, 0]] | mm[A[:, 1]] | mm[A[:, 2]]
            ia, ic, ib = A[s, 0], A[s, 1], A[s, 2]
            u = self.mic(X[ia] - X[ic])
            v = self.mic(X[ib] - X[ic])
            ru = np.sqrt((u * u).sum(1))
            rv = np.sqrt((v * v).sum(1))
            cs = (u * v).sum(1) / (ru * rv)
            g = a.ka * (cs - COS120)
            dcu = v / (ru * rv)[:, None] - (cs / ru ** 2)[:, None] * u
            dcv = u / (ru * rv)[:, None] - (cs / rv ** 2)[:, None] * v
            Fa = -g[:, None] * dcu
            Fb = -g[:, None] * dcv
            np.add.at(F, ia, Fa)
            np.add.at(F, ib, Fb)
            np.add.at(F, ic, -(Fa + Fb))
        P = self.P
        if len(P):
            s = mm[P].any(1)
            c = P[s, 0]
            us, rs = [], []
            for k in range(3):
                u = self.mic(X[P[s, k + 1]] - X[c])
                r = np.sqrt((u * u).sum(1))
                us.append(u / r[:, None])
                rs.append(r)
            S = us[0] + us[1] + us[2]
            for k in range(3):
                e = us[k]
                Fm = -a.kp * (S - (e * S).sum(1)[:, None] * e) / rs[k][:, None]
                np.add.at(F, P[s, k + 1], Fm)
                np.add.at(F, c, -Fm)
        # soft repulsion between atoms more than two bonds apart
        al = self.alive_idx()
        Xa = X[al]
        rc2 = a.r_rep ** 2
        for s0 in range(0, len(mob), 256):
            ch = mob[s0:s0 + 256]
            d = self.mic(Xa[None, :, :] - X[ch][:, None, :])
            r2 = (d * d).sum(-1)
            m = (r2 < rc2) & ~self.excl[np.ix_(ch, al)] & (al[None, :] != ch[:, None])
            if m.any():
                ci, cj = np.nonzero(m)
                r = np.sqrt(r2[ci, cj])
                ov = a.r_rep - r
                np.add.at(F, ch[ci], -(a.kr * ov / r)[:, None] * d[ci, cj])
        if wzeo:
            F[mob] -= wzeo * self.f.interp(self.f.gU, X[mob])
        return F[mob]

    def relax(self, mob, steps, wzeo=1.0, fmax=0.05):
        mob = np.asarray(sorted(mob), int)
        if len(mob) == 0:
            return
        v = np.zeros((len(mob), 3))
        dt, dtmax, alpha, npos = 0.05, 0.15, 0.1, 0
        for _ in range(steps):
            F = self.forces(mob, wzeo)
            if np.sqrt((F * F).sum(1)).max() < fmax:
                break
            P = (F * v).sum()
            if P > 0:
                vn = np.linalg.norm(v)
                fn = np.linalg.norm(F) + 1e-12
                v = (1 - alpha) * v + alpha * vn * F / fn
                npos += 1
                if npos > 5:
                    dt = min(dt * 1.1, dtmax)
                    alpha *= 0.99
            else:
                v[:] = 0
                dt *= 0.5
                alpha = 0.1
                npos = 0
            v += dt * F
            dx = dt * v
            L = np.sqrt((dx * dx).sum(1))
            big = L > 0.1
            dx[big] *= (0.1 / L[big])[:, None]
            self.x[mob] += dx

    def near(self, p, r):
        idx, d = self.dists_from(p)
        return idx[d < r]

    # --- geometric acceptance test ------------------------------------------
    def bad_geometry(self, atoms, check_zeolite=True):
        a = self.a
        X = self.x
        for i in atoms:
            nb = self.nb[i]
            if not nb:
                continue
            vec = self.mic(X[nb] - X[i])
            r = np.sqrt((vec * vec).sum(1))
            if r.min() < a.bond_min or r.max() > a.bond_max:
                return True
            if len(nb) >= 2:
                u = vec / r[:, None]
                angs = []
                for p in range(len(nb)):
                    for q in range(p + 1, len(nb)):
                        angs.append(math.degrees(math.acos(np.clip(u[p] @ u[q], -1, 1))))
                if min(angs) < a.angle_min or max(angs) > a.angle_max:
                    return True
                if len(nb) == 3 and sum(angs) < a.angle_sum_min:
                    return True
        al = self.alive_idx()
        atoms = np.asarray(list(atoms), int)
        d = self.mic(X[al][None, :, :] - X[atoms][:, None, :])
        r = np.sqrt((d * d).sum(-1))
        m = (r < a.nonbond_min) & ~self.excl[np.ix_(atoms, al)] & (al[None, :] != atoms[:, None])
        if m.any():
            return True
        if check_zeolite:
            U = self.f.interp(self.f.U, X[atoms])
            if U.max() > a.u_reject:
                return True
        return False

    # --- moves -----------------------------------------------------------------
    def project(self, p, parent):
        nv = self.normal(p)
        ts = np.linspace(-0.6, 0.6, 13)
        pts = p[None, :] + ts[:, None] * nv[None, :]
        if parent is not None:
            d = self.mic(pts - self.x[parent])
            r = np.sqrt((d * d).sum(1))
            ok = (r > 1.30) & (r < 1.60)
            if ok.any():
                pts = pts[ok]
        U = self.f.interp(self.f.U, pts)
        k = int(np.argmin(U))
        return pts[k], float(U[k])

    def candidates(self, i):
        X = self.x
        nb = self.nb[i]
        xi = X[i]
        r0 = self.a.r0
        nv = self.normal(xi)
        if len(nb) == 2:
            u1 = self.mic(X[nb[0]] - xi); u1 /= np.linalg.norm(u1)
            u2 = self.mic(X[nb[1]] - xi); u2 /= np.linalg.norm(u2)
            d = -(u1 + u2)
            if np.linalg.norm(d) < 1e-3:
                d = np.cross(u1, nv)
            return [xi + r0 * d / np.linalg.norm(d)]
        if len(nb) == 1:
            b = self.mic(X[nb[0]] - xi); b /= np.linalg.norm(b)
            bt = b - (b @ nv) * nv
            if np.linalg.norm(bt) < 1e-3:
                bt = b
            bt /= np.linalg.norm(bt)
            t2 = np.cross(nv, bt)
            ds = [-0.5 * bt + s * 0.8660254 * t2 for s in (1.0, -1.0)]
            if self.rng.random() < 0.5:
                ds = ds[::-1]
            return [xi + r0 * d for d in ds]
        return []

    def try_closure(self, i, j=None):
        a = self.a
        if self.deg(i) >= 3:
            return False
        if j is None:
            idx, d = self.dists_from(self.x[i])
            order = np.argsort(d)
            cands = [int(idx[k]) for k in order if d[k] < a.close_max and idx[k] != i][:4]
        else:
            cands = [j]
        for j in cands:
            if self.deg(j) >= 3 or j in self.nb[i] or self.graph_dist_le(i, j, 3):
                continue
            self.add_bond(i, j)
            mob = np.union1d(self.near(self.x[i], 3.2), self.near(self.x[j], 3.2))
            save = self.x[mob].copy()
            self.relax(mob, a.local_steps)
            if self.bad_geometry(mob):
                self.x[mob] = save
                self.remove_bond(i, j)
                continue
            return True
        return False

    def place(self, i, cand):
        """Best position near the ideal site `cand` of a new neighbour of i: the
        bond direction is tilted towards/away from the wall (bending the sheet
        to follow the template) and the lowest-energy allowed site is kept."""
        xi = self.x[i]
        d0 = self.mic(cand - xi)
        L = np.linalg.norm(d0)
        d0 /= L
        nv = self.normal(cand)
        nv = nv - (nv @ d0) * d0
        if np.linalg.norm(nv) < 1e-6:
            return None, None
        nv /= np.linalg.norm(nv)
        phis = np.radians(np.arange(-45, 46, 7.5))
        ds = np.cos(phis)[:, None] * d0 + np.sin(phis)[:, None] * nv
        pts = xi + self.a.r0 * ds
        ok = self.f.is_allowed(pts)
        if not ok.any():
            return None, None
        pts = pts[ok]
        U = self.f.interp(self.f.U, pts) + 0.02 * np.abs(phis[ok])   # mild preference for flat
        k = int(np.argmin(U))
        Uk = float(self.f.interp(self.f.U, pts[k:k + 1])[0])
        return pts[k], Uk

    def try_insert(self, i, cand, partners_req=None):
        a = self.a
        if cand is None:
            return False
        if partners_req is None:
            p, Up = self.place(i, cand)
        else:
            p, Up = self.project(cand, None)
        if p is None or Up > self.f.U_bind:
            return False
        idx, d = self.dists_from(p)
        partners = []
        for k in np.argsort(d):
            j = int(idx[k])
            if d[k] >= a.nonbond_min:
                break
            if j == i:
                continue
            if d[k] < 1.05:
                if self.deg(j) < 3 and j not in self.nb[i]:
                    return self.try_closure(i, j)
                return False
            if j in self.nb[i] or self.deg(j) >= 3 or self.graph_dist_le(i, j, 2) \
                    or len(partners) >= 2:
                return False
            partners.append(j)
        if partners_req is not None and not set(partners_req) <= set(partners):
            return False
        k = self.add_atom(p)
        self.add_bond(i, k)
        for j in partners:
            self.add_bond(k, j)
        mob = self.near(p, 3.2)
        save = self.x[mob].copy()
        self.relax(mob, a.local_steps)
        if self.bad_geometry(mob) or self.f.interp(self.f.U, self.x[k][None])[0] > 0.5 * self.f.U_bind:
            self.x[mob] = save
            self.pop_last()
            return False
        return True

    def grow(self, max_moves):
        a = self.a
        active = {i for i in self.alive_idx() if self.deg(i) < 3}
        fails = {}
        moves = succ = 0
        while active and moves < max_moves:
            moves += 1
            act = list(active)
            two = [i for i in act if self.deg(i) == 2]
            i = int(self.rng.choice(two if two and self.rng.random() < 0.7 else act))
            n_before = self.n
            ok = self.try_closure(i)
            if not ok:
                for c in self.candidates(i):
                    if self.try_insert(i, c):
                        ok = True
                        break
            if ok:
                succ += 1
                centre = self.x[self.n - 1] if self.n > n_before else self.x[i]
                for j in self.near(centre, 4.0):
                    j = int(j)
                    if self.deg(j) < 3:
                        active.add(j)
                        fails.pop(j, None)
                    else:
                        active.discard(j)
                if succ % 150 == 0:
                    self.relax(self.alive_idx(), 25)
            else:
                fails[i] = fails.get(i, 0) + 1
                if fails[i] >= a.max_fail:
                    active.discard(i)
        return moves

    def plant_seed(self, failed):
        a = self.a
        f = self.f
        dg = {"n_C": len(self.alive_idx()), "n_bind": len(f.bind_pts), "n_unc": 0,
              "n_unc_not_failed": 0, "outside_allowed": 0, "near_carbon": 0,
              "weak_binding": 0, "result": None}   # DIAG
        self.diag.append(dg)   # DIAG
        if len(f.bind_pts) == 0:
            dg["result"] = "no_binding_points"   # DIAG
            return False
        al = self.alive_idx()
        dmin = np.full(len(f.bind_pts), np.inf)
        if len(al):
            for s in range(0, len(f.bind_pts), 4000):
                d = self.mic(self.x[al][None, :, :] - f.bind_pts[s:s + 4000][:, None, :])
                dmin[s:s + 4000] = np.sqrt((d * d).sum(-1)).min(1)
        unc = dmin > a.seed_clear
        dg["n_unc"] = int(unc.sum())   # DIAG
        if failed:
            fp = np.array(failed)
            for s in range(0, len(f.bind_pts), 4000):
                d = self.mic(fp[None, :, :] - f.bind_pts[s:s + 4000][:, None, :])
                unc[s:s + 4000] &= np.sqrt((d * d).sum(-1)).min(1) > 2.0
        cand = np.nonzero(unc)[0]
        dg["n_unc_not_failed"] = len(cand)   # DIAG
        if len(cand) == 0:
            dg["result"] = "no_uncovered_binding_points"   # DIAG
            return False
        cand = cand[np.argsort(f.bind_U[cand])][:200]
        for _ in range(25):
            c0 = f.bind_pts[int(self.rng.choice(cand[:max(5, len(cand) // 4)]))]
            c, _ = self.project(c0, None)
            nv = self.normal(c)
            t1 = np.cross(nv, self.rng.normal(size=3))
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(nv, t1)
            ps = [c + a.r0 * (math.cos(th) * t1 + math.sin(th) * t2)
                  for th in (0.0, 2 * math.pi / 3, 4 * math.pi / 3)]
            ok = f.is_allowed(np.array([c] + ps)).all()
            reason = None if ok else "outside_allowed"   # DIAG
            if ok and len(al):
                for p in [c] + ps:
                    if self.dists_from(p, al)[1].min() < 2.5:
                        ok = False
                        reason = "near_carbon"   # DIAG
                        break
            U = f.interp(f.U, np.array([c] + ps))
            if ok and U.max() < 0.5 * f.U_bind:
                k0 = self.add_atom(c)
                for p in ps:
                    k = self.add_atom(p)
                    self.add_bond(k0, k)
                self.relax(np.arange(k0, k0 + 4), 50)
                dg["result"] = "planted"   # DIAG
                return True
            dg[reason or "weak_binding"] += 1   # DIAG
            failed.append(c0)
            if len(failed) % 10 == 0:
                dg["result"] = "retry_with_new_candidates"   # DIAG
                return self.plant_seed(failed)
        dg["result"] = "25_trials_failed"   # DIAG
        return False

    def close_gaps(self, rmax):
        und = [int(i) for i in self.alive_idx() if self.deg(i) < 3]
        made = 0
        for i in und:
            if self.deg(i) >= 3:
                continue
            idx, d = self.dists_from(self.x[i])
            for k in np.argsort(d):
                if d[k] > rmax:
                    break
                j = int(idx[k])
                if j != i and self.deg(j) < 3 and j not in self.nb[i] \
                        and not self.graph_dist_le(i, j, 3):
                    if self.try_closure(i, j):
                        made += 1
                        break
        return made

    def bridge_gaps(self, rmin=2.0, rmax=3.2):
        """Insert one carbon between two under-coordinated atoms (ring >= 5)."""
        made = 0
        und = [int(i) for i in self.alive_idx() if self.deg(i) < 3]
        for i in und:
            if self.deg(i) >= 3:
                continue
            idx, d = self.dists_from(self.x[i])
            for k in np.argsort(d):
                if d[k] > rmax:
                    break
                j = int(idx[k])
                if d[k] < rmin or j == i or self.deg(j) >= 3 or j in self.nb[i] \
                        or self.graph_dist_le(i, j, 2):
                    continue
                mid = self.x[i] + 0.5 * self.mic(self.x[j] - self.x[i])
                if self.try_insert(i, mid, partners_req=[j]):
                    made += 1
                    break
        return made

    def prune(self):
        removed = 0
        while True:
            bad = [int(i) for i in self.alive_idx() if self.deg(i) <= 1]
            if not bad:
                return removed
            for i in bad:
                self.remove_atom(i)
                removed += 1

    # --- output ------------------------------------------------------------------
    def compact(self):
        al = self.alive_idx()
        remap = {int(o): k for k, o in enumerate(al)}
        X = self.x[al] @ self.icell % 1.0 @ self.cell
        bonds = sorted({tuple(sorted((remap[int(i)], remap[j]))) for i in al for j in self.nb[i]})
        return X, bonds


def ring_stats(n, bonds, maxring=10):
    nb = [[] for _ in range(n)]
    for i, j in bonds:
        nb[i].append(j)
        nb[j].append(i)
    rings = set()
    for i, j in bonds:
        # shortest path i->j avoiding the direct bond
        prev = {i: None}
        frontier = [i]
        found = False
        for _ in range(maxring - 1):
            nxt = []
            for a in frontier:
                for b in nb[a]:
                    if (a == i and b == j) or b in prev:
                        continue
                    prev[b] = a
                    if b == j:
                        found = True
                        break
                    nxt.append(b)
                if found:
                    break
            if found or not nxt:
                break
            frontier = nxt
        if found:
            path = [j]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            rings.add(frozenset(path))
    hist = {}
    for r in rings:
        hist[len(r)] = hist.get(len(r), 0) + 1
    return hist


def hydrogenate(cell, X, bonds, rCH=1.09):
    """Place H on 2-coordinated carbons (in-plane, sp2) -- real ZTCs are H-terminated."""
    icell = np.linalg.inv(cell)
    nb = [[] for _ in range(len(X))]
    for i, j in bonds:
        nb[i].append(j)
        nb[j].append(i)
    H = []
    for i in range(len(X)):
        if len(nb[i]) != 2:
            continue
        v = 0
        for j in nb[i]:
            d = X[j] - X[i]
            f = d @ icell
            f -= np.round(f)
            d = f @ cell
            v = v + d / np.linalg.norm(d)
        if np.linalg.norm(v) < 1e-3:
            continue
        H.append(X[i] - rCH * v / np.linalg.norm(v))
    return np.array(H).reshape(-1, 3)


def write_cif(path, cell, cart, symbols, title):
    a, b, c, al, be, ga = matrix_to_cellpar(cell)
    frac = (cart @ np.linalg.inv(cell)) % 1.0
    with open(path, "w") as fh:
        fh.write("# generated by ztc_builder.py\n")
        fh.write("data_%s\n" % re.sub(r"\s+", "_", title))
        fh.write("_symmetry_space_group_name_H-M   'P 1'\n_symmetry_Int_Tables_number 1\n")
        for k, v in zip(("a", "b", "c"), (a, b, c)):
            fh.write("_cell_length_%s %.6f\n" % (k, v))
        for k, v in zip(("alpha", "beta", "gamma"), (al, be, ga)):
            fh.write("_cell_angle_%s %.6f\n" % (k, v))
        fh.write("loop_\n_symmetry_equiv_pos_as_xyz\n'x, y, z'\n")
        fh.write("loop_\n_atom_site_label\n_atom_site_type_symbol\n"
                 "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n")
        cnt = {}
        for s, f in zip(symbols, frac):
            cnt[s] = cnt.get(s, 0) + 1
            fh.write("%s%d %s %.6f %.6f %.6f\n" % (s, cnt[s], s, f[0], f[1], f[2]))


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
SUMMARY_FIELDS = ["name", "status", "n_T", "n_C", "C_per_T", "supercell", "frac_sp2",
                  "n_2coord", "rings_5", "rings_6", "rings_7", "rings_8", "rings_other",
                  "n_H", "density_g_cm3", "accessible_volume_A3", "Di_A", "flag", "seeds", "seconds", "message"]


def _grow_once(field, args, seed, t0):
    rng = np.random.default_rng(seed)
    net = Network(field, args, rng)
    failed, seeds = [], 0
    while seeds < args.max_seeds and time.time() - t0 < args.time_limit:
        if not net.plant_seed(failed):
            break
        seeds += 1
        net.grow(args.max_moves)
    if args.verbose:   # DIAG: why seeding stopped, and how much binding space is covered
        print("    [diag] seeding stopped after %d seed(s); plant_seed calls:" % seeds, flush=True)
        for k, dg in enumerate(net.diag):
            print("      call %d: %s" % (k + 1, dg), flush=True)
        al = net.alive_idx()
        if len(al) and len(field.bind_pts):
            dmin = np.full(len(field.bind_pts), np.inf)
            for s in range(0, len(field.bind_pts), 4000):
                d = net.mic(net.x[al][None, :, :] - field.bind_pts[s:s + 4000][:, None, :])
                dmin[s:s + 4000] = np.sqrt((d * d).sum(-1)).min(1)
            print("      binding points: %d; within 2.0 A of carbon: %.1f%%; within --seed-clear "
                  "(%.1f A): %.1f%%; farthest: %.2f A" %
                  (len(dmin), 100 * (dmin <= 2.0).mean(), args.seed_clear,
                   100 * (dmin <= args.seed_clear).mean(), dmin.max()), flush=True)
    for _ in range(3):
        made = net.close_gaps(2.3) + net.bridge_gaps()
        if not made:
            break
        net.grow(args.max_moves)
    net.close_gaps(2.6)
    net.prune()
    net.relax(net.alive_idx(), args.final_steps, wzeo=1.0, fmax=0.02)
    net.close_gaps(2.3)
    net.prune()
    net.relax(net.alive_idx(), args.final_steps, wzeo=0.0, fmax=0.02)   # zeolite removed
    return net, seeds


def build_ztc(path, args, log=print):
    t0 = time.time()
    name = os.path.splitext(os.path.basename(path))[0]
    res = {k: "" for k in SUMMARY_FIELDS}
    res["name"] = name
    cell0, cart0, spec0, dropped = load_framework(path)
    if dropped:
        log("    dropped non-framework atoms: %s" % dropped)
    nT0 = sum(1 for s in spec0 if s == "Si")
    if not cart0.size:
        raise ValueError("no framework atoms")
    cell, cart, reps = prepare_cell(cell0, cart0, args.min_width)
    spec = list(spec0) * int(np.prod(reps))
    res["supercell"] = "x".join(map(str, reps))
    nT = nT0 * int(np.prod(reps))
    res["n_T"] = nT
    if len(cart) > args.max_framework_atoms:
        raise ValueError("framework has %d atoms (> --max-framework-atoms)" % len(cart))
    log("  %s: %d framework atoms (supercell %s)" % (name, len(cart), res["supercell"]))
    field = Field(cell, cart, spec, args, log)
    res["accessible_volume_A3"] = round(field.accessible_volume, 1)
    res["Di_A"] = round(field.Di, 2)
    if not field.binding.any():
        res.update(status="no_accessible_pores", seconds=round(time.time() - t0, 1),
                   message="no pore space accessible to the probe")
        return res, None
    best = None
    for attempt in range(max(1, args.tries)):
        net, seeds = _grow_once(field, args, args.seed + 1000 * attempt, t0)
        X, bonds = net.compact()
        if len(X) == 0:
            continue
        deg = np.bincount(np.array(bonds, int).ravel(), minlength=len(X))
        score = float((deg == 3).mean()) * min(1.0, len(X) / nT / 3.0)
        log("    attempt %d: %d C, %.1f%% 3-coordinated (score %.3f)" %
            (attempt + 1, len(X), 100 * (deg == 3).mean(), score))
        if best is None or score > best[0]:
            best = (score, net, X, bonds, seeds)
    if best is None:
        res.update(status="no_carbon", seconds=round(time.time() - t0, 1))
        return res, None
    _, net, X, bonds, seeds = best
    res["seeds"] = seeds
    nC = len(X)
    if nC == 0:
        res.update(status="no_carbon", seconds=round(time.time() - t0, 1))
        return res, None
    degs = np.zeros(nC, int)
    for i, j in bonds:
        degs[i] += 1
        degs[j] += 1
    rings = ring_stats(nC, bonds)
    vol = abs(np.linalg.det(cell))
    H = hydrogenate(cell, X, bonds) if args.add_h else np.zeros((0, 3))
    sp2 = float((degs == 3).mean())
    flags = []
    if sp2 < args.flag_sp2:
        flags.append("low_sp2")
    if nC / nT < args.flag_c_per_t:
        flags.append("low_coverage")
    if field.Di < 5.0:
        flags.append("small_pores")
    res["flag"] = ";".join(flags) if flags else "good"
    res["n_H"] = len(H)
    res.update(status="ok", n_C=nC, C_per_T=round(nC / nT, 3),
               frac_sp2=round(sp2, 3), n_2coord=int((degs == 2).sum()),
               rings_5=rings.get(5, 0), rings_6=rings.get(6, 0), rings_7=rings.get(7, 0),
               rings_8=rings.get(8, 0),
               rings_other=sum(v for k, v in rings.items() if k not in (5, 6, 7, 8)),
               density_g_cm3=round((nC * 12.011 + len(H) * 1.008) / 0.6022 / vol, 4),
               seconds=round(time.time() - t0, 1))
    return res, (cell, X, H, cart, spec)


def _worker(job):
    path, args = job
    name = os.path.splitext(os.path.basename(path))[0]
    lines = []

    def log(m):
        lines.append(m)
        if args.workers == 1:
            print(m, flush=True)
    try:
        res, out = build_ztc(path, args, log)
        if out is not None:
            cell, X, H, cart, spec = out
            CH = np.vstack([X, H])
            sym = ["C"] * len(X) + ["H"] * len(H)
            write_cif(os.path.join(args.outdir, name + "_ztc.cif"), cell, CH, sym, name + "_ztc")
            if args.with_zeolite:
                write_cif(os.path.join(args.outdir, name + "_ztc_with_zeolite.cif"), cell,
                          np.vstack([CH, cart]), sym + spec, name + "_ztc_zeo")
    except Exception as e:
        res = {k: "" for k in SUMMARY_FIELDS}
        res.update(name=name, status="error", message=str(e)[:200])
        if args.verbose:
            lines.append(traceback.format_exc())
    return res, lines


def collect_inputs(inputs):
    files = []
    for p in inputs:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*.cif")))
        else:
            files += sorted(glob.glob(p))
    return files


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="zeolite CIF files and/or folders")
    ap.add_argument("-o", "--outdir", default="ZTC_generated")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes")
    ap.add_argument("--limit", type=int, default=0, help="process at most N files")
    ap.add_argument("--overwrite", action="store_true", help="redo structures already done")
    ap.add_argument("--with-zeolite", action="store_true", help="also write carbon+zeolite CIF")
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--add-h", action="store_true",
                    help="terminate 2-coordinated carbons with H (real ZTCs contain H)")
    ap.add_argument("--flag-sp2", type=float, default=0.85,
                    help="flag structures with a smaller fraction of 3-coordinated C")
    ap.add_argument("--flag-c-per-t", type=float, default=2.0,
                    help="flag structures with fewer C per T atom")
    g = ap.add_argument_group("templating")
    g.add_argument("--probe", type=float, default=3.0,
                   help="min. distance (A) from framework atom centres for accessible space")
    g.add_argument("--reach", type=float, default=1.0,
                   help="carbon may sit up to this far (A) outside the probe-accessible space")
    g.add_argument("--c-min", type=float, default=2.7,
                   help="min. carbon-framework atom distance (A) for carbon positions")
    g.add_argument("--no-percolation", dest="percolation", action="store_false",
                   help="also template isolated cages")
    g.add_argument("--bind-frac", type=float, default=0.35,
                   help="binding site: U < bind_frac * min(U)")
    g.add_argument("--grid", type=float, default=0.3, help="grid spacing (A)")
    g.add_argument("--lj-cutoff", type=float, default=7.0)
    g.add_argument("--min-width", type=float, default=9.0,
                   help="supercell so that every cell width >= this (A)")
    g.add_argument("--max-framework-atoms", type=int, default=4000)
    g = ap.add_argument_group("growth")
    g.add_argument("--tries", type=int, default=2,
                   help="independent growth runs per zeolite; the best one is kept")
    g.add_argument("--max-moves", type=int, default=20000, help="moves per seed")
    g.add_argument("--max-seeds", type=int, default=40)
    g.add_argument("--max-fail", type=int, default=6)
    g.add_argument("--seed-clear", type=float, default=3.2,
                   help="plant new seeds where binding sites are this far (A) from carbon")
    g.add_argument("--close-max", type=float, default=2.1)
    g.add_argument("--local-steps", type=int, default=60)
    g.add_argument("--final-steps", type=int, default=600)
    g.add_argument("--time-limit", type=float, default=1800, help="seconds per structure")
    g = ap.add_argument_group("force field / acceptance")
    g.add_argument("--r0", type=float, default=1.42)
    g.add_argument("--kb", type=float, default=40.0)
    g.add_argument("--ka", type=float, default=10.0)
    g.add_argument("--kp", type=float, default=3.0)
    g.add_argument("--kr", type=float, default=20.0)
    g.add_argument("--r-rep", type=float, default=2.5)
    g.add_argument("--bond-min", type=float, default=1.25)
    g.add_argument("--bond-max", type=float, default=1.70)
    g.add_argument("--angle-min", type=float, default=95.0)
    g.add_argument("--angle-max", type=float, default=165.0)
    g.add_argument("--angle-sum-min", type=float, default=335.0)
    g.add_argument("--nonbond-min", type=float, default=1.95)
    g.add_argument("--u-clip", type=float, default=5.0)
    g.add_argument("--u-reject", type=float, default=0.0)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)

    files = collect_inputs(args.inputs)
    if not files:
        sys.exit("no CIF files found")
    os.makedirs(args.outdir, exist_ok=True)
    summary = os.path.join(args.outdir, "ztc_summary.csv")
    done = set()
    if os.path.exists(summary) and not args.overwrite:
        with open(summary) as fh:
            done = {r["name"] for r in csv.DictReader(fh)}
    todo = [f for f in files if os.path.splitext(os.path.basename(f))[0] not in done]
    if args.limit:
        todo = todo[:args.limit]
    if ndimage is None and args.percolation:
        print("note: scipy not found -> percolation filter disabled (pip install scipy)")
    print("%d input files, %d already done, %d to process" % (len(files), len(done), len(todo)))
    new = not os.path.exists(summary) or args.overwrite
    fh = open(summary, "w" if new else "a", newline="")
    wr = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
    if new:
        wr.writeheader()
    jobs = [(f, args) for f in todo]
    t0 = time.time()

    def report(k, res, lines):
        if args.workers > 1:
            for m in lines:
                print(m)
        elif args.verbose:
            for m in lines:
                if m.startswith("Traceback"):
                    print(m)
        wr.writerow(res)
        fh.flush()
        print("[%d/%d] %-12s %-8s C=%-5s C/T=%-6s sp2=%-6s rings5/6/7/8=%s/%s/%s/%s Di=%s %s %ss %s" % (
            k, len(jobs), res["name"], res["status"], res["n_C"], res["C_per_T"], res["frac_sp2"],
            res["rings_5"], res["rings_6"], res["rings_7"], res["rings_8"], res["Di_A"],
            res["flag"], res["seconds"], res["message"]), flush=True)

    if args.workers > 1:
        import multiprocessing as mp
        with mp.Pool(args.workers) as pool:
            for k, (res, lines) in enumerate(pool.imap_unordered(_worker, jobs), 1):
                report(k, res, lines)
    else:
        for k, job in enumerate(jobs, 1):
            res, lines = _worker(job)
            report(k, res, lines)
    fh.close()
    print("finished in %.1f min; summary: %s" % ((time.time() - t0) / 60, summary))


if __name__ == "__main__":
    main()
