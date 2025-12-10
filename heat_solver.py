#!/usr/bin/env python3
"""
heat_solver.py
Run the 1‑D heat equation from the terminal:

    python heat_solver.py --L 1.0 --Nx 80 --alpha 1e-3 \
        --T 0.5 --dt 1e-4 --ic gaussian --plot

All arguments are optional; sensible defaults are provided.
"""
import argparse
import sys

import numpy as np
import matplotlib.pyplot as plt


def solve_heat_eq(L, Nx, T, dt, alpha,
                  u0_func,
                  bc_left=0.0, bc_right=0.0):
    """Explicit FTCS solver. Returns (x, u) where u[t_idx, x_idx]."""
    dx = L / (Nx + 1)                # interior spacing
    x  = np.linspace(0, L, Nx + 2)   # include boundaries

    r = alpha * dt / dx**2
    if r > 0.5:
        raise ValueError(
            f"Unstable: alpha*dt/dx² = {r:.3f} > 0.5 (reduce dt or increase Nx)")

    Nt = int(np.ceil(T / dt))
    u = np.empty((Nt + 1, Nx + 2))
    u[0, :] = u0_func(x)
    u[0, 0] = bc_left
    u[0, -1] = bc_right

    for n in range(Nt):
        u[n + 1, 1:-1] = u[n, 1:-1] + r * (
            u[n, 2:] - 2 * u[n, 1:-1] + u[n, :-2])
        u[n + 1, 0] = bc_left
        u[n + 1, -1] = bc_right

    return x, u


def ic_gaussian(x, L):
    """Gaussian bump centred at L/2."""
    return np.exp(-200 * (x - L / 2) ** 2)


def ic_sine(x, L):
    """Sinusoidal mode that satisfies homogeneous Dirichlet BCs."""
    return np.sin(np.pi * x / L)


def parse_args():
    p = argparse.ArgumentParser(
        description="Solve u_t = α u_xx on [0, L] with Dirichlet BCs.")
    p.add_argument("--L", type=float, default=1.0,
                   help="Domain length (default: 1.0)")
    p.add_argument("--Nx", type=int, default=50,
                   help="Number of interior grid points (default: 50)")
    p.add_argument("--alpha", type=float, default=1e-3,
                   help="Thermal diffusivity (default: 1e‑3)")
    p.add_argument("--T", type=float, default=0.5,
                   help="Final simulation time (default: 0.5)")
    p.add_argument("--dt", type=float, default=None,
                   help="Time step. If omitted, dt = 0.4*dx²/α (stable).")
    p.add_argument("--bc_left", type=float, default=0.0,
                   help="Dirichlet value at x=0 (default: 0)")
    p.add_argument("--bc_right", type=float, default=0.0,
                   help="Dirichlet value at x=L (default: 0)")
    p.add_argument("--ic", choices=["gaussian", "sine"], default="gaussian",
                   help="Initial condition (default: gaussian)")
    p.add_argument("--plot", action="store_true",
                   help="Show an animated plot of the solution")
    p.add_argument("--out", type=str, default=None,
                   help="File name to save final temperature (npz). "
                        "If omitted, data are printed to stdout.")
    return p.parse_args()


def main():
    args = parse_args()

    # 1) spatial step & safe dt if not supplied
    dx = args.L / (args.Nx + 1)
    dt = args.dt if args.dt is not None else 0.4 * dx**2 / args.alpha

    # 2) choose initial condition
    if args.ic == "gaussian":
        u0 = lambda x: ic_gaussian(x, args.L)
    else:  # sine
        u0 = lambda x: ic_sine(x, args.L)

    # 3) run the solver
    try:
        x, u = solve_heat_eq(args.L, args.Nx, args.T, dt, args.alpha,
                             u0, args.bc_left, args.bc_right)
    except ValueError as e:
        sys.exit(f"Error: {e}")

    # 4) output
    final = u[-1]                     # temperature at t = T
    if args.out:
        np.savez(args.out, x=x, u=final, t=args.T)
        print(f"Saved final state to '{args.out}.npz'")
    else:
        # print a compact table: x   u(x,T)
        print(f"{'x':>12} {'u(x,T)':>12}")
        for xi, ui in zip(x, final):
            print(f"{xi:12.6f} {ui:12.6e}")

    # 5) optional animation
    if args.plot:
        Nt = u.shape[0] - 1
        fig, ax = plt.subplots()
        line, = ax.plot(x, u[0], lw=2)
        ax.set_xlabel('x')
        ax.set_ylabel('u(x,t)')
        ax.set_title(f't = 0.0')
        ax.set_xlim(0, args.L)
        ax.set_ylim(np.min(u), np.max(u))

        def animate(i):
            line.set_ydata(u[i])
            ax.set_title(f't = {i * dt:.3f}')
            return line,

        from matplotlib import animation
        anim = animation.FuncAnimation(fig, animate,
                                       frames=Nt + 1, interval=30, blit=True)
        plt.show()


if __name__ == "__main__":
    main()