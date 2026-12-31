# SPDX-License-Identifier: MIT
"""Publication-ready 2D scientific plotting helpers (optional matplotlib)."""

from __future__ import annotations

from typing import Any


def _require_mpl():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "fastatoms.viz plotting functions require matplotlib (`pip install matplotlib`)"
        ) from exc
    return plt


def plot_phonon_bands(
    fat_bands: dict[str, Any],
    dos: Any | None = None,
    color_by: str | None = None,
    highlight_imaginary: bool = True,
    ax: Any | None = None,
):
    """Plot phonon dispersion curves (with optional aligned DOS & fat-band weights)."""
    import numpy as np

    plt = _require_mpl()
    distances = np.asarray(fat_bands["distances"], dtype=float)
    freqs = np.asarray(fat_bands["frequencies_thz"], dtype=float)
    labels = list(fat_bands.get("labels", []))

    if ax is None:
        if dos is not None:
            fig, (ax_band, ax_dos) = plt.subplots(
                1, 2, figsize=(8.5, 4.5), sharey=True, gridspec_kw={"width_ratios": [3, 1]}
            )
        else:
            fig, ax_band = plt.subplots(figsize=(6.5, 4.5))
            ax_dos = None
    else:
        ax_band = ax
        fig = ax.figure
        ax_dos = None

    weights = None
    if color_by == "longitudinal" and "longitudinal_weight" in fat_bands:
        weights = np.asarray(fat_bands["longitudinal_weight"], dtype=float)
    elif color_by == "out_of_plane" and "out_of_plane_weight" in fat_bands:
        weights = np.asarray(fat_bands["out_of_plane_weight"], dtype=float)
    elif color_by == "chirality" and "chirality_z_hbar" in fat_bands:
        weights = np.asarray(fat_bands["chirality_z_hbar"], dtype=float)
    elif color_by and "species_weights" in fat_bands and color_by in fat_bands["species_weights"]:
        weights = np.asarray(fat_bands["species_weights"][color_by], dtype=float)

    nb = freqs.shape[1]
    for b in range(nb):
        y = freqs[:, b]
        if highlight_imaginary and np.any(y < -1e-4):
            ax_band.plot(distances, y, color="#e11d48", ls="--", lw=1.4)
        else:
            ax_band.plot(distances, y, color="#1d4ed8", lw=1.4)
        if weights is not None:
            sc = ax_band.scatter(
                distances,
                y,
                c=weights[:, b],
                s=12.0 + 28.0 * np.abs(weights[:, b]),
                cmap="coolwarm" if color_by == "chirality" else "viridis",
                zorder=3,
            )
            if b == 0:
                fig.colorbar(sc, ax=ax_band, label=color_by)

    ax_band.axhline(0.0, color="#64748b", lw=0.8, ls=":")
    ticks, tlabels = [], []
    for i, lbl in enumerate(labels):
        if lbl:
            ticks.append(distances[i])
            tlabels.append(r"$\Gamma$" if lbl == "G" else lbl)
            ax_band.axvline(distances[i], color="#cbd5e1", lw=0.8)
    if ticks:
        ax_band.set_xticks(ticks)
        ax_band.set_xticklabels(tlabels)
    ax_band.set_xlim(float(distances[0]), float(distances[-1]))
    ax_band.set_ylabel("Frequency (THz)")
    ax_band.set_title("Phonon Dispersion")

    if ax_dos is not None and dos is not None:
        dos_f = np.asarray(dos["frequencies"] if isinstance(dos, dict) else dos.frequencies)
        dos_t = np.asarray(dos["total_dos"] if isinstance(dos, dict) else dos.total_dos)
        ax_dos.plot(dos_t, dos_f, color="#0f172a", lw=1.5)
        ax_dos.fill_betweenx(dos_f, 0.0, dos_t, color="#93c5fd", alpha=0.45)
        ax_dos.set_xlabel("DOS")
        ax_dos.set_xlim(left=0.0)
        fig.tight_layout()
        return fig, (ax_band, ax_dos)

    fig.tight_layout()
    return fig, ax_band


def plot_electronic_bands(
    band_structure: Any,
    distances: Any | None = None,
    labels: Any | None = None,
    dos: Any | None = None,
    ax: Any | None = None,
):
    """Plot spin-resolved electronic band structure shifted to Fermi level."""
    import numpy as np

    plt = _require_mpl()
    shifted = band_structure.shifted()
    nk = shifted.nkpoints
    nb = shifted.nbands
    nspins = shifted.nspins
    x = np.arange(nk, dtype=float) if distances is None else np.asarray(distances, dtype=float)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
    else:
        fig = ax.figure

    colors = ["#1d4ed8", "#dc2626"]
    for s in range(nspins):
        for b in range(nb):
            y = np.asarray(shifted.band(s, b), dtype=float)
            ax.plot(x, y, color=colors[s % 2], lw=1.3, ls="-" if s == 0 else "--")
    ax.axhline(0.0, color="#64748b", lw=0.9, ls="--")
    if labels is not None:
        ticks, tlabels = [], []
        for i, lbl in enumerate(labels):
            if lbl:
                ticks.append(x[i])
                tlabels.append(r"$\Gamma$" if lbl == "G" else lbl)
                ax.axvline(x[i], color="#cbd5e1", lw=0.8)
        if ticks:
            ax.set_xticks(ticks)
            ax.set_xticklabels(tlabels)
    ax.set_ylabel(r"$E - E_F$ (eV)")
    ax.set_title("Electronic Band Structure")
    fig.tight_layout()
    return fig, ax


def plot_neb(profile: Any, samples: int = 201, ax: Any | None = None):
    """Plot cubic-Hermite NEB minimum-energy path with barrier annotations."""
    import numpy as np

    plt = _require_mpl()
    s, e = profile.hermite_spline(samples)
    s_pts = np.asarray(profile.distances, dtype=float)
    e_pts = np.asarray(profile.energies, dtype=float)
    e0 = float(e_pts[0])

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
    else:
        fig = ax.figure

    ax.plot(s, np.asarray(e) - e0, color="#0284c7", lw=2.0, label="Hermite spline")
    ax.scatter(s_pts, e_pts - e0, color="#0f172a", zorder=4, label="NEB images")
    s_sad, e_sad = profile.hermite_saddle()
    ax.scatter([s_sad], [e_sad - e0], color="#e11d48", s=65, zorder=5, label=f"Saddle ({e_sad - e0:.4f} eV)")
    ax.set_xlabel(r"Reaction coordinate ($\AA$)")
    ax.set_ylabel(r"Relative energy (eV)")
    ax.set_title(
        f"NEB MEP (fwd={profile.forward_barrier:.4f} eV, rev={profile.reverse_barrier:.4f} eV)"
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig, ax


def plot_md_dashboard(result: Any):
    """4-panel MD thermodynamic dashboard: T(t), P(t), E_pot/E_kin, and conserved H."""
    import numpy as np

    plt = _require_mpl()
    hist = result.history
    t = np.array([getattr(s, "time", getattr(s, "time_fs", 0.0)) for s in hist], dtype=float)
    temp = np.array([s.temperature for s in hist], dtype=float)
    press = np.array([s.pressure for s in hist], dtype=float)
    epot = np.array([s.potential_energy for s in hist], dtype=float)
    ekin = np.array([s.kinetic_energy for s in hist], dtype=float)
    hcons = np.array([s.conserved_energy for s in hist], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2), sharex=True)
    axes[0, 0].plot(t, temp, color="#ea580c", lw=1.3)
    axes[0, 0].set_ylabel("Temperature (K)")
    axes[0, 1].plot(t, press, color="#2563eb", lw=1.3)
    axes[0, 1].set_ylabel("Pressure (eV/A^3)")
    axes[1, 0].plot(t, epot, label="E_pot", color="#0f766e", lw=1.3)
    axes[1, 0].plot(t, ekin, label="E_kin", color="#9333ea", lw=1.3)
    axes[1, 0].legend(frameon=False)
    axes[1, 0].set_ylabel("Energy (eV)")
    axes[1, 0].set_xlabel("Time (fs)")
    axes[1, 1].plot(t, hcons - hcons[0], color="#334155", lw=1.3)
    axes[1, 1].set_ylabel("Delta H_conserved (eV)")
    axes[1, 1].set_xlabel("Time (fs)")
    fig.suptitle("FastAtoms MD Thermodynamic Dashboard")
    fig.tight_layout()
    return fig, axes


def plot_analysis(
    *,
    rdf: Any | None = None,
    sq: Any | None = None,
    xrd: dict[str, Any] | None = None,
    neutron: dict[str, Any] | None = None,
    msd: dict[str, Any] | None = None,
    vdos: dict[str, Any] | None = None,
    ax: Any | None = None,
):
    """Plot RDF, S(q), powder XRD, magnetic neutron diffraction, MSD, or VDOS."""
    plt = _require_mpl()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
    else:
        fig = ax.figure

    if rdf is not None:
        ax.plot(rdf.r, rdf.g, color="#0284c7", lw=1.6)
        ax.axhline(1.0, color="#94a3b8", ls=":")
        ax.set_xlabel(r"r ($\AA$)")
        ax.set_ylabel("g(r)")
    elif sq is not None:
        ax.plot(sq.q, sq.s, color="#7c3aed", lw=1.6)
        ax.set_xlabel(r"q ($\AA^{-1}$)")
        ax.set_ylabel("S(q)")
    elif xrd is not None:
        ax.vlines(xrd["two_theta_deg"], 0.0, xrd["intensities"], color="#0f172a", lw=1.6)
        ax.set_xlabel(r"$2\theta$ (deg)")
        ax.set_ylabel("Intensity (a.u.)")
    elif neutron is not None:
        ax.vlines(
            neutron["two_theta_deg"], 0.0, neutron["nuclear_intensities"], color="#1e293b", lw=1.5, label="Nuclear"
        )
        ax.vlines(
            neutron["two_theta_deg"], 0.0, neutron["magnetic_intensities"], color="#dc2626", lw=1.8, label="Magnetic"
        )
        ax.legend(frameon=False)
        ax.set_xlabel(r"$2\theta$ (deg)")
        ax.set_ylabel("Intensity (a.u.)")
    elif msd is not None:
        ax.plot(msd["times_fs"], msd["msd_a2"], color="#059669", lw=1.8)
        ax.set_xlabel("Lag time (fs)")
        ax.set_ylabel(r"MSD ($\AA^2$)")
    elif vdos is not None:
        ax.plot(vdos["frequencies_thz"], vdos["vdos"], color="#2563eb", lw=1.6)
        ax.set_xlabel("Frequency (THz)")
        ax.set_ylabel("VDOS (a.u.)")
    else:
        raise ValueError("plot_analysis: supply one of rdf, sq, xrd, neutron, msd, or vdos")

    fig.tight_layout()
    return fig, ax


def plot_fes(
    grid: Any,
    free_energy: Any,
    grid_y: Any | None = None,
    xlabel: str = "Collective Variable",
    ylabel: str = "Free Energy (eV)",
    ax: Any | None = None,
):
    """Plot 1D Free Energy Surface curve or 2D FES filled contour map."""
    import numpy as np

    plt = _require_mpl()
    x = np.asarray(grid, dtype=float)
    f = np.asarray(free_energy, dtype=float)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
    else:
        fig = ax.figure

    if grid_y is not None or f.ndim == 2:
        y = np.asarray(grid_y, dtype=float) if grid_y is not None else np.arange(f.shape[0], dtype=float)
        cf = ax.contourf(x, y, f - np.nanmin(f), levels=20, cmap="viridis")
        fig.colorbar(cf, ax=ax, label="Free Energy (eV)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title("2D Free Energy Surface")
    else:
        ax.plot(x, f - np.nanmin(f), color="#0284c7", lw=2.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title("1D Free Energy Surface")

    fig.tight_layout()
    return fig, ax
