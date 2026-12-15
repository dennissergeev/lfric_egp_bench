"""Common objects in the lfric_hj_bench_code project."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal

import cartopy.crs as ccrs
import f90nml
import iris
import matplotlib.colors as mcol
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import paths
from aeolus.const import init_const
from aeolus.const.const import ConstContainer
from aeolus.coord import ensure_bounds, interp_cube_from_height_to_pressure_levels
from aeolus.lfric import (
    add_equally_spaced_height_coord,
    fix_time_coord,
    load_lfric_raw,
)
from aeolus.model import lfric, um
from cartopy.util import add_cyclic_point
from cartopy.vector_transform import vector_scalar_to_grid
from iris.coord_systems import GeogCS
from iris.coords import AuxCoord, DimCoord
from iris.cube import Cube
from iris.exceptions import CoordinateNotFoundError as CoNotFound
from iris.experimental import stratify
from iris.fileformats.pp import EARTH_RADIUS
from iris.util import new_axis, promote_aux_coord_to_dim_coord
from matplotlib.axes import Axes
from matplotlib.layout_engine import PlaceHolderLayoutEngine
from matplotlib.ticker import FuncFormatter

PROJECT = "lfric_egp_bench"
TIME_ORIGIN = "2000-01-01 00:00:00"
PA_TO_BAR = 1e-5
# Length of the averaging period at the end of the runs (days). The output is written
# every 10 days.
N_DAYS_MEAN = 200
N_DAYS_MEAN_CUBED_SPHERE = 1  # near-snapshots of native output
# Diagnostic files written by XIOS on the regular lat-lon grid
LATLON_GLOB = "lfric_diag_latlon*.nc"
# Levels of $\sigma_p=p/p_s$, close to the table A1 in Mayne et al. (2014)
SIGMA_LEVELS = np.linspace(1, 0.01, 34)
# Latitude and longitude (-180...180) axis ticks
LAT_TICKS = np.arange(-90, 91, 30)
LON_TICKS = np.arange(-180, 181, 60)
# Line style of the reference lines marking the target pressure and mean period
KW_REF_LINE = {"color": "k", "lw": 1, "ls": "--", "dash_capstyle": "round"}
# Colour maps used consistently across the plotting scripts
CMAPS = {
    "temp": "plasma",  # air temperature
    "u": "RdYlBu_r",  # eastward (zonal) wind
    "w": "PuOr_r",  # upward (vertical) wind
    "vort": "seismic",  # vertical vorticity
    "diff": "coolwarm",  # differences between experiments; alternative: cm.roma_r
}
# Global attributes common to all netCDF files written by the project scripts
GLOBAL_ATTRS = {
    "project": PROJECT,
    "creator_name": "Denis E. Sergeev",
    "creator_email": "denis.sergeev@bristol.ac.uk",
    "creator_institution": "University of Bristol",
    "institution": "University of Bristol",
    "source": "LFRic atmosphere model (lfric_atm)",
    "coverage_content_type": "modelResult",
}

# Diagnostics missing from the standard aeolus model container
lfric.w = "w_in_w3"  # type: ignore
lfric.dt_force = "temperature_increment_from_external_forcing"  # type: ignore
um.dt_force = "m01s53i181"  # type: ignore
lfric.du_force = "eastward_wind_increment_from_external_forcing"  # type: ignore
um.du_force = "m01s13i385"  # type: ignore
lfric.dv_force = "northward_wind_increment_from_external_forcing"  # type: ignore
um.dv_force = "m01s13i386"  # type: ignore
lfric.dw_force = "vertical_air_velocity_increment_from_external_forcing"  # type: ignore
um.dw_force = "none"  # type: ignore


@dataclass
class InternalFlux:
    """Internal flux specification in RT experiments."""

    value: float = 5.670367
    decorr_timescale: float = 100000.0
    wavenumber: int = 20
    method: Literal["uniform", "non_uniform", "random_harmonics"] = "uniform"
    heating_amplitude: float = 0.0
    scale_heights: float = 1.0


@dataclass
class Experiment:
    """Experiment details."""

    title: str
    const: ConstContainer
    group: str
    label: str
    run_length: int
    timestep: float  # seconds
    resolution: str  # e.g. 'C48' or '144x90'
    n_levels: int  # number of layers
    n_radstep: int | None = None  # number of radiative calls per time step
    stretch_factor: float = 1.0  # 1 is no stretching
    target_lon: float = 0.0  # focus of stretching
    substellar_lon: float = 0.0  # longitude of the substellar point (deg)
    category: str = ""
    internal_flux: InternalFlux | None = None
    kw_plt: dict = field(default_factory=dict)


SHJ_BASE = Experiment(
    title="C48 L32 (control)",
    const=init_const("shj", directory=paths.const),
    group="shj",
    label="c48_l32",
    run_length=1200,
    timestep=1200,
    resolution="C48",
    n_levels=32,
    category="tf",
    internal_flux=None,
    kw_plt={"color": "C0", "linewidth": 1.5},
)

DHJ_BASE = Experiment(
    title="C48 (control)",
    const=init_const("dhj", directory=paths.const),
    group="dhj",
    label="c48_l66",
    run_length=1200,
    timestep=45,
    resolution="C48",
    n_levels=66,
    category="tf",
    internal_flux=None,
    kw_plt={"color": "C0", "linewidth": 1.5},
)

HD209_BASE = Experiment(
    title="HD 209458b",
    const=init_const("hd209458b", directory=paths.const),
    group="hd209",
    label="base",
    substellar_lon=180.0,
    run_length=1200,
    timestep=30,
    n_radstep=4,
    resolution="C48",
    n_levels=66,
    category="rt",
    internal_flux=InternalFlux(),
    kw_plt={"color": "C0", "linewidth": 1.5},
)


EXPERIMENTS = {
    # SHJ
    "shj_c48_l32": replace(SHJ_BASE),
    "shj_c24_l32": replace(
        SHJ_BASE,
        title="C24 L32",
        label="c24_l32",
        resolution="C24",
        timestep=2400,
        kw_plt={"color": "C1"},
    ),
    "shj_c96_l32": replace(
        SHJ_BASE,
        title="C96 L32",
        label="c96_l32",
        resolution="C96",
        timestep=600,
        kw_plt={"color": "C2"},
    ),
    "shj_c48_l16": replace(
        SHJ_BASE,
        title="C48 L16",
        label="c48_l16",
        n_levels=16,
        kw_plt={"color": "C3"},
    ),
    "shj_c48_l64": replace(
        SHJ_BASE,
        title="C48 L64",
        label="c48_l64",
        n_levels=64,
        kw_plt={"color": "C4"},
    ),
    # DHJ
    "dhj_c48_l66": replace(DHJ_BASE),
    "dhj_c24_l66": replace(
        DHJ_BASE,
        title="C24",
        label="c24_l66",
        resolution="C24",
        timestep=75,
        kw_plt={"color": "C1"},
    ),
    "dhj_c96_l66": replace(
        DHJ_BASE,
        title="C96",
        label="c96_l66",
        resolution="C96",
        timestep=30,
        kw_plt={"color": "C2"},
    ),
    "dhj_c48_l66_s0p5_m90": replace(
        DHJ_BASE,
        group="dhj_s",
        title=r"C48, x2 stretch@$90^oW$",
        label="c48_s0p5_m90",
        stretch_factor=0.5,
        target_lon=-90,
        kw_plt={"color": "C3", "linestyle": "dashed", "dash_capstyle": "round"},
    ),
    "dhj_c48_l66_s0p5_p90": replace(
        DHJ_BASE,
        group="dhj_s",
        title=r"C48, x2 stretch@$90^oE$",
        label="c48_s0p5_p90",
        stretch_factor=0.5,
        target_lon=90,
        kw_plt={"color": "C4", "linestyle": "dashed", "dash_capstyle": "round"},
    ),
    # hd209
    # "hd209_dt30_nrad3": replace(HD209_BASE, label="dt30_nrad3", n_radstep=3),
    "hd209_base": replace(HD209_BASE),
    # "hd209_dt30_nrad5": replace(HD209_BASE, label="dt30_nrad5", n_radstep=5),
    "hd209_t300k": replace(
        HD209_BASE, label="t300k", internal_flux=InternalFlux(value=459.299727)
    ),
    "hd209_t500k": replace(
        HD209_BASE, label="t500k", internal_flux=InternalFlux(value=3543.979375)
    ),
    # "hd209_rand_t100k_nf20_tau1e5": replace(
    #     HD209_BASE,
    #     label="rand_t100k_nf20_tau1e5",
    #     internal_flux=InternalFlux(method="random_harmonics"),
    # ),
    # "hd209_rand_t300k_nf20_tau1e5": replace(
    #     HD209_BASE,
    #     label="rand_t300k_nf20_tau1e5",
    #     internal_flux=InternalFlux(method="random_harmonics", value=459.299727),
    # ),
    # "hd209_rand_t100k_nf20_tau1e5_amp5e-5": replace(
    #     HD209_BASE,
    #     label="rand_t100k_nf20_tau1e5_amp5e-5",
    #     internal_flux=InternalFlux(method="random_harmonics", heating_amplitude=5e-5),
    # ),
    # "hd209_rand_t100k_nf20_tau1e5_amp5e-5_sclht4": replace(
    #     HD209_BASE,
    #     label="rand_t100k_nf20_tau1e5_amp5e-5_sclht4",
    #     internal_flux=InternalFlux(
    #         method="random_harmonics", heating_amplitude=5e-5, scale_heights=4.0
    #     ),
    # ),
    # "hd209_rand_t100k_nf20_tau1e5_amp1e-3_sclht4": replace(
    #     HD209_BASE,
    #     label="rand_t100k_nf20_tau1e5_amp1e-3_sclht4",
    #     internal_flux=InternalFlux(
    #         method="random_harmonics", heating_amplitude=1e-3, scale_heights=4.0
    #     ),
    # ),
    "hd209_rand_t100k_nf20_tau1e5_amp1e-2_sclht6": replace(
        HD209_BASE,
        title="HD 209458b (Variable Internal Heat Flux)",
        group="hd209_rand",
        label="rand_t100k_nf20_tau1e5_amp1e-2_sclht6",
        internal_flux=InternalFlux(
            method="random_harmonics", heating_amplitude=1e-2, scale_heights=6.0
        ),
    ),
    # "hd209_base_c48_nrad4": replace(
    #     HD209_BASE,
    #     label="base_c48_nrad4",
    #     run_length=1200,
    # ),
    # "hd209_base_c48_nrad4_new": replace(
    #     HD209_BASE,
    #     label="base_c48_nrad4_new",
    #     run_length=12000,
    # ),
}

CTRL_EXPERIMENTS = {
    # Duplicates with an alias title
    "shj_ctrl": replace(SHJ_BASE, title="SHJ (Temperature Forcing)"),
    "dhj_ctrl": replace(DHJ_BASE, title="DHJ (Temperature Forcing)"),
    "hd209_ctrl": replace(HD209_BASE, title="HD 209458b (Radiative Transfer)"),
}


AWS_EXPERIMENTS = {
    # SHJ, 24x16 processors
    "aws_shj_arm": replace(
        SHJ_BASE,
        title="SHJ C48 L32 (ARM)",
        group="aws-test",
        label="u-dr932-arm-1200-24x16",
    ),
    "aws_shj_x86": replace(
        SHJ_BASE,
        title="SHJ C48 L32 (x86)",
        group="aws-test",
        label="u-dr932-x86-1200-24x16",
    ),
    # DHJ
    "aws_dhj_arm": replace(
        DHJ_BASE,
        title="DHJ C48 (ARM)",
        group="aws-test",
        label="u-dr932-dhj-arm",
        run_length=100,
        timestep=50,
    ),
    "aws_dhj_x86": replace(
        DHJ_BASE,
        title="DHJ C48 (x86)",
        group="aws-test",
        label="u-dr932-dhj-x86",
        run_length=100,
        timestep=50,
    ),
    "aws_dhj_x86_fmoff": replace(
        DHJ_BASE,
        title="DHJ C48 (x86, fast-math off)",
        group="aws-test",
        label="u-dr932-dhj-x86-fmoff",
        run_length=100,
        timestep=50,
    ),
}


@dataclass
class Group:
    """Details for a group of simulations."""

    title: str
    simulations: Iterable
    kw_plt: dict = field(default_factory=dict)


GROUPS = {
    "shj": Group(
        title="Shallow Hot Jupiter (Temperature Forcing)",
        simulations=[k for k, v in EXPERIMENTS.items() if v.group == "shj"],
    ),
    "dhj": Group(
        title="Deep Hot Jupiter (Temperature Forcing)",
        simulations=[k for k, v in EXPERIMENTS.items() if v.group == "dhj"],
    ),
    "dhj_s": Group(
        title="Deep Hot Jupiter (Temperature Forcing, Stretched Mesh)",
        simulations=[k for k, v in EXPERIMENTS.items() if v.group == "dhj_s"],
    ),
    "dhj_all": Group(
        title="Deep Hot Jupiter (Temperature Forcing)",
        simulations=[k for k, v in EXPERIMENTS.items() if v.group in ["dhj", "dhj_s"]],
    ),
    "shj_dhj_all": Group(
        title="Shallow & Deep Hot Jupiter (Temperature Forcing)",
        simulations=[
            k for k, v in EXPERIMENTS.items() if v.group in ["shj", "dhj", "dhj_s"]
        ],
    ),
    "hd209_all": Group(
        title="HD 209458b (Radiative Transfer)",
        simulations=[
            k for k, v in EXPERIMENTS.items() if v.group in ["hd209", "hd209_rand"]
        ],
    ),
    "hd209_final": Group(
        title="HD 209458b (Radiative Transfer)",
        simulations=["hd209_base", "hd209_rand_t100k_nf20_tau1e5_amp1e-2_sclht6"],
    ),
    "ctrl": Group(
        title="Control Experiments",
        simulations=[*CTRL_EXPERIMENTS.keys()],
    ),
    "tf": Group(
        title="Temperature Forcing",
        simulations=(k for k, v in EXPERIMENTS.items() if v.category == "tf"),
    ),
    "rt": Group(
        title="Radiative Transfer",
        simulations=(k for k, v in EXPERIMENTS.items() if v.category == "rt"),
    ),
}


def exp_global_attrs(exp_key, experiments=EXPERIMENTS):
    """Global attributes of a netCDF file describing one experiment."""
    exp = experiments[exp_key]
    attrs = {
        **GLOBAL_ATTRS,
        "name": exp_key,
        "group": exp.group,
        "label": exp.label,
        "resolution": exp.resolution,
        "n_levels": exp.n_levels,
        "timestep_s": exp.timestep,
        "run_length_days": exp.run_length,
        "stretch_factor": exp.stretch_factor,
        "target_lon": exp.target_lon,
        "date_created": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
    }
    if exp.internal_flux is not None:
        for key, value in vars(exp.internal_flux).items():
            attrs[f"internal_flux_{key}"] = value
    return attrs


def camembert_days_to_save(exp_label):
    """Give a list of days for the CAMEMBERT output."""
    every_50 = [*range(0, EXPERIMENTS[exp_label].run_length + 1, 50)]
    return (every_50[0:-21:20] + every_50[-21:])[1:]


@dataclass
class Diag:
    """Diagnostics to be plotted."""

    title: str
    units: str
    recipe: Callable
    method: str = "pcolormesh"
    cnorm: bool = False
    kw_plt: dict = field(default_factory=dict)


def contour_levels(vmin, vmax, n=7):
    """About `n` nicely rounded levels within [`vmin`, `vmax`]."""
    levels = mticker.MaxNLocator(nbins=max(n, 1)).tick_values(vmin, vmax)
    return levels[(levels >= vmin) & (levels <= vmax)]


def common_kw_plt(diag, cubes, n_contours=7):
    """Colour normalisation and contour levels shared by all experiment panels.

    If `diag.cnorm`, the colours are centred on 0: if both `vmin` and `vmax` are set
    in `diag.kw_plt`, they are used with `TwoSlopeNorm`; otherwise the limits are
    symmetric about 0 (e.g. `vmin = -vmax` if only `vmax` is set).
    Discrete colours can be set by `levels` in `diag.kw_plt`.

    Returns
    -------
    kw_plt: dict
        Keyword arguments for the shaded plot.
    levels: numpy.ndarray
        Levels of the contour lines.
    """
    kw = {"rasterized": True, **diag.kw_plt}
    vmin, vmax = kw.pop("vmin", None), kw.pop("vmax", None)
    if "levels" in kw:
        levels = np.asarray(kw.pop("levels"))
        kw["norm"] = mcol.BoundaryNorm(
            levels, ncolors=plt.get_cmap(kw.get("cmap")).N, extend="both"
        )
        return kw, levels
    if diag.cnorm and vmin is not None and vmax is not None:
        if not vmin < 0 < vmax:
            raise ValueError(f"{diag.title}: cnorm=True needs vmin < 0 < vmax")
        kw["norm"] = mcol.TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)
        # Contours on either side of 0, so that both halves are equally resolved
        n_half = (n_contours + 1) // 2
        levels = np.union1d(
            contour_levels(vmin, 0, n_half), contour_levels(0, vmax, n_half)
        )
        return kw, levels
    if diag.cnorm:
        # Symmetric limits for diverging colour maps
        if vmax is None:
            vmax = (
                -vmin
                if vmin is not None
                else max(float(abs(c.data).max()) for c in cubes)
            )
        vmin = -vmax
    else:
        if vmin is None:
            vmin = min(float(c.data.min()) for c in cubes)
        if vmax is None:
            vmax = max(float(c.data.max()) for c in cubes)
    kw["norm"] = mcol.Normalize(vmin=vmin, vmax=vmax)
    return kw, contour_levels(vmin, vmax, n_contours)


def freeze_layout(fig, n_draws=3):
    """
    Apply the layout of a figure and switch the layout engine off.

    After this, the axes can be moved by hand. Nothing is done if the layout
    has already been frozen.

    Parameters
    ----------
    fig: matplotlib.figure.Figure
        Figure with a layout engine.
    n_draws: int, optional
        Number of draws to let the layout settle (it depends on the previous one,
        e.g. through cartopy gridline labels).
    """
    if isinstance(fig.get_layout_engine(), PlaceHolderLayoutEngine):
        return
    for _ in range(n_draws):
        fig.canvas.draw()
    fig.set_layout_engine("none")


def centre_bottom_row(axs, ncols):
    """
    Centre the bottom row of a grid of panels, if it is not full.

    This freezes the figure layout, so it should be called after everything has
    been added to the figure. The size of the panels does not change.

    Parameters
    ----------
    axs: sequence of matplotlib.axes.Axes
        Axes of equal size, row by row, without the unused ones.
    ncols: int
        Number of columns in the grid.
    """
    n_last = len(axs) % ncols
    if len(axs) <= ncols or n_last == 0:
        return
    freeze_layout(axs[0].figure)
    col_step = axs[1].get_position().x0 - axs[0].get_position().x0
    shift = 0.5 * (ncols - n_last) * col_step
    for ax in axs[-n_last:]:
        ax.set_position(ax.get_position().translated(shift, 0))


def align_cbar_with_axes(cbar, axs, n_draws=3):
    """
    Freeze the figure layout and make a colour bar as tall as a group of axes.

    With fixed-aspect axes (e.g. maps), the layout engines do not make colour bars
    in their own gridspec cells as tall as the axes. This draws the figure to
    apply the layout, switches the layout engine off, so that the positions do not
    change any more, and stretches the colour bar, including its extensions,
    to the vertical extent of the axes.

    Parameters
    ----------
    cbar: matplotlib.colorbar.Colorbar
        Vertical colour bar.
    axs: sequence of matplotlib.axes.Axes
        Axes to align the colour bar with.
    n_draws: int, optional
        Number of draws to let the layout settle (it depends on the previous one,
        e.g. through cartopy gridline labels).
    """
    fig = cbar.ax.figure
    freeze_layout(fig, n_draws)
    y0 = min(ax.get_position().y0 for ax in axs)
    y1 = max(ax.get_position().y1 for ax in axs)
    # The position includes the extensions: the colour bar is shrunk to fit them
    pos = cbar.ax.get_position()
    cbar.ax.set_position([pos.x0, y0, pos.width, y1 - y0])


def setup_pressure_axis(ax, lim=None, *, linear=False, label="Pressure [bar]"):
    """Make the y axis a pressure axis increasing downwards, log by default.

    `lim` is the (min, max) pressure range, applied top-down.
    """
    ax.set_ylabel(label)
    ax.set_yscale("linear" if linear else "log")
    if lim is None:
        ax.invert_yaxis()
    else:
        ax.set_ylim(max(lim), min(lim))


_BAR_PREFIXES = {-6: "µ", -3: "m", 0: "", 3: "k", 6: "M"}


def pres_level_str(pres_pa, *, prefix=True, fmt="{:g}"):
    """Format a pressure level given in Pa as a human-readable string in bar.

    With `prefix`, pick an SI prefix (µbar, mbar, bar, kbar, Mbar) so that the
    number lies in [1, 1000), e.g. 1e2 Pa -> "1 mbar", 2.5e6 Pa -> "25 bar".
    Otherwise, always use bar, e.g. 1e2 Pa -> "0.001 bar".
    """
    pres_bar = pres_pa * PA_TO_BAR
    if not prefix or pres_bar == 0:
        return f"{fmt.format(pres_bar)} bar"
    exp3 = int(np.floor(np.log10(abs(pres_bar)) / 3) * 3)
    exp3 = min(max(exp3, min(_BAR_PREFIXES)), max(_BAR_PREFIXES))
    value = pres_bar / 10**exp3
    return f"{fmt.format(round(value, 10))} {_BAR_PREFIXES[exp3]}bar"


def setup_latitude_axis(ax, which="y"):
    """Label and limit a latitude axis."""
    getattr(ax, f"set_{which}label")("Latitude [deg]")
    getattr(ax, f"set_{which}lim")(-90, 90)


def setup_longitude_axis(ax, which="x", pm180=False):
    """Label and limit a longitude axis, to -180...180 if `pm180` or 0...360."""
    getattr(ax, f"set_{which}label")("Longitude [deg]")
    getattr(ax, f"set_{which}lim")(*((-180, 180) if pm180 else (0, 360)))


def format_lon(lon, _pos=None):
    """Format a longitude (deg) within -180...180 as e.g. 60°W, 0° or 180°."""
    suffix = "" if lon == 0 or abs(lon) == 180 else "E" if lon > 0 else "W"
    return f"{abs(lon):.0f}°{suffix}"


def format_lat(lat, _pos=None):
    """Format a latitude (deg) as e.g. 30°S, 0° or 60°N."""
    suffix = "" if lat == 0 else "N" if lat > 0 else "S"
    return f"{abs(lat):.0f}°{suffix}"


def setup_map(ax, xlabel="Longitude [deg]", *, lon_labels=True, lat_labels=True):
    """Make a cartopy map global and add labelled gridlines, as small as possible.

    Set `xlabel` to None to omit the longitude axis label.
    """
    ax.set_global()
    ax.gridlines(
        xlocs=LON_TICKS, ylocs=LAT_TICKS[1:-1], color="k", linewidth=0.25, alpha=0.5
    )
    if lon_labels:
        # Fewer labels than lines, to not overlap at the bottom of small maps
        ax.gridlines(
            xlocs=[-120, 0, 120],
            ylocs=[],
            draw_labels={"bottom": "x"},
            xformatter=FuncFormatter(format_lon),
            xlabel_style={"size": "x-small"},
            linewidth=0,
        )
    if lat_labels:
        # By hand, because cartopy drops some of the labels. The equator
        # is skipped, because its label would stick out the most.
        lon_edge = ax.projection.proj4_params.get("lon_0", 0) - 180
        for lat in LAT_TICKS[1:-1]:
            if lat != 0:
                ax.annotate(
                    format_lat(lat),
                    ax.projection.transform_point(lon_edge, lat, ccrs.PlateCarree()),
                    xytext=(-2, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize="x-small",
                )
    if xlabel:
        ax.annotate(
            xlabel,
            (0.5, 0),
            xycoords="axes fraction",
            xytext=(0, -14 if lon_labels else -3),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=plt.rcParams["axes.labelsize"],
        )


def plot_on_map(ax, lons, lats, data, method="pcolormesh", **kw_plt):
    """Plot data given on a global lat-lon grid on a cartopy map.

    `method` is the name of the plotting method of `ax`. Contours are closed
    at the edge of the map by repeating the first longitude.
    """
    if method in ("contour", "contourf"):
        data, lons = add_cyclic_point(data, coord=lons)
    return getattr(ax, method)(lons, lats, data, transform=ccrs.PlateCarree(), **kw_plt)


def stream_on_map(ax, u, v, model=lfric, regrid_shape=60, linewidth=None, **kw_plt):
    """
    Plot streamlines of the wind given on a lat-lon grid on a cartopy map.

    Cartopy takes the angle of a vector in degrees of longitude and latitude,
    so the zonal wind is first divided by cos(lat) to get the true direction
    on the map, while keeping the wind speed.
    The `streamplot()` of `GeoAxes` is bypassed, because it regrids the wind to
    a grid too coarse for a global map.

    `linewidth` is a number or an array on the grid of the wind.
    """
    lons, lats = (u.coord(i).points for i in (model.x, model.y))
    u_deg = u.data / np.cos(np.deg2rad(lats))[:, None]
    speed_deg = np.hypot(u_deg, v.data)
    # No wind: keep it zero instead of dividing by zero
    speed_ratio = np.hypot(u.data, v.data) / np.where(speed_deg == 0, 1, speed_deg)
    scalars = [] if linewidth is None or np.isscalar(linewidth) else [linewidth]
    x, y, u_map, v_map, *scalars = vector_scalar_to_grid(
        ccrs.PlateCarree(),
        ax.projection,
        regrid_shape,
        lons,
        lats,
        np.ma.filled(u_deg * speed_ratio, np.nan),
        np.ma.filled(v.data * speed_ratio, np.nan),
        *(np.ma.filled(i, np.nan) for i in scalars),
        target_extent=ax.get_extent(ax.projection),
    )
    if scalars:
        # There are no streamlines in the gaps, so the fill value does not matter
        linewidth = np.nan_to_num(np.ma.filled(scalars[0], np.nan))
    return Axes.streamplot(ax, x, y, u_map, v_map, linewidth=linewidth, **kw_plt)


def fill_slot_with_map(ax, ax_above, ax_right):
    """
    Freeze the figure layout and enlarge a map to fill its part of the figure.

    The layout engine reserves space for the axis labels of `ax_above`, which
    the map does not need. The map is stretched over that space, while its
    vertical extent is limited to that of `ax_right`.
    """
    fig = ax.figure
    # Keep the map and its labels from affecting the size of other panels
    ax.set_in_layout(False)
    freeze_layout(fig, n_draws=2)
    x0 = ax_above.get_tightbbox().transformed(fig.transFigure.inverted()).x0
    x1 = ax_above.get_position().x1
    pos = ax_right.get_position()
    ax.set_position([x0, pos.y0, x1 - x0, pos.height])
    ax.set_in_layout(True)


def interp_to_levels_of(cube, target, model=lfric):
    """Interpolate `cube` (e.g. air pressure) to the vertical levels of `target`.

    Used to get the pressure on the same grid as a diagnostic,
    just in case they are on different levels.
    """
    return cube.interpolate(
        [(model.z, target.coord(model.z).points)],
        iris.analysis.Linear(),  # type: ignore
    )


def interp_to_plev(cube, pres, level, model=lfric):
    """Interpolate `cube` to a pressure level (in the units of the `pres` cube)."""
    pres_on_levels = interp_to_levels_of(pres, cube, model=model)
    # The name of the new coordinate comes from the primary name of the cube
    pres_on_levels.rename(model.pres)
    return interp_cube_from_height_to_pressure_levels(
        cube, pres_on_levels, levels=[level], model=model
    )


def interp_to_sigma_levels(cube, pres, levels=SIGMA_LEVELS, model=lfric):
    """Interpolate `cube` to surfaces of $\\sigma_p=p/p_s$, extrapolating linearly.

    `pres` is the air pressure on the same horizontal grid and including the
    surface level (z=0), which gives the surface pressure $p_s$. The vertical
    dimension of the output is in the same position as in `cube`.
    """
    p_sfc = pres.extract(iris.Constraint(**{model.z: 0}))
    pres_on_levels = interp_to_levels_of(pres, cube, model=model)
    sigma_p = pres_on_levels.copy(data=pres_on_levels.data / p_sfc.data)
    sigma_p.units = "1"
    sigma_p.rename(model.s)
    return stratify.relevel(
        cube,
        sigma_p,
        levels,
        axis=model.z,
        interpolator=partial(
            stratify.stratify.interpolate,
            interpolation=stratify.stratify.INTERPOLATE_LINEAR,
            extrapolation=stratify.stratify.EXTRAPOLATE_LINEAR,
        ),
    )


def replace_z_coord(cube, remove_level_coord=False, inplace=False, model=lfric):
    """
    Replace levels coordinate with level_height.

    Parameters
    ----------
    cube: iris.cube.Cube
        Input cube.
    model: aeolus.model.Model, optional
        Model class with relevant coordinate names.

    Returns
    -------
    iris.cube.Cube
        Copy of the input cube with a new vertical coordinate.
    """
    if inplace:
        new_cube = cube
    else:
        new_cube = cube.copy()
    promote_aux_coord_to_dim_coord(new_cube, model.z)
    # Reset bounds for the new z coordinate
    new_cube.coord(model.z).bounds = None
    ensure_bounds(new_cube, coords=[model.z])
    # Remove the old levels coordinate
    if remove_level_coord:
        lev_coords = [
            i.name()
            for i in new_cube.coords()
            if i.name() in ["full_levels", "half_levels", "model_level_number"]
        ]
        for coord in lev_coords:
            try:
                new_cube.remove_coord(coord)
            except CoNotFound:
                pass
    if not inplace:
        return new_cube


def lfric_callback_uniform_height(cube, field, filename, model_top_height):
    """Callback function to apply multiple transformations."""
    fix_time_coord(cube, field, filename)
    add_equally_spaced_height_coord(
        cube, field, filename, model_top_height=model_top_height
    )
    try:
        replace_z_coord(cube, inplace=True, remove_level_coord=True, model=lfric)
    except CoNotFound:
        pass
    if cube.units == "ms-1":
        cube.units = "m s-1"


def file_end_date(fname):
    """End date of the output in a file named like `*_YYYYMMDD-YYYYMMDD.nc`."""
    return datetime.strptime(Path(fname).stem.split("_")[-1].split("-")[1], "%Y%m%d")


def load_exp_days(
    exp_key, start_day, end_day, file_glob=LATLON_GLOB, experiments=EXPERIMENTS
):
    """Load the output files of one experiment covering days `start_day`-`end_day`.

    Files are found in `data/lfric/<group>/<label>/`; a file is included if
    its end date is within (`start_day`, `end_day`].
    """
    exp = experiments[exp_key]
    fnames = sorted((paths.data_work / "lfric" / exp.group / exp.label).glob(file_glob))
    if not fnames:
        raise FileNotFoundError(f"No {file_glob} files found for {exp_key}")
    origin = datetime.strptime(TIME_ORIGIN, "%Y-%m-%d %H:%M:%S")
    end_days = [(file_end_date(f) - origin).days for f in fnames]
    if max(end_days) < end_day:
        raise ValueError(f"{exp_key} output ends on day {max(end_days)} < {end_day}")
    fnames = [f for f, d in zip(fnames, end_days) if start_day < d <= end_day]
    return load_lfric_raw(
        fnames,
        callback=partial(
            lfric_callback_uniform_height,
            model_top_height=exp.const.domain_height.data,
        ),
    )


def read_exp_namelist(exp_key, group=None, experiments=EXPERIMENTS):
    """Read the LFRic namelist an experiment was run with.

    The namelist is read from the first `work/*/lfric_atm/configuration.nml`
    in `data/lfric/<group>/<label>/`. If `group` is given (e.g. "planet"),
    only that namelist group is returned (e.g. with `rd`, `cp`, `p_zero`).
    """
    exp = experiments[exp_key]
    exp_dir = paths.data_work / "lfric" / exp.group / exp.label
    fnames = sorted((exp_dir / "work").glob("*/lfric_atm/configuration.nml"))
    if not fnames:
        raise FileNotFoundError(f"No configuration.nml found in {exp_dir / 'work'}")
    nml = f90nml.read(fnames[0])
    return nml if group is None else nml[group]


def add_time_coord(cube, field, filename, time_origin=TIME_ORIGIN):
    """Extract time from filename and add as aux coord to cube."""
    dt = datetime.strptime(Path(filename).stem.split("_")[-1].split("-")[1], "%Y%m%d")
    dt_sec = (dt - datetime.strptime(time_origin, "%Y-%m-%d %H:%M:%S")).total_seconds()
    time_coord = AuxCoord(
        dt_sec,
        standard_name="time",
        units=f"seconds since {time_origin}",
    )
    cube.add_aux_coord(time_coord)
    cube = new_axis(cube, "time")
    promote_aux_coord_to_dim_coord(cube, "time")


def chain_callbacks(*callbacks):
    """
    Combine multiple Iris load callbacks into a single callback.

    Parameters
    ----------
    *callbacks: callable
        Callback functions, each with the signature ``(cube, field, filename)``,
        as expected by `iris.load*`.

    Returns
    -------
    callable
        A single callback that calls each of the given callbacks in order.
    """

    def combined(cube, field, filename):
        for cb in callbacks:
            cb(cube, field, filename)

    return combined


def create_gaussian_cube(nlat=None, nlon=None, n_gauss=None, pm180=False, radius=None):
    """
    Create a dummy 2D cube on a regular Gaussian lat-lon grid.

    A counterpart of `aeolus.io.create_dummy_cube`, with latitudes at the
    Gauss-Legendre quadrature nodes instead of equally spaced. The latitude
    bounds are placed so that the area of each latitude band matches its
    quadrature weight, i.e. `sin(bound)` is the cumulative sum of the weights.
    Longitudes are equally spaced, starting at 0 (or -180 if `pm180`).

    Parameters
    ----------
    nlat: int, optional
        Number of points in latitude. Not needed if `n_gauss` is given.
    nlon: int, optional
        Number of points in longitude. Not needed if `n_gauss` is given.
    n_gauss: int, optional
        Gaussian grid number N, the number of latitudes between a pole and the
        equator. If given, `nlat = 2 * N` and `nlon = 4 * N`.
        Note that this is not the UM N-notation used by `create_dummy_cube`.
    pm180: bool, optional
        Use -/+180 instead of 0 to 360 for the longitude span.
    radius: float, optional
        Planet radius (m) of the coordinate system. Default: Earth radius.

    Returns
    -------
    iris.cube.Cube
        A dummy 2D cube of zeros.

    Examples
    --------
    >>> create_gaussian_cube(nlat=96, nlon=192)
    >>> create_gaussian_cube(n_gauss=48)
    """
    if n_gauss is not None:
        nlat = 2 * n_gauss
        nlon = 4 * n_gauss
    if nlat is None or nlon is None:
        msg = "Give either `n_gauss` or both `nlat` and `nlon`."
        raise ValueError(msg)

    geog_cs = GeogCS(EARTH_RADIUS if radius is None else radius)

    # Latitude: Gauss-Legendre nodes in sin(lat), ascending from south to north
    nodes, weights = np.polynomial.legendre.leggauss(nlat)
    lats = np.rad2deg(np.arcsin(nodes))
    sin_bounds = np.clip(np.concatenate([[-1.0], np.cumsum(weights) - 1.0]), -1, 1)
    sin_bounds[-1] = 1.0
    lat_bounds = np.rad2deg(np.arcsin(sin_bounds))
    lat_coord = DimCoord(
        lats,
        standard_name="latitude",
        units="degrees",
        bounds=np.column_stack([lat_bounds[:-1], lat_bounds[1:]]),
        coord_system=geog_cs,
    )

    # Longitude
    lons = np.arange(nlon) * 360.0 / nlon
    if pm180:
        lons -= 180.0
    lon_coord = DimCoord(
        lons,
        standard_name="longitude",
        units="degrees",
        circular=True,
        coord_system=geog_cs,
    )
    lon_coord.guess_bounds()

    return Cube(
        np.zeros((nlat, nlon), dtype=np.int32),
        dim_coords_and_dims=((lat_coord, 0), (lon_coord, 1)),
        var_name="dummy_cube",
        units="1",
    )


# @dataclass
# class BenchModel:
#     """Model details."""

#     title: str
#     kw_plt: dict = field(default_factory=dict)
#     model: Model = lfric
#     details: str = ""
#     datetime_start: datetime = datetime.strptime(TIME_ORIGIN, "%Y-%m-%d %H:%M:%S")


# MODELS = {
#     "lfric": BenchModel(
#         model=lfric,
#         title="LFRic",
#         kw_plt={
#             "linestyle": "-",
#             "linewidth": 1.25,
#         },
#     ),
#     "um": BenchModel(
#         model=um,
#         title="UM",
#         kw_plt={
#             "linestyle": "--",
#             "linewidth": 0.75,
#             "dash_capstyle": "round",
#         },
#     ),
# }
