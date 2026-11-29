"""Colors and axis styling shared by the plotting scripts."""

SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Points drawn behind the highlighted ones (ungraded, filtered out).
DIMMED = "#d6d5d0"
# Categorical slots of the dataviz reference palette, assigned to pipeline configs
# in order (A, B, C, ...); the first three stay distinguishable under color blindness.
CONFIG_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Each pipeline keeps its slot whichever subset of pipelines a plot shows (D was dropped).
CONFIG_SLOTS = {"A": 0, "B": 1, "C": 2, "E": 3, "F": 4}


def config_color(config: str) -> str:
    """The pipeline's fixed color, so e.g. C is the same green in an A/C/F plot."""
    return CONFIG_COLORS[CONFIG_SLOTS.get(config, len(CONFIG_SLOTS)) % len(CONFIG_COLORS)]
# Sequential blue ramp, light -> dark; the lightest step still shows on white.
BLUE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]


def style_axes(ax, grid_axis: str = "y") -> None:
    """Surface background, left / bottom spines only, light grid behind the data."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK)
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
