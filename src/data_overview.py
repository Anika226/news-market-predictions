"""Data-quality summary table and the descriptive overview figure."""
import matplotlib

matplotlib.use("Agg")  # write files without needing a display

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter

from src import config

# ---------------------------------------------------------------------------
# Data-quality statistics
# ---------------------------------------------------------------------------
STANDARD_HEADLINES_PER_DAY = 25


def _date_list(dates) -> str:
    return ", ".join(pd.DatetimeIndex(dates).strftime("%Y-%m-%d"))


def compute_quality_stats(prices, master, headline_map, session_calendar) -> dict:
    """Collect every number reported in the quality table and the figure."""
    s = {}

    # --- prices ---
    sessions = pd.DatetimeIndex(prices["session_date"])
    weekdays = pd.bdate_range(sessions.min(), sessions.max())
    s["n_sessions"] = len(prices)
    s["first_session"] = sessions.min()
    s["last_session"] = sessions.max()
    s["n_missing_price_values"] = int(prices.isna().sum().sum())
    s["n_duplicate_session_dates"] = int(prices["session_date"].duplicated().sum())
    s["n_weekday_closures"] = len(weekdays.difference(sessions))
    s["n_adj_close_differs"] = int((prices["adj_close"] != prices["close"]).sum())
    s["n_flat_sessions"] = int((master["close"] == master["open"]).sum())

    # How far is the recorded open from the previous close?
    overnight_gap = (master["open"] / master["close"].shift(1) - 1).dropna()
    s["median_abs_overnight_gap"] = float(overnight_gap.abs().median())
    s["share_gap_under_5bp"] = float((overnight_gap.abs() < 0.0005).mean())
    s["median_abs_intraday_return"] = float(master["intraday_return"].abs().median())
    both = master[["intraday_return", "close_to_close_return"]].dropna()
    s["corr_intraday_vs_close_to_close"] = float(both.corr().iloc[0, 1])
    s["share_same_sign"] = float(((both["intraday_return"] > 0) == (both["close_to_close_return"] > 0)).mean())

    s["up_share_all"] = float(master["target_up"].mean())
    for split, group in master.groupby("split"):
        s[f"n_{split}"] = len(group)
        s[f"up_share_{split}"] = float(group["target_up"].mean())
        s[f"n_{split}_features_complete"] = int(group["features_complete"].sum())
    s["label_agreement_with_kaggle"] = float((master["target_up"] == master["kaggle_label"]).mean())
    s["n_incomplete_feature_rows"] = int((~master["features_complete"]).sum())
    s["validation_year_counts"] = master["validation_year"].dropna().astype(int).value_counts().sort_index().to_dict()

    # --- headlines ---
    raw = headline_map["headline_raw"]
    per_date = session_calendar.set_index("calendar_date")["n_headlines"]
    s["n_headlines"] = len(headline_map)
    s["first_news_date"] = headline_map["news_date"].min()
    s["last_news_date"] = headline_map["news_date"].max()
    s["dates_without_headlines"] = per_date.index[per_date == 0]
    s["dates_under_25"] = per_date.index[(per_date > 0) & (per_date < STANDARD_HEADLINES_PER_DAY)]
    s["dates_over_25"] = per_date.index[per_date > STANDARD_HEADLINES_PER_DAY]

    combined = pd.read_csv(config.COMBINED_FILE)
    top_columns = [c for c in combined.columns if c.startswith("Top")]
    empty_cells = combined[top_columns].isna()
    s["n_combined_empty_cells"] = int(empty_cells.sum().sum())
    s["combined_dates_with_empty_cells"] = pd.to_datetime(combined.loc[empty_cells.any(axis=1), "Date"])

    s["n_blank"] = int(headline_map["is_blank"].sum())
    s["blank_dates"] = headline_map.loc[headline_map["is_blank"], "news_date"]
    wrapped = raw.str.match(r"""^b['"]""")
    s["n_bytes_wrapper"] = int(wrapped.sum())
    s["last_bytes_wrapper_date"] = headline_map.loc[wrapped, "news_date"].max()
    s["n_escaped_characters"] = int(raw.str.contains(r"""\\[nrt'"\\]""").sum())
    s["n_line_breaks_or_tabs"] = int(raw.str.contains(r"[\r\n\t]").sum())
    s["n_html_entities"] = int(raw.str.contains(r"&(?:amp|lt|gt|quot|apos|nbsp|#\d+);").sum())
    s["n_non_ascii"] = int(raw.str.contains(r"[^\x00-\x7f]").sum())
    s["n_changed_by_cleaning"] = int((headline_map["headline"] != raw).sum())

    s["n_dup_within_date"] = int(headline_map["is_dup_within_date"].sum())
    s["n_dup_within_date_raw_identical"] = int(headline_map.duplicated(["news_date", "headline_raw"]).sum())
    s["n_dup_within_session"] = int(headline_map["is_dup_within_session"].sum())
    not_blank = headline_map[~headline_map["is_blank"]]
    dates_per_text = not_blank.groupby(not_blank["headline"].str.casefold())["news_date"].nunique()
    s["n_texts_on_multiple_dates"] = int((dates_per_text > 1).sum())

    # --- mapping ---
    first_session, last_session = sessions.min(), sessions.max()
    s["n_mapped_in_sample"] = int(headline_map["session_in_sample"].sum())
    s["n_pre_sample"] = int((headline_map["session_date"] < first_session).sum())
    s["n_post_sample"] = int((headline_map["session_date"] > last_session).sum())
    s["headlines_per_session_min"] = int(master["n_headlines"].min())
    s["headlines_per_session_median"] = float(master["n_headlines"].median())
    s["headlines_per_session_max"] = int(master["n_headlines"].max())
    s["n_sessions_without_headlines"] = int((master["n_headlines"] == 0).sum())
    s["n_sessions_multi_day_news"] = int((master["n_news_days"] > 1).sum())
    return s


def _long_date(date) -> str:
    return f"{date:%b} {date.day}, {date.year}"


def _signed(text: str) -> str:
    """Use a real minus sign instead of a hyphen in axis and title numbers."""
    return text.replace("-", "\u2212")


def _pct(value, digits=1) -> str:
    return f"{100 * value:.{digits}f}%"


def build_quality_table(s: dict) -> pd.DataFrame:
    """Turn the statistics into the table saved as data_quality_summary.csv."""
    rows = []

    def add(section, check, value, handling=""):
        rows.append({"section": section, "check": check, "value": value, "handling": handling})

    # --- prices ---
    add("prices", "Trading sessions (rows)", s["n_sessions"])
    add("prices", "First session", f"{s['first_session']:%Y-%m-%d}")
    add("prices", "Last session", f"{s['last_session']:%Y-%m-%d}")
    add("prices", "Missing price values", s["n_missing_price_values"], "None to handle")
    add("prices", "Duplicate session dates", s["n_duplicate_session_dates"], "None to handle")
    add("prices", "Weekday market closures inside the sample", s["n_weekday_closures"],
        "Not sessions; their headlines roll forward to the next session")
    add("prices", "Rows where Adj Close differs from Close", s["n_adj_close_differs"],
        "adj_close dropped as redundant")
    add("prices", "Sessions with close exactly equal to open", s["n_flat_sessions"],
        "target_up = 0 (the rule is strictly above)")
    add("prices", "Median |open - previous close|", _pct(s["median_abs_overnight_gap"], 3),
        "The recorded DJIA open is nearly the previous close, not a tradable opening price")
    add("prices", "Sessions with open within 0.05% of previous close", _pct(s["share_gap_under_5bp"]),
        "See README: limitation for the open-to-close backtest")
    add("prices", "Median |open-to-close return|", _pct(s["median_abs_intraday_return"], 3))
    add("prices", "Correlation: open-to-close vs close-to-close return",
        f"{s['corr_intraday_vs_close_to_close']:.4f}",
        "intraday_return is effectively the close-to-close return")
    add("prices", "Sessions where both returns have the same sign", _pct(s["share_same_sign"]))

    # --- outcome ---
    add("outcome", "Share of up sessions (target_up = 1), all", _pct(s["up_share_all"]))
    add("outcome", "Share of up sessions, development", _pct(s["up_share_development"]))
    add("outcome", "Share of up sessions, test", _pct(s["up_share_test"]))
    add("outcome", "Sessions where target_up equals the Kaggle label", _pct(s["label_agreement_with_kaggle"]),
        "Kaggle label = close vs previous close, ties counted as up; kept as kaggle_label for reference")

    # --- headlines ---
    add("headlines", "Headline rows in RedditNews.csv", s["n_headlines"])
    add("headlines", "First news date", f"{s['first_news_date']:%Y-%m-%d}")
    add("headlines", "Last news date", f"{s['last_news_date']:%Y-%m-%d}")
    add("headlines", "Calendar dates with no headlines", len(s["dates_without_headlines"]),
        f"{_date_list(s['dates_without_headlines'])} (all Sundays); nothing to map")
    add("headlines", "News dates with fewer than 25 headlines", len(s["dates_under_25"]),
        f"{_date_list(s['dates_under_25'])}; used as they are, no padding")
    add("headlines", "News dates with more than 25 headlines", len(s["dates_over_25"]),
        f"{_date_list(s['dates_over_25'])} (50 distinct headlines each); all kept, rank_in_day allows a top-25 cut")
    add("headlines", "Empty headline cells in Combined_News_DJIA.csv", s["n_combined_empty_cells"],
        f"On {_date_list(s['combined_dates_with_empty_cells'])}: those dates simply have 22-23 headlines; "
        "not imputed because RedditNews.csv (long format) is the source")
    add("headlines", "Blank headlines after cleaning", s["n_blank"],
        f"Dated {_date_list(s['blank_dates'])} (before the price sample); flagged is_blank")
    add("headlines", "Headlines wrapped as Python bytes text b'...'", s["n_bytes_wrapper"],
        f"Every headline up to {s['last_bytes_wrapper_date']:%Y-%m-%d}; wrapper removed")
    add("headlines", "Headlines with escaped characters (\\' \\n \\r \\t)", s["n_escaped_characters"],
        "Decoded to the real characters")
    add("headlines", "Headlines with line breaks or tabs", s["n_line_breaks_or_tabs"],
        "Collapsed to a single space")
    add("headlines", "Headlines with HTML entities (&amp; &lt; &gt;)", s["n_html_entities"], "Unescaped")
    add("headlines", "Headlines containing non-ASCII characters", s["n_non_ascii"],
        "File is ASCII-only: accents, curly quotes and dashes were already removed upstream "
        "(e.g. 'Canadas', 'didnt') and cannot be recovered")
    add("headlines", "Headlines changed by cleaning", s["n_changed_by_cleaning"],
        "Original text kept in headline_raw")
    add("headlines", "Repeats on the same news date", s["n_dup_within_date"],
        f"Same text after cleaning, ignoring case ({s['n_dup_within_date_raw_identical']} are identical "
        "character for character in the raw file); flagged is_dup_within_date, not dropped")
    add("headlines", "Repeats within the same session", s["n_dup_within_session"],
        "Same-date repeats plus texts repeated across the dates feeding one session; "
        "flagged is_dup_within_session, not dropped")
    add("headlines", "Distinct headline texts appearing on more than one date", s["n_texts_on_multiple_dates"])

    # --- mapping ---
    add("mapping", "Headlines mapped to a session with prices", s["n_mapped_in_sample"])
    add("mapping", "Headlines before the price sample", s["n_pre_sample"],
        "Dated before 2008-08-07; session_in_sample = False")
    add("mapping", "Headlines after the price sample", s["n_post_sample"],
        "Dated 2016-07-01; their session (2016-07-05) has no prices")
    add("mapping", "Headlines per session: minimum", s["headlines_per_session_min"])
    add("mapping", "Headlines per session: median", s["headlines_per_session_median"])
    add("mapping", "Headlines per session: maximum", s["headlines_per_session_max"])
    add("mapping", "Sessions with no headlines", s["n_sessions_without_headlines"])
    add("mapping", "Sessions fed by more than one news date", s["n_sessions_multi_day_news"],
        "Sessions after a weekend or holiday")

    # --- splits ---
    add("splits", "Development sessions (2008-2014)", s["n_development"])
    add("splits", "Development sessions with complete price features", s["n_development_features_complete"])
    add("splits", "Test sessions (2015 - July 2016)", s["n_test"])
    for year, count in s["validation_year_counts"].items():
        add("splits", f"Validation year {year} sessions", count)
    add("splits", "Sessions without full 20-day price history", s["n_incomplete_feature_rows"],
        "First sessions of 2008; features_complete = False, features left missing")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Overview figure
# ---------------------------------------------------------------------------
BLUE, ORANGE = "#257de0", "#f47230"           # categorical slots 1 and 2
INK, INK_SECONDARY = "#191919", "#666666"     # text
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
SPLIT_COLORS = {"development": BLUE, "test": ORANGE}
SPLIT_LABELS = {"development": "Development", "test": "Test"}


def _style_axis(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(length=0, labelsize=8.5, labelcolor=INK_SECONDARY)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)


def _titles(ax, title, subtitle):
    ax.text(0, 1.17, title, transform=ax.transAxes, fontsize=11.5, fontweight="semibold", color=INK, va="bottom")
    ax.text(0, 1.07, subtitle, transform=ax.transAxes, fontsize=8.8, color=INK_SECONDARY, va="bottom")


def _columns(ax, positions, heights, width, colors, radius_points=2.5):
    """Draw columns with a rounded top and a square base on the baseline.

    Axis limits must be set before calling, because the corner radius is
    converted from points into data units.
    """
    ax.figure.canvas.draw()
    origin = ax.transData.transform((0, 0))
    unit = ax.transData.transform((1, 1))
    radius_pixels = radius_points * ax.figure.dpi / 72
    radius_x = radius_pixels / abs(unit[0] - origin[0])
    radius_y = radius_pixels / abs(unit[1] - origin[1])
    for x, height, color in zip(positions, heights, colors):
        if height <= 0:
            continue
        left, right = x - width / 2, x + width / 2
        rx, ry = min(radius_x, width / 2), min(radius_y, height)
        vertices = [
            (left, 0), (left, height - ry), (left, height), (left + rx, height),
            (right - rx, height), (right, height), (right, height - ry), (right, 0), (left, 0),
        ]
        codes = [
            MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
            MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY,
        ]
        ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none"))


def _split_legend(ax):
    handles = [Patch(facecolor=SPLIT_COLORS[k], edgecolor="none", label=SPLIT_LABELS[k]) for k in SPLIT_COLORS]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.16), ncol=2, frameon=False,
              fontsize=8.8, labelcolor=INK_SECONDARY, handlelength=0.9, handleheight=0.9,
              borderaxespad=0, columnspacing=1.2, handletextpad=0.5)


def _panel_sessions_per_year(ax, master):
    by_year = master.groupby(master["session_date"].dt.year).agg(n=("target_up", "size"), split=("split", "first"))
    years = by_year.index.to_numpy()
    ax.set_xlim(years.min() - 0.6, years.max() + 0.6)
    ax.set_ylim(0, 300)
    _style_axis(ax)
    _columns(ax, years, by_year["n"], 0.5, by_year["split"].map(SPLIT_COLORS))
    for year, n in zip(years, by_year["n"]):
        ax.text(year, n + 6, f"{n}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(years)
    ax.set_yticks([0, 100, 200, 300])
    counts = master["split"].value_counts()
    _titles(ax, "Trading sessions per year",
            f"{counts['development']:,} development, {counts['test']:,} test. 2008 starts Aug 8; 2016 ends Jul 1.")
    _split_legend(ax)


def _panel_up_share(ax, master, s):
    by_year = master.groupby(master["session_date"].dt.year).agg(up=("target_up", "mean"), split=("split", "first"))
    years = by_year.index.to_numpy()
    ax.set_xlim(years.min() - 0.6, years.max() + 0.6)
    ax.set_ylim(0, 0.75)
    _style_axis(ax)
    _columns(ax, years, by_year["up"], 0.5, by_year["split"].map(SPLIT_COLORS))
    ax.axhline(0.5, color=INK_SECONDARY, linewidth=0.9)  # coin-flip reference
    for year, up in zip(years, by_year["up"]):
        label_y = max(up + 0.015, 0.512)  # keep labels clear of the 50% line
        ax.text(year, label_y, f"{100 * up:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(years)
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    _titles(ax, "Share of up sessions (close above open)",
            f"All {_pct(s['up_share_all'])}, development {_pct(s['up_share_development'])}, "
            f"test {_pct(s['up_share_test'])}.")
    _split_legend(ax)


def _panel_intraday_distribution(ax, master):
    returns = 100 * master["intraday_return"]
    bin_width = 0.25
    low = np.floor(returns.min() / bin_width) * bin_width
    high = np.ceil(returns.max() / bin_width) * bin_width
    bins = np.arange(low, high + bin_width / 2, bin_width)
    _style_axis(ax)
    ax.hist(returns, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
    ax.axvline(0, color=INK_SECONDARY, linewidth=0.9)
    ax.set_xlabel("Open-to-close return (%), 0.25-point bins", fontsize=8.5, color=INK_SECONDARY)
    ax.set_ylabel("Sessions", fontsize=8.5, color=INK_SECONDARY)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _signed(f"{v:g}")))
    _titles(ax, "Distribution of intraday returns",
            _signed(f"Mean {returns.mean():.2f}%, std. dev. {returns.std():.2f}%, "
                    f"range {returns.min():.1f}% to {returns.max():.1f}%."))


def _panel_open_vs_previous_close(ax, master, s):
    both = 100 * master[["close_to_close_return", "intraday_return"]].dropna()
    limit = np.ceil(both.abs().to_numpy().max())
    _style_axis(ax, grid_axis="both")
    ax.plot([-limit, limit], [-limit, limit], color=AXIS, linewidth=0.9, zorder=1)
    ax.scatter(both["close_to_close_return"], both["intraday_return"], s=14, color=BLUE, alpha=0.55,
               edgecolor=SURFACE, linewidth=0.4, zorder=2)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.text(limit * 0.97, limit * 0.8, "equal returns", ha="right", va="top", fontsize=8, color=INK_SECONDARY)
    ax.set_xlabel("Close-to-close return (%)", fontsize=8.5, color=INK_SECONDARY)
    ax.set_ylabel("Open-to-close return (%)", fontsize=8.5, color=INK_SECONDARY)
    _titles(ax, "The recorded open is nearly the previous close",
            f"Correlation {s['corr_intraday_vs_close_to_close']:.3f}. "
            f"Median gap between open and previous close: {_pct(s['median_abs_overnight_gap'], 3)}.")


def _panel_headlines_per_session(ax, master):
    counts = master["n_headlines"]
    edges = [0, 25, 50, 75, 100, np.inf]
    labels = ["1-25", "26-50", "51-75", "76-100", "101+"]
    binned = pd.cut(counts, bins=edges, labels=labels).value_counts().reindex(labels)
    positions = np.arange(len(labels))
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, binned.max() * 1.15)
    _style_axis(ax)
    _columns(ax, positions, binned.to_numpy(), 0.42, [BLUE] * len(labels))
    for x, n in zip(positions, binned):
        ax.text(x, n + binned.max() * 0.02, f"{n:,}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Headlines mapped to the session", fontsize=8.5, color=INK_SECONDARY)
    ax.set_ylabel("Sessions", fontsize=8.5, color=INK_SECONDARY)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    monday = master.loc[master["day_of_week"] == 0, "n_headlines"].median()
    other = master.loc[master["day_of_week"] != 0, "n_headlines"].median()
    _titles(ax, "Headlines per session",
            f"Median {other:.0f} on Tue-Fri sessions and {monday:.0f} on Mondays, which also take weekend news.")


def _panel_headline_issues(ax, s):
    ax.set_axis_off()
    rows = [
        ("Calendar dates with no headlines", len(s["dates_without_headlines"])),
        ("News dates with fewer than 25 headlines", len(s["dates_under_25"])),
        ("News dates with 50 headlines", len(s["dates_over_25"])),
        ("Empty headline cells in the combined file", s["n_combined_empty_cells"]),
        ("Blank headlines after cleaning", s["n_blank"]),
        ("Repeats on the same news date", s["n_dup_within_date"]),
        ("Repeats within the same session", s["n_dup_within_session"]),
        ("Headline texts appearing on more than one date", s["n_texts_on_multiple_dates"]),
    ]
    _titles(ax, "Missing and repeated headlines",
            f"Counts out of {s['n_headlines']:,} headlines on "
            f"{(s['last_news_date'] - s['first_news_date']).days + 1 - len(s['dates_without_headlines']):,} news dates.")
    top, step = 0.93, 0.115
    for i, (label, value) in enumerate(rows):
        y = top - i * step
        ax.text(0.0, y, label, transform=ax.transAxes, fontsize=9.5, color=INK, va="center")
        ax.text(1.0, y, f"{value:,}", transform=ax.transAxes, fontsize=9.5, color=INK, va="center", ha="right")
        ax.plot([0, 1], [y - step / 2, y - step / 2], transform=ax.transAxes, color=GRID, linewidth=0.8,
                clip_on=False)


def make_data_overview(master: pd.DataFrame, s: dict, path) -> None:
    """Six-panel descriptive figure saved to outputs/figures/data_overview.png."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]

    fig = plt.figure(figsize=(12, 13.2), dpi=200, facecolor=SURFACE)
    grid = fig.add_gridspec(3, 2, left=0.065, right=0.975, top=0.862, bottom=0.05, hspace=0.62, wspace=0.2)
    fig.text(0.065, 0.978, "Data overview: DJIA sessions and r/worldnews headlines",
             fontsize=15, fontweight="semibold", color=INK, va="top")
    fig.text(0.065, 0.953,
             f"{s['n_sessions']:,} trading sessions, {_long_date(s['first_session'])} to {_long_date(s['last_session'])}. "
             "Each session uses the headlines dated from the previous session's date up to the day before it.",
             fontsize=9.5, color=INK_SECONDARY, va="top")

    _panel_sessions_per_year(fig.add_subplot(grid[0, 0]), master)
    _panel_up_share(fig.add_subplot(grid[0, 1]), master, s)
    _panel_intraday_distribution(fig.add_subplot(grid[1, 0]), master)
    _panel_open_vs_previous_close(fig.add_subplot(grid[1, 1]), master, s)
    _panel_headlines_per_session(fig.add_subplot(grid[2, 0]), master)
    _panel_headline_issues(fig.add_subplot(grid[2, 1]), s)

    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
