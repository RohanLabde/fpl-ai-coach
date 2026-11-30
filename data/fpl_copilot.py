"""Grounded, read-only FPL chat assistant for the Streamlit application."""

import json
import logging
import re
from decimal import Decimal

import streamlit as st

from data.db import (
    compare_fpl_players,
    get_current_season_leaderboard,
    get_fpl_data_status,
    get_fpl_pick_leaderboard,
    get_form_leaderboard,
    get_latest_feature_snapshot,
    get_live_player_profile,
    get_player_recent_form,
    get_player_upcoming_fixtures,
    get_team_fixture_horizon,
    get_team_strength_leaderboard,
    search_fpl_players,
)
from data.fpl_query_planner import normalise_query_plan, plan_fpl_question

try:
    from openai import OpenAI
except ImportError:  # Keep the rest of the Streamlit app usable until installed.
    OpenAI = None


DEFAULT_MODEL = "gpt-5-mini"
LOGGER = logging.getLogger(__name__)
TOOL_HANDLERS = {
    "search_fpl_players": search_fpl_players,
    "compare_fpl_players": compare_fpl_players,
    "get_current_season_leaderboard": get_current_season_leaderboard,
    "get_player_recent_form": get_player_recent_form,
    "get_latest_feature_snapshot": get_latest_feature_snapshot,
    "get_live_player_profile": get_live_player_profile,
    "get_player_upcoming_fixtures": get_player_upcoming_fixtures,
    "get_form_leaderboard": get_form_leaderboard,
    "get_fpl_data_status": get_fpl_data_status,
    "get_team_fixture_horizon": get_team_fixture_horizon,
    "get_team_strength_leaderboard": get_team_strength_leaderboard,
    "get_fpl_pick_leaderboard": get_fpl_pick_leaderboard,
}


def _get_secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:
        return default


def copilot_is_configured():
    """True only when the SDK and a server-side API key are available."""
    return OpenAI is not None and bool(_get_secret("OPENAI_API_KEY"))


def _run_tool(name, arguments):
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return {"error": f"Unknown FPL data function: {name}"}
    try:
        return handler(**arguments)
    except Exception as error:
        LOGGER.exception("FPL Copilot tool failed (tool=%s)", name)
        return {"error": f"Data lookup failed: {error}"}


COMPOSER_INSTRUCTIONS = """
You are the final-answer writer for FPL Copilot. A deterministic FPL data plan
has already run and the supplied evidence is authoritative for this answer.

Answer the user's question directly and practically. Do not ask for a metric,
position, or other clarification when the plan already selected a standard FPL
default. State the ranking basis in plain language, present comparable multi-row
evidence as a compact Markdown table, and mention the completed-gameweek
coverage. Use prose for interpretation, caveats, and single-player details. For
defensive and goalkeeping profiles, foreground the profile's
defensive statistics and do not frame goals or assists as ranking drivers.
For attacking or xGI leaderboards, include each player's realised goals and
assists alongside xGI and xGI per 90; xGI remains the ranking basis unless the
evidence says otherwise.
Do not invent statistics, recommendations, injuries, fixtures, or data that
are not in the evidence. Format non-integer statistics to at most two decimal
places. Never expose long raw database decimal values.
""".strip()


def _latest_user_question(messages):
    """Return the last user prompt from the current chat session."""
    for message in reversed(messages):
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


def _response_text(response):
    """Extract text from a Responses API result across supported output shapes."""
    answer = (getattr(response, "output_text", "") or "").strip()
    if answer:
        return answer

    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) != "output_text":
                continue
            answer = (getattr(content, "text", "") or "").strip()
            if answer:
                return answer
    return ""


def _normalise_evidence(value):
    """Round database numerics before supplying evidence to the answer writer."""
    if isinstance(value, Decimal):
        return round(float(value), 2)
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, dict):
        return {key: _normalise_evidence(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalise_evidence(item) for item in value]
    return value


def _format_percentage(value, decimal_places=1):
    """Format a database ratio as a compact user-facing percentage."""
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.{decimal_places}f}%"
    except (TypeError, ValueError):
        return str(value)


def _format_value(value, decimal_places=1):
    """Format database values safely for a deterministic user-facing fallback."""
    if value is None:
        return "—"
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        rounded = f"{float(value):.{decimal_places}f}"
        return rounded.rstrip("0").rstrip(".") if decimal_places else rounded
    return str(value)


def _format_price(value):
    """Format the current FPL price consistently wherever a player is shown."""
    return "—" if value is None else f"£{_format_value(value)}m"


def _table_cell(value):
    """Keep evidence safe and readable inside a Markdown table cell."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(headers, rows):
    """Build a compact, consistently valid Markdown table."""
    lines = [
        "| " + " | ".join(_table_cell(header) for header in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend(
        "| " + " | ".join(_table_cell(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def _ownership_summary(row):
    """Format current FPL ownership without implying it belongs to a past window."""
    value = row.get("selected_by_percent")
    if value is None:
        return "Ownership not provided"
    try:
        ownership = float(value)
    except (TypeError, ValueError):
        return "Ownership not provided"
    differential = " — Differential" if ownership < 10 else ""
    return f"{_format_value(ownership)}%{differential}"


def _fallback_leaderboard_answer(plan, result):
    """Render verified leaderboard evidence if the answer writer returns no text."""
    rows = result.get("rows", [])
    if not rows:
        return (
            "I found no eligible players for that ranking in the available FPL data."
        )

    metric = result.get("metric") or plan.get("metric") or "points"
    ranking_basis = result.get("ranking_basis") or metric.replace("_", " ")
    completed_gameweeks = rows[0].get("season_completed_gameweeks")
    minimum_starts = result.get("minimum_starts")
    period_gameweeks = result.get("gameweeks")
    points_label = (
        f"FPL pts — last {period_gameweeks} GW"
        f"{'' if period_gameweeks == 1 else 's'}"
        if period_gameweeks is not None
        else "FPL pts — season"
    )

    coverage = []
    if completed_gameweeks is not None:
        gameweek_suffix = "" if completed_gameweeks == 1 else "s"
        coverage.append(
            f"Data covers {completed_gameweeks} completed gameweek{gameweek_suffix}."
        )
    if minimum_starts is not None:
        start_suffix = "" if minimum_starts == 1 else "s"
        coverage.append(
            f"Players need at least {minimum_starts} start{start_suffix} to qualify."
        )

    lines = [f"**Ranking basis: {ranking_basis}.**"]
    if coverage:
        lines.append(" ".join(coverage))
    lines.append("")

    headers = ["Rank", "Player", "Team", "Pos", "Price"]
    if metric == "defensive":
        headers.extend(
            [
                points_label,
                "Clean sheets",
                "Def. contrib./90",
                "Starts",
                "Selected by",
            ]
        )
    elif metric == "goalkeeping":
        headers.extend(
            [points_label, "Clean sheets", "Saves/90", "Starts", "Selected by"]
        )
    elif metric in {"attacking", "xgi"}:
        headers.extend(
            [points_label, "xGI", "xGI/90", "Goals", "Assists", "Starts", "Selected by"]
        )
    else:
        headers.extend([points_label, "Starts", "Mins"])
        if all(row.get("position") == "GKP" for row in rows):
            headers.extend(["Clean sheets", "Saves", "Bonus", "Selected by"])
        else:
            headers.extend(["Goals", "Assists", "Clean sheets", "Bonus", "Selected by"])

    table_rows = []
    availability_notes = []
    for rank, row in enumerate(rows, start=1):
        name = row.get("player_name", "Unknown player")
        team = row.get("team_name", "Unknown team")
        starts = _format_value(row.get("starts"), 0)

        if metric == "defensive":
            values = [
                _format_value(row.get("total_points"), 0),
                _format_value(row.get("total_clean_sheets"), 0),
                _format_value(row.get("defensive_contribution_per_90")),
                starts,
                _ownership_summary(row),
            ]
        elif metric == "goalkeeping":
            values = [
                _format_value(row.get("total_points"), 0),
                _format_value(row.get("total_clean_sheets"), 0),
                _format_value(row.get("saves_per_90")),
                starts,
                _ownership_summary(row),
            ]
        elif metric in {"attacking", "xgi"}:
            values = [
                _format_value(row.get("total_points"), 0),
                _format_value(row.get("total_xgi")),
                _format_value(row.get("xgi_per_90")),
                _format_value(row.get("total_goals"), 0),
                _format_value(row.get("total_assists"), 0),
                starts,
                _ownership_summary(row),
            ]
        else:
            values = [
                _format_value(row.get("total_points"), 0),
                starts,
                _format_value(row.get("minutes"), 0),
            ]
            if row.get("position") == "GKP":
                values.extend(
                    [
                        _format_value(row.get("total_clean_sheets"), 0),
                        _format_value(row.get("total_saves"), 0),
                    ]
                )
            else:
                values.extend(
                    [
                        _format_value(row.get("total_goals"), 0),
                        _format_value(row.get("total_assists"), 0),
                        _format_value(row.get("total_clean_sheets"), 0),
                    ]
                )
            values.extend(
                [_format_value(row.get("total_bonus"), 0), _ownership_summary(row)]
            )
        table_rows.append(
            [
                rank,
                name,
                team,
                row.get("position") or "—",
                _format_price(row.get("price")),
                *values,
            ]
        )
        availability = _availability_summary(row)
        if availability != "Available":
            availability_notes.append(f"**{name}**: {availability}")

    lines.append(_markdown_table(headers, table_rows))
    if availability_notes:
        lines.extend(["", "**Availability notes:** " + "; ".join(availability_notes)])
    return "\n".join(lines)


def _fallback_fixture_horizon_answer(result):
    """Render an upcoming team-fixture ranking without relying on the writer."""
    rows = result.get("rows", [])
    if not rows:
        return "I found no upcoming team fixtures in the stored live schedule."

    horizon = result.get("horizon", 5)
    basis = result.get("ranking_basis", "average fixture difficulty")
    lines = [
        f"**Ranking basis: {basis}.**",
        "Lower FDR means an easier fixture run.",
        "",
    ]
    if result.get("window") == "gameweeks":
        lines = [
            f"**Ranking basis: {basis}.**",
            f"Gameweeks {rows[0].get('first_gameweek')}–{rows[0].get('last_gameweek')}; "
            "starting with the earliest gameweek with a future scheduled fixture. "
            "An in-progress gameweek includes all its scheduled fixtures.",
            "Lower FDR means an easier fixture on average. Blanks do not lower FDR; "
            "double gameweeks include each fixture. Unknown FDR values are excluded "
            "from the average; unscheduled matches may change this view.",
            "",
            _markdown_table(
                ["Rank", "Team", "Avg. FDR", "Fixtures", "Blank GWs", "Extra fixtures", "Schedule"],
                [
                    [rank, row.get("team_name", "Unknown team"),
                     _format_value(row.get("average_fdr"), 2),
                     _format_value(row.get("fixture_count"), 0),
                     _format_value(row.get("blank_gameweeks"), 0),
                     _format_value(row.get("extra_fixtures"), 0),
                     row.get("upcoming_fixtures") or "—"]
                    for rank, row in enumerate(rows, start=1)
                ],
            ),
        ]
        return "\n".join(lines)
    lines.append(
        _markdown_table(
            ["Rank", "Team", "Avg. FDR", "Home", "Away", "Next fixtures"],
            [
                [
                    rank,
                    row.get("team_name", "Unknown team"),
                    _format_value(row.get("average_fdr"), 2),
                    _format_value(row.get("home_fixtures"), 0),
                    _format_value(row.get("away_fixtures"), 0),
                    row.get("upcoming_fixtures", "—"),
                ]
                for rank, row in enumerate(rows, start=1)
            ],
        )
    )
    return "\n".join(lines)


def _fallback_team_strength_answer(result):
    """Render an attacking or defensive team-form ranking deterministically."""
    rows = result.get("rows", [])
    if not rows:
        return "I found no finalized team form data for that period."

    metric = result.get("metric", "attacking")
    gameweeks = result.get("gameweeks", 5)
    scope = result.get("scope", "recent")
    basis = result.get("ranking_basis", f"recent {metric} form")
    lines = [
        f"**Ranking basis: {basis}.**",
        (
            "Based on all finalized gameweeks in the current season."
            if scope == "season"
            else f"Based on the latest {gameweeks} finalized gameweek"
            f"{'' if gameweeks == 1 else 's'}."
        ),
        "",
    ]
    if metric == "defensive":
        headers = ["Rank", "Team", "Fixtures", "Clean sheets", "CS rate"]
        table_rows = [
            [
                rank,
                row.get("team_name", "Unknown team"),
                _format_value(row.get("fixtures"), 0),
                _format_value(row.get("clean_sheets"), 0),
                _format_percentage(row.get("clean_sheet_rate")),
            ]
            for rank, row in enumerate(rows, start=1)
        ]
    else:
        headers = ["Rank", "Team", "Fixtures", "xG", "Goals", "xG/fixture"]
        table_rows = [
            [
                rank,
                row.get("team_name", "Unknown team"),
                _format_value(row.get("fixtures"), 0),
                _format_value(row.get("expected_goals"), 2),
                _format_value(row.get("goals_scored"), 0),
                _format_value(row.get("expected_goals_per_fixture"), 2),
            ]
            for rank, row in enumerate(rows, start=1)
        ]
    lines.append(_markdown_table(headers, table_rows))
    return "\n".join(lines)



def _availability_summary(row):
    """Turn live FPL availability fields into a concise, grounded status."""
    status = str(row.get("status") or "").lower()
    chance = row.get("chance_of_playing_next_round")
    if status == "a":
        try:
            has_reduced_chance = chance is not None and float(chance) < 100
        except (TypeError, ValueError):
            has_reduced_chance = False
        if has_reduced_chance:
            return (
                "Available; "
                f"{_format_value(chance, 0)}% chance of playing next round"
            )
        return "Available"
    if chance is not None:
        return f"{_format_value(chance, 0)}% chance of playing next round"
    if status:
        return f"FPL status: {status}"
    return "Availability not provided"


def _fallback_player_profile_answer(result):
    """Render the newest stored live player snapshot without writer variation."""
    rows = result.get("rows", [])
    if not rows:
        return "I could not find a current stored FPL profile for that player."

    row = rows[0]
    name = row.get("player_name") or row.get("web_name") or "Unknown player"
    team = row.get("team_name") or "Unknown team"
    position = row.get("position") or "Unknown position"
    lines = [
        f"**{name}** — {position}, {team}",
        "",
        f"- **FPL price:** {_format_price(row.get('price'))}",
        f"- **Season points:** {_format_value(row.get('total_points'), 0)}",
        f"- **Current FPL form:** {_format_value(row.get('form'))}",
        f"- **Current selected by:** {_ownership_summary(row)}",
        f"- **Bonus:** {_format_value(row.get('season_bonus'), 0)} points "
        f"({_format_value(row.get('season_bonus_per_90'))} per 90); "
        f"{_format_value(row.get('season_bps'), 0)} BPS",
        f"- **Availability:** {_availability_summary(row)}",
    ]
    news = str(row.get("news") or "").strip()
    if news:
        lines.append(f"- **FPL news:** {news}")
    return "\n".join(lines)



def _form_deduction_summary(row):
    """List recorded FPL deduction events without reverse-engineering totals."""
    labels = (
        ("yellow_cards", "yellow card"),
        ("red_cards", "red card"),
        ("own_goals", "own goal"),
        ("penalties_missed", "penalty missed"),
        ("goals_conceded", "goal conceded"),
    )
    parts = []
    for field, label in labels:
        count = _format_value(row.get(field), 0)
        if count != "0":
            suffix = "" if count == "1" else "s"
            parts.append(f"{count} {label}{suffix}")
    return ", ".join(parts) if parts else "none recorded"


def _fallback_player_form_answer(result):
    """Render finalized form at the requested gameweek or fixture grain."""
    rows = result.get("rows", [])
    if not rows:
        return "I could not find finalized recent form data for that player."

    name = rows[0].get("player_name") or "This player"
    source = result.get("source")
    is_match_window = result.get("window") == "matches"
    lines = [
        f"**Recent FPL form — {name}**",
        (
            "Each row is one finalized match and its official FPL score."
            if is_match_window
            else "Each total is the official FPL score. The table below shows the "
            "recorded scoring events behind it."
        ),
    ]
    ownership = _ownership_summary(rows[0])
    price = _format_price(rows[0].get("price"))
    if price != "—":
        lines.append(f"**Current price:** {price}.")
    if ownership != "Ownership not provided":
        lines.append(f"**Current selected by:** {ownership}.")
    if source:
        lines.append(f"Source: {source}.")
    lines.append("")

    headers = ["GW"]
    if is_match_window:
        headers.extend(["Opponent", "Venue"])
    headers.extend(
        [
            "Pts",
            "Mins",
            "Starts",
            "Goals",
            "Assists",
            "Clean sheets",
            "Saves",
            "Pen. saves",
            "Conceded",
            "Bonus",
            "BPS",
            "Def. contrib.",
            "Deductions",
        ]
    )
    table_rows = []
    for row in rows:
        starts = row.get("starts")
        values = [_format_value(row.get("gameweek"), 0)]
        if is_match_window:
            values.extend(
                [
                    row.get("opponent_team_name") or "opponent unknown",
                    "H" if row.get("was_home") else "A",
                ]
            )
        values.extend(
            [
                _format_value(row.get("total_points"), 0),
                _format_value(row.get("minutes"), 0),
                _format_value(starts, 0) if starts is not None else "—",
                _format_value(row.get("goals_scored"), 0),
                _format_value(row.get("assists"), 0),
                _format_value(row.get("clean_sheets"), 0),
                _format_value(row.get("saves"), 0),
                _format_value(row.get("penalties_saved"), 0),
                _format_value(row.get("goals_conceded"), 0),
                _format_value(row.get("bonus"), 0),
                _format_value(row.get("bps"), 0),
                _format_value(row.get("defensive_contribution"), 0),
                _form_deduction_summary(row),
            ]
        )
        table_rows.append(values)
    lines.extend(["", _markdown_table(headers, table_rows)])

    if is_match_window:
        lines.append(
            "Note: this is a match window, so each fixture is shown separately, "
            "including both fixtures in a double gameweek."
        )
        if any(row.get("starts") is None for row in rows):
            lines.append(
                "FPL does not supply a start flag at fixture grain; the listed "
                "minutes and scoring events remain fixture-specific."
            )
    else:
        lines.append(
            "Note: completed-gameweek rows may combine multiple fixtures in a double "
            "gameweek, so the app shows the official total plus its recorded events "
            "rather than reconstructing an unreliable component-point sum."
        )
    return "\n".join(lines)


def _fallback_player_fixture_answer(result):
    """Render a player's upcoming fixtures with current ownership context."""
    rows = result.get("rows", [])
    if not rows:
        return "I could not find upcoming stored fixtures for that player."

    first = rows[0]
    name = first.get("player_name") or "This player"
    team = first.get("team_name") or "team unknown"
    lines = [f"**Upcoming fixtures — {name} ({team})**"]
    ownership = _ownership_summary(first)
    price = _format_price(first.get("price"))
    if price != "—":
        lines.append(f"**Current price:** {price}.")
    if ownership != "Ownership not provided":
        lines.append(f"**Current selected by:** {ownership}.")
    lines.append("")

    lines.extend(
        [
            "",
            _markdown_table(
                ["GW", "Opponent", "Venue", "FDR"],
                [
                    [
                        _format_value(row.get("gameweek"), 0),
                        row.get("opponent_team_name") or "opponent unknown",
                        "H" if row.get("venue") == "home" else "A",
                        _format_value(row.get("fixture_difficulty"), 0),
                    ]
                    for row in rows
                ],
            ),
        ]
    )
    return "\n".join(lines)


def _fallback_player_comparison_answer(result):
    """Render a scan-friendly, side-by-side comparison from verified rows."""
    rows = result.get("rows", [])
    if len(rows) < 2:
        return "I could not find current comparable FPL data for both players."

    recent_gameweeks = result.get("recent_gameweeks")
    period_label = (
        f"the last {recent_gameweeks} finalized gameweek"
        f"{'' if recent_gameweeks == 1 else 's'}"
        if recent_gameweeks is not None
        else "the current season"
    )
    def player_heading(row):
        name = row.get("player_name", "Unknown player")
        position = row.get("position", "Unknown position")
        team = row.get("team_name", "Unknown team")
        return _table_cell(f"{name} ({position}, {team})")

    def price(row):
        return _format_price(row.get("price"))

    metrics = [
        ("Current price", price),
        ("Availability", _availability_summary),
        ("Current selected by", _ownership_summary),
        (
            f"FPL points — {period_label}",
            lambda row: _format_value(row.get("season_points"), 0),
        ),
        ("Starts", lambda row: _format_value(row.get("season_starts"), 0)),
        ("Minutes", lambda row: _format_value(row.get("season_minutes"), 0)),
        ("Goals", lambda row: _format_value(row.get("season_goals"), 0)),
        ("Assists", lambda row: _format_value(row.get("season_assists"), 0)),
        ("Bonus", lambda row: _format_value(row.get("season_bonus"), 0)),
        ("BPS", lambda row: _format_value(row.get("season_bps"), 0)),
        ("xGI", lambda row: _format_value(row.get("season_xgi"))),
        (
            "xGI per 90",
            lambda row: _format_value(row.get("season_xgi_per_90")),
        ),
        (
            "Clean sheets",
            lambda row: _format_value(row.get("season_clean_sheets"), 0),
        ),
    ]
    positions = {str(row.get("position") or "").upper() for row in rows}
    if "DEF" in positions:
        metrics.append(
            (
                "Defensive contribution per 90",
                lambda row: (
                    _format_value(row.get("season_defensive_contribution_per_90"))
                    if str(row.get("position") or "").upper() == "DEF"
                    else "—"
                ),
            )
        )
    if "GKP" in positions:
        metrics.append(
            (
                "Saves per 90",
                lambda row: (
                    _format_value(row.get("season_saves_per_90"))
                    if str(row.get("position") or "").upper() == "GKP"
                    else "—"
                ),
            )
        )

    lines = [
        "**Player comparison**",
        f"Live details are current; performance totals cover {period_label}.",
        "",
        "| Metric | " + " | ".join(player_heading(row) for row in rows) + " |",
        "|---|" + "|".join("---:" for _ in rows) + "|",
    ]
    for label, formatter in metrics:
        values = " | ".join(_table_cell(formatter(row)) for row in rows)
        lines.append(f"| {label} | {values} |")

    availability_notes = []
    for row in rows:
        news = str(row.get("news") or "").strip()
        if news:
            availability_notes.append(
                f"**{row.get('player_name', 'Unknown player')}**: {news}"
            )
    if availability_notes:
        lines.extend(
            ["", "**Availability notes:** " + "; ".join(availability_notes)]
        )
    return "\n".join(lines)


def _fallback_fpl_pick_answer(result):
    """Render a complete, transparent MID/DEF budget shortlist."""
    rows = result.get("rows", [])
    if not rows:
        return "I found no available players who meet the stated FPL shortlist criteria."

    position = result.get("position", "FPL")
    horizon = result.get("horizon", 5)
    form_gameweeks = result.get("form_gameweeks", 3)
    budget = result.get("max_price")
    basis = result.get("ranking_basis", "position-specific recent form")
    minimum_starts = result.get("minimum_recent_starts")
    minimum_chance = result.get("minimum_playing_chance", 75)
    snapshot_age = result.get("live_snapshot_max_age_hours", 12)
    starts_clause = (
        f"at least {minimum_starts} recent start"
        f"{'s' if minimum_starts != 1 else ''}"
        if minimum_starts is not None
        else "a recent-start threshold"
    )
    eligibility = (
        f"Freshly available {position} players with {starts_clause} across the last "
        f"{form_gameweeks} finalized gameweek"
        f"{'' if form_gameweeks == 1 else 's'}"
    )
    if budget is not None:
        eligibility += f" and a price of £{_format_value(budget)}m or less"

    lines = [
        f"**Budget-aware {position} shortlist**",
        f"**Ranking basis: {basis}**",
        (
            f"{eligibility}. Each entry shows season output, recent form, "
            f"availability, and the next {horizon} fixtures. Official availability "
            f"must be fresh (within {snapshot_age} hours) and at least "
            f"{minimum_chance}% when FPL provides a playing chance."
        ),
        "",
    ]
    headers = [
        "Rank",
        "Player",
        "Team",
        "Price",
        "Selected by",
        "Season pts",
        "Season starts",
        "Season mins",
        "Recent pts",
        "Recent starts",
    ]
    if position == "DEF":
        headers.extend(["Recent CS rate", "Def. contrib./90"])
    else:
        headers.extend(["Recent xGI", "Recent xGI/90"])
    headers.extend(["Avg. FDR", "Next fixtures"])

    table_rows = []
    availability_notes = []
    for rank, row in enumerate(rows, start=1):
        values = [
            rank,
            row.get("player_name", "Unknown player"),
            row.get("team_name", "Unknown team"),
            _format_price(row.get("price")),
            _ownership_summary(row),
            _format_value(row.get("season_points"), 0),
            _format_value(row.get("season_starts"), 0),
            _format_value(row.get("season_minutes"), 0),
            _format_value(row.get("form_points"), 0),
            _format_value(row.get("form_starts"), 0),
        ]
        if position == "DEF":
            values.extend(
                [
                    _format_percentage(row.get("form_clean_sheet_rate")),
                    _format_value(row.get("form_defensive_contribution_per_90")),
                ]
            )
        else:
            values.extend(
                [
                    _format_value(row.get("form_xgi")),
                    _format_value(row.get("form_xgi_per_90")),
                ]
            )
        values.extend(
            [
                _format_value(row.get("average_fdr"), 2),
                row.get("upcoming_fixtures") or "—",
            ]
        )
        table_rows.append(values)
        availability = _availability_summary(row)
        if availability != "Available":
            availability_notes.append(
                f"**{row.get('player_name', 'Unknown player')}**: {availability}"
            )

    lines.append(_markdown_table(headers, table_rows))
    if availability_notes:
        lines.extend(["", "**Availability notes:** " + "; ".join(availability_notes)])

    return "\n".join(lines)

def _fallback_evidence_answer(plan, result):
    """Return a useful, fully grounded answer when text generation is empty."""
    if plan.get("tool_name") == "get_current_season_leaderboard" or (
        plan.get("intent") == "leaderboard"
    ):
        return _fallback_leaderboard_answer(plan, result)
    if plan.get("tool_name") == "get_team_fixture_horizon" or (
        plan.get("intent") == "team_fixture_horizon"
    ):
        return _fallback_fixture_horizon_answer(result)
    if plan.get("tool_name") == "get_team_strength_leaderboard" or (
        plan.get("intent") == "team_strength"
    ):
        return _fallback_team_strength_answer(result)
    if plan.get("tool_name") == "get_live_player_profile" or (
        plan.get("intent") == "player_profile"
    ):
        return _fallback_player_profile_answer(result)
    if plan.get("tool_name") == "get_player_recent_form" or (
        plan.get("intent") == "player_form"
    ):
        return _fallback_player_form_answer(result)
    if plan.get("tool_name") == "get_player_upcoming_fixtures" or (
        plan.get("intent") == "upcoming_fixtures"
    ):
        return _fallback_player_fixture_answer(result)
    if plan.get("tool_name") == "compare_fpl_players" or (
        plan.get("intent") == "compare_players"
    ):
        return _fallback_player_comparison_answer(result)
    if plan.get("tool_name") == "get_fpl_pick_leaderboard" or (
        plan.get("intent") == "fpl_picks"
    ):
        return _fallback_fpl_pick_answer(result)

    rows = result.get("rows")
    if isinstance(rows, list) and rows:
        preview = rows[:5]
        columns = [
            key for key in (
                "player_name", "team_name", "position", "total_points", "minutes",
                "starts", "price", "gameweek", "points", "opponent_name",
                "difficulty",
            ) if any(key in row for row in preview)
        ]
        if columns:
            header = [column.replace("_", " ").title() for column in columns]
            body = [
                [_format_value(row.get(column)) for column in columns]
                for row in preview
            ]
            return "\n".join(["Here are the verified FPL results:", "", _markdown_table(header, body)])

    return (
        "I found the relevant FPL data, but could not format a written answer. "
        "Please try the question again."
    )


def _compose_evidence_answer(client, model, question, plan, result, sources):
    """Write a grounded answer only after the validated read-only lookup."""
    # Team rankings come from a complete, ordered SQL result. Render them directly
    # so a language-model response cannot omit rows or drop their supporting detail.
    if plan.get("tool_name") == "get_team_fixture_horizon" or (
        plan.get("intent") == "team_fixture_horizon"
    ):
        return _fallback_fixture_horizon_answer(result), sources
    if plan.get("tool_name") == "get_team_strength_leaderboard" or (
        plan.get("intent") == "team_strength"
    ):
        return _fallback_team_strength_answer(result), sources
    if plan.get("tool_name") == "get_current_season_leaderboard" or (
        plan.get("intent") == "leaderboard"
    ):
        return _fallback_leaderboard_answer(plan, result), sources
    if plan.get("tool_name") == "get_live_player_profile" or (
        plan.get("intent") == "player_profile"
    ):
        return _fallback_player_profile_answer(result), sources
    if plan.get("tool_name") == "get_player_recent_form" or (
        plan.get("intent") == "player_form"
    ):
        return _fallback_player_form_answer(result), sources
    if plan.get("tool_name") == "get_player_upcoming_fixtures" or (
        plan.get("intent") == "upcoming_fixtures"
    ):
        return _fallback_player_fixture_answer(result), sources
    if plan.get("tool_name") == "compare_fpl_players" or (
        plan.get("intent") == "compare_players"
    ):
        return _fallback_player_comparison_answer(result), sources
    if plan.get("tool_name") == "get_fpl_pick_leaderboard" or (
        plan.get("intent") == "fpl_picks"
    ):
        return _fallback_fpl_pick_answer(result), sources

    evidence = {
        "question": question,
        "intent": plan.get("intent"),
        "interpretation": plan.get("reason") or plan.get("scope"),
        "data": _normalise_evidence(result),
    }
    response = client.responses.create(
        model=model,
        instructions=COMPOSER_INSTRUCTIONS,
        input=[
            {
                "role": "user",
                "content": (
                    "User question:\n"
                    f"{question}\n\n"
                    "Verified FPL evidence:\n"
                    f"{json.dumps(evidence, default=str)}"
                ),
            }
        ],
        max_output_tokens=700,
        store=False,
    )
    answer = _response_text(response)
    if not answer:
        answer = _fallback_evidence_answer(plan, result)
    return answer, sources


def _answer_routed_question(client, model, question, plan):
    """Run a deterministic high-confidence data plan."""
    result = _run_tool(plan["tool_name"], plan["arguments"])
    if result.get("error"):
        return (
            "I could not complete the requested FPL data lookup. "
            f"The data source returned: {result['error']}",
            [plan["tool_name"]],
        )
    return _compose_evidence_answer(
        client, model, question, plan, result, [plan["tool_name"]]
    )


def _resolve_planned_player(name, team_hint=None):
    """Resolve one player while applying an explicit team clarification when given."""
    result = _run_tool(
        "search_fpl_players",
        {"query": name, "position": None, "limit": 8},
    )
    if result.get("error"):
        return None, result, "I could not search the FPL player index right now."

    rows = result.get("rows", [])
    if not rows:
        suggestions = result.get("suggestions", [])
        if suggestions:
            choices = ", ".join(
                f"**{row.get('player_name')}** ({row.get('team_name', 'unknown team')})"
                for row in suggestions
            )
            reply_instruction = (
                "Reply **yes** to use that player, or enter the full name or team."
                if len(suggestions) == 1
                else "Reply with the full name or add the team to use it."
            )
            return (
                None,
                result,
                f"I could not find **{name}** in the current or historical FPL player index. "
                f"Did you mean {choices}? {reply_instruction}",
            )
        return (
            None,
            result,
            f"I could not find **{name}** in the current or historical FPL player index.",
        )

    normalized_name = " ".join(name.casefold().split())
    exact = [
        row for row in rows
        if " ".join(str(row.get("player_name", "")).casefold().split())
        == normalized_name
    ]
    candidates = exact or rows
    if team_hint:
        normalized_team = " ".join(team_hint.casefold().split())
        team_matches = [
            row for row in candidates
            if normalized_team in " ".join(
                str(row.get("team_name", "")).casefold().split()
            )
        ]
        if len(team_matches) == 1:
            return team_matches[0], result, None

    if len(candidates) == 1:
        return candidates[0], result, None

    choices = ", ".join(
        f"{row.get('player_name')} ({row.get('team_name', 'unknown team')})"
        for row in candidates[:5]
    )
    return None, result, (
        f"I found several matches for **{name}**: {choices}. "
        "Please specify the player's full name or team."
    )


_PLAYER_REPLY_PATTERN = re.compile(
    r"^\s*(?P<name>[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’-]*(?:\s+[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’-]*){0,3}?)"
    r"(?:\s+(?:from|at|of)\s+(?P<team>[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’ -]*))?\s*[.?!]*\s*$",
    re.IGNORECASE,
)
_CONFIRMATION_REPLY_PATTERN = re.compile(
    r"^\s*(?:yes|y|confirm|confirmed|that one)\s*[.!]?\s*$",
    re.IGNORECASE,
)


def _restore_pending_resolution_state(plan, team_hints, resolved_players):
    """Restore locally-created state that is deliberately outside the LLM plan."""
    if team_hints:
        plan["player_team_hints"] = team_hints
    if resolved_players:
        plan["resolved_players"] = resolved_players
    return plan


def _player_names_match(expected, actual):
    """Accept an unambiguous full-name/surname rendering, never another player."""
    expected_name = " ".join(str(expected or "").casefold().split())
    actual_name = " ".join(str(actual or "").casefold().split())
    return (
        expected_name == actual_name
        or expected_name.endswith(f" {actual_name}")
        or actual_name.endswith(f" {expected_name}")
    )


def _comparison_matches_selected_players(players, result):
    """Ensure comparison output still represents the selected player identities."""
    rows_by_id = {
        int(row["player_id"]): row
        for row in result.get("rows", [])
        if row.get("player_id") is not None
    }
    for player in players:
        player_id = int(player["player_id"])
        row = rows_by_id.get(player_id)
        if not row or not _player_names_match(player.get("player_name"), row.get("player_name")):
            return False
    return len(rows_by_id) == len(players)


def _pending_player_followup_plan(question, conversation_state):
    """Complete an explicit pending player choice without parsing prior prose.

    The returned clarification records which player in a multi-player request
    it belongs to.  A team such as "Chelsea" must not accidentally be applied
    to the first player merely because that player is resolved first.
    """
    pending = conversation_state.get("pending_player_plan")
    if not isinstance(pending, dict):
        return None, None

    match = _PLAYER_REPLY_PATTERN.fullmatch(str(question))
    if not match:
        return None, None

    intent = pending.get("intent")
    if intent not in {
        "player_form",
        "player_profile",
        "upcoming_fixtures",
        "compare_players",
    }:
        return None, None

    names = list(pending.get("player_names") or [])
    index = int(pending.get("pending_player_index", 0))
    if not 0 <= index < len(names):
        return None, None

    raw = dict(pending)
    team_hints = dict(raw.get("player_team_hints") or {})
    resolved_players = dict(raw.get("resolved_players") or {})
    pending_candidates = dict(raw.get("pending_player_candidates") or {})
    suggested_players = list(pending_candidates.get(str(index)) or [])

    if _CONFIRMATION_REPLY_PATTERN.fullmatch(str(question)):
        if len(suggested_players) != 1:
            return None, None
        selected = suggested_players[0]
        if selected.get("player_id") is None or not selected.get("player_name"):
            return None, None
        names[index] = selected["player_name"]
        raw["player_names"] = names
        raw["needs_clarification"] = False
        raw["clarification"] = ""
        raw.pop("pending_player_index", None)
        pending_candidates.pop(str(index), None)
        resolved_players[str(index)] = selected
        plan = normalise_query_plan(raw)
        _restore_pending_resolution_state(plan, team_hints, resolved_players)
        return plan, {"team": selected.get("team_name"), "player_index": index}

    names[index] = match.group("name")
    raw["player_names"] = names
    raw["needs_clarification"] = False
    raw["clarification"] = ""
    raw.pop("pending_player_index", None)
    pending_candidates.pop(str(index), None)
    resolved_players.pop(str(index), None)
    if match.group("team"):
        team_hints[str(index)] = match.group("team")
    plan = normalise_query_plan(raw)
    # This state is produced locally from an explicit user clarification, not
    # accepted from the model planner.  Keep it outside the planner schema.
    _restore_pending_resolution_state(plan, team_hints, resolved_players)
    return plan, {
        "team": match.group("team"),
        "player_index": index,
    }



def _conversation_context(messages):
    """Provide the planner with a compact recent conversation, not raw history."""
    recent = messages[-6:]
    lines = [
        f"{message.get('role', 'user')}: {message.get('content', '')}"
        for message in recent
    ]
    return "\n".join(lines)[-4_000:]


def _answer_planned_question(client, model, question, messages, conversation_state=None):
    """Plan, validate, resolve, then execute only a permitted read-only lookup."""
    conversation_state = conversation_state if isinstance(conversation_state, dict) else {}
    plan, clarification = _pending_player_followup_plan(
        question, conversation_state
    )
    if plan is None:
        pending = conversation_state.get("pending_player_plan")
        if (
            isinstance(pending, dict)
            and _CONFIRMATION_REPLY_PATTERN.fullmatch(str(question))
        ):
            # Older in-progress chats predate saved suggestion candidates.
            # Never send an ungrounded confirmation back through the planner.
            return (
                "I no longer have the suggested player attached to this earlier "
                "clarification. Please reply with the player's full name or team, "
                "and I will continue the comparison safely.",
                [],
            )
        conversation_state.pop("pending_player_plan", None)
        clarification = None
        plan = plan_fpl_question(
            client,
            model,
            question,
            conversation_context=_conversation_context(messages),
        )

    team_hint = clarification.get("team") if clarification else None
    team_hint_index = clarification.get("player_index") if clarification else None
    saved_team_hints = dict(plan.get("player_team_hints") or {})
    saved_resolved_players = dict(plan.get("resolved_players") or {})

    if plan["intent"] == "unsupported" or plan["needs_clarification"]:
        return (
            plan["clarification"]
            or (
                "I cannot answer that reliably with the FPL data currently "
                "available. Try a player, form, fixture, or current-season "
                "ranking question."
            ),
            [],
        )

    if plan["intent"] == "data_status":
        result = _run_tool("get_fpl_data_status", {})
        sources = ["get_fpl_data_status"]
    elif plan["intent"] == "leaderboard":
        result = _run_tool(
            "get_current_season_leaderboard",
            {
                "metric": plan["metric"] or "points",
                "position": plan["position"],
                "limit": plan["limit"],
                "recent_gameweeks": (
                    plan["gameweeks"]
                    if plan["scope"] == "recent_form"
                    else None
                ),
            },
        )
        sources = ["get_current_season_leaderboard"]
    elif plan["intent"] == "team_fixture_horizon":
        result = _run_tool(
            "get_team_fixture_horizon",
            {"horizon": plan["gameweeks"], "limit": plan["limit"],
             "window": "gameweeks" if plan["form_window"] == "gameweeks" else "fixtures"},
        )
        sources = ["get_team_fixture_horizon"]
    elif plan["intent"] == "team_strength":
        result = _run_tool(
            "get_team_strength_leaderboard",
            {
                "metric": plan["metric"] or "attacking",
                "gameweeks": plan["gameweeks"],
                "limit": plan["limit"],
                "direction": plan.get("direction", "strongest"),
                "scope": (
                    "season"
                    if plan.get("scope") in {
                        "team_attacking_season", "team_defensive_season"
                    }
                    else "recent"
                ),
            },
        )
        sources = ["get_team_strength_leaderboard"]
    elif plan["intent"] == "fpl_picks":
        result = _run_tool(
            "get_fpl_pick_leaderboard",
            {
                "position": plan["position"],
                "max_price": plan["max_price"],
                "horizon": plan["gameweeks"],
                "form_gameweeks": plan["form_gameweeks"],
                "limit": plan["limit"],
            },
        )
        sources = ["get_fpl_pick_leaderboard"]
    elif plan["intent"] in {
        "player_form",
        "player_profile",
        "upcoming_fixtures",
    }:
        player = saved_resolved_players.get("0")
        _search_result = {}
        message = None
        if player is None:
            player, _search_result, message = _resolve_planned_player(
                plan["player_names"][0], team_hint=team_hint
            )
        if message:
            pending = dict(plan)
            pending["pending_player_index"] = 0
            suggestions = _search_result.get("suggestions", [])
            if len(suggestions) == 1:
                pending["pending_player_candidates"] = {"0": suggestions}
            conversation_state["pending_player_plan"] = pending
            return message, ["search_fpl_players"]
        conversation_state.pop("pending_player_plan", None)

        tool_by_intent = {
            "player_form": "get_player_recent_form",
            "player_profile": "get_live_player_profile",
            "upcoming_fixtures": "get_player_upcoming_fixtures",
        }
        tool_name = tool_by_intent[plan["intent"]]
        arguments = {"player_id": int(player["player_id"])}
        if tool_name == "get_player_recent_form":
            arguments["gameweeks"] = plan["gameweeks"]
            arguments["window"] = plan["form_window"]
        if tool_name == "get_player_upcoming_fixtures":
            arguments["limit"] = min(plan["limit"], 8)
        result = _run_tool(tool_name, arguments)
        sources = ["search_fpl_players", tool_name]
    elif plan["intent"] == "compare_players":
        players = []
        for index, player_name in enumerate(plan["player_names"]):
            player = saved_resolved_players.get(str(index))
            _search = {}
            message = None
            if player is None:
                player, _search, message = _resolve_planned_player(
                    player_name,
                    team_hint=(
                        saved_team_hints.get(str(index))
                        or (team_hint if index == team_hint_index else None)
                    ),
                )
            if message:
                pending = dict(plan)
                pending["pending_player_index"] = index
                suggestions = _search.get("suggestions", [])
                if len(suggestions) == 1:
                    candidates = dict(pending.get("pending_player_candidates") or {})
                    candidates[str(index)] = suggestions
                    pending["pending_player_candidates"] = candidates
                conversation_state["pending_player_plan"] = pending
                return message, ["search_fpl_players"]
            players.append(player)
        conversation_state.pop("pending_player_plan", None)
        result = _run_tool(
            "compare_fpl_players",
            {
                "player_ids": [int(player["player_id"]) for player in players],
                "recent_gameweeks": (
                    plan["gameweeks"] if plan["scope"] == "recent_form" else None
                ),
            },
        )
        sources = ["search_fpl_players", "compare_fpl_players"]
    else:
        return (
            "I could not map that question to a supported FPL data lookup.",
            [],
        )

    if result.get("error"):
        return (
            "I could not complete the requested FPL data lookup. "
            f"The data source returned: {result['error']}",
            sources,
        )
    if plan["intent"] == "compare_players" and not _comparison_matches_selected_players(
        players, result
    ):
        return (
            "I could not verify that the comparison data matches every selected player, "
            "so I have not shown a potentially incorrect table. Please try the player names again.",
            sources,
        )
    return _compose_evidence_answer(
        client, model, question, plan, result, sources
    )


def answer_fpl_question(messages, conversation_state=None):
    """Answer through one validated query-plan path and explicit session state."""
    if not copilot_is_configured():
        raise RuntimeError("FPL Copilot has not been configured yet.")

    client = OpenAI(api_key=_get_secret("OPENAI_API_KEY"))
    model = _get_secret("FPL_COPILOT_MODEL", DEFAULT_MODEL)
    question = _latest_user_question(messages)

    return _answer_planned_question(
        client,
        model,
        question,
        messages,
        conversation_state=conversation_state,
    )


def _data_freshness_caption():
    """Return a small, non-interactive summary of the available FPL data."""
    try:
        status = get_fpl_data_status()
        live = status.get("live_snapshot", [])
        completed = status.get("completed_gameweek_data", [])

        parts = []
        if live:
            snapshot = live[0]
            snapshot_at = snapshot.get("latest_live_snapshot_at")
            player_count = snapshot.get("player_snapshot_rows")
            if snapshot_at and player_count:
                parts.append(
                    f"Live snapshot: {player_count:,} players, updated {snapshot_at}."
                )

        if completed:
            history = completed[0]
            season = history.get("latest_completed_season")
            gameweek = history.get("latest_completed_gameweek")
            if season and gameweek:
                parts.append(f"Finalized results: {season} through GW {gameweek}.")

        return " ".join(parts) or "FPL data is being prepared."
    except Exception:
        return "FPL data refreshes automatically; availability may vary briefly."


def render_fpl_copilot():
    """Render a focused, chat-first FPL Copilot experience."""
    st.title("⚽ FPL Copilot")
    st.caption(
        "Ask about players, current prices, upcoming fixtures, or recent form. "
        "Answers are grounded in the FPL data available to the app."
    )
    st.caption(_data_freshness_caption())

    if not copilot_is_configured():
        st.info(
            "Copilot is ready to connect. Add OPENAI_API_KEY to Streamlit "
            "Secrets and add the openai package to requirements, then redeploy."
        )
        return

    if "fpl_copilot_messages" not in st.session_state:
        st.session_state["fpl_copilot_messages"] = []
    if "fpl_copilot_context" not in st.session_state:
        st.session_state["fpl_copilot_context"] = {}

    if not st.session_state["fpl_copilot_messages"]:
        with st.chat_message("assistant"):
            st.markdown(
                "Hi — ask me anything about FPL. For example: "
                "**“How has Raya performed in the last three gameweeks?”**"
            )

    for message in st.session_state["fpl_copilot_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.caption("Data checked: " + ", ".join(message["sources"]))

    prompt = st.chat_input("Ask an FPL question")
    if not prompt:
        return

    st.session_state["fpl_copilot_messages"].append(
        {"role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Checking FPL data..."):
            try:
                answer, sources = answer_fpl_question(
                    st.session_state["fpl_copilot_messages"],
                    conversation_state=st.session_state["fpl_copilot_context"],
                )
                st.markdown(answer)
                if sources:
                    st.caption("Data checked: " + ", ".join(sources))
                st.session_state["fpl_copilot_messages"].append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception:
                message = (
                    "I could not answer that question right now. Please try "
                    "again in a moment."
                )
                st.error(message)
                st.session_state["fpl_copilot_messages"].append(
                    {"role": "assistant", "content": message}
                )
