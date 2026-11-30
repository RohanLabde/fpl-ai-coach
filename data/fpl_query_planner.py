"""Structured planning for FPL Copilot questions.

The language model may interpret natural language, but it cannot choose arbitrary
database operations.  Its output is constrained to a small query-plan contract
which this module validates before the application executes any read-only tool.
"""

import json
import re

from data.fpl_intents import route_fpl_question


_ALLOWED_INTENTS = {
    "data_status",
    "leaderboard",
    "player_form",
    "player_profile",
    "upcoming_fixtures",
    "compare_players",
    "team_fixture_horizon",
    "team_strength",
    "fpl_picks",
    "unsupported",
}
_ALLOWED_POSITIONS = {"GKP", "DEF", "MID", "FWD", "NONE"}
_ALLOWED_METRICS = {
    "attacking",
    "points",
    "xgi",
    "goals",
    "assists",
    "threat",
    "creativity",
    "defensive",
    "clean_sheets",
    "defensive_contribution",
    "goalkeeping",
    "NONE",
}
_ALLOWED_SCOPES = {
    "performance",
    "attacking_form",
    "defensive_form",
    "goalkeeping_form",
    "fpl_points",
    "player_research",
    "fixture_research",
    "fixture_horizon",
    "team_attacking_form",
    "team_defensive_form",
    "team_attacking_season",
    "team_defensive_season",
    "data_coverage",
    "fpl_pick_research",
    "recent_form",
    "unknown",
}
_ALLOWED_DIRECTIONS = {"strongest", "weakest"}

PLANNER_INSTRUCTIONS = """
You are the query planner for FPL Copilot. Convert the user's FPL question into
one safe, structured plan. Do not answer the question, do not invent facts, do
not call tools, and do not write SQL.

Use these intents only:
- data_status: data coverage, freshness, seasons available.
- leaderboard: a current-season ranking of players.
- player_form: finalized recent form for one named player.
- player_profile: current price, availability, ownership, team, or status for
  one named player.
- upcoming_fixtures: future fixtures for one named player.
- compare_players: comparison of two to four explicitly named players.
- team_fixture_horizon: rank all teams by the difficulty of their next N fixtures.
- team_strength: rank teams by attacking or defensive strength/weakness, either
  over a recent gameweek window or across the current season.
- fpl_picks: transparent, non-personal MID or DEF candidate ranking using
  recent finalized form, upcoming fixture difficulty, price, and starts.
- unsupported: transfer, captaincy, squad, chip, or injury/line-up advice that
  cannot be grounded with the currently available data.

Position-aware ranking defaults:
- Any position + unspecified "top" or "best" -> FPL points.
- No position + unspecified "best" -> FPL points.
Explicit wording such as defensive form, goalkeeping form, goals, assists,
clean sheets, defensive contribution, FPL points, threat, creativity, xGI, or
attacking always overrides a default. For example, "top defenders" means FPL
points; "best defensive defenders" means the defensive profile.

Use current_season for player rankings. Use team_fixture_horizon for questions
such as "which team has the easiest next five fixtures"; set gameweeks to that
fixture horizon. Use team_strength for "best/strongest" or "weakest/worst"
attacks or defences. Set direction to strongest or weakest. For "this season"
or "current season", set scope to team_attacking_season or
team_defensive_season. Otherwise use team_attacking_form or
team_defensive_form and gameweeks as the recent form window.
Use player_form for questions about a player's last N gameweeks, defaulting to
5. Set form_window to gameweeks unless the user explicitly asks for matches or
fixtures; then set form_window to matches. A match window must return separate
fixture rows, including both fixtures in a double gameweek. Include only names
that are explicitly
present in the question or clearly resolved from the supplied conversation
context. Return unsupported rather than guessing a player or claiming the app
can see the user's FPL team.
Use fpl_picks only for midfielders or defenders when the question explicitly
asks for FPL picks/options/value, supplies a budget, or combines a position
with upcoming fixtures.
Set max_price only when the user supplies a budget in £m. For fpl_picks,
gameweeks is the future-fixture horizon and form_gameweeks is the separate
recent-form window; default form_gameweeks to 3. This is not transfer advice:
it is a transparent candidate list.
""".strip()

QUERY_PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "intent": {"type": "string", "enum": sorted(_ALLOWED_INTENTS)},
        "player_names": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 4,
        },
        "position": {"type": "string", "enum": sorted(_ALLOWED_POSITIONS)},
        "metric": {"type": "string", "enum": sorted(_ALLOWED_METRICS)},
        "scope": {"type": "string", "enum": sorted(_ALLOWED_SCOPES)},
        "direction": {"type": "string", "enum": sorted(_ALLOWED_DIRECTIONS)},
        "gameweeks": {"type": "integer", "minimum": 1, "maximum": 10},
        "form_gameweeks": {"type": "integer", "minimum": 1, "maximum": 10},
        "form_window": {"type": "string", "enum": ["gameweeks", "matches"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 15},
        "max_price": {"type": ["number", "null"], "minimum": 3, "maximum": 20},
        "needs_clarification": {"type": "boolean"},
        "clarification": {"type": "string"},
    },
    "required": [
        "intent",
        "player_names",
        "position",
        "metric",
        "scope",
        "direction",
        "gameweeks",
        "form_gameweeks",
        "form_window",
        "limit",
        "max_price",
        "needs_clarification",
        "clarification",
    ],
}



_NUMBER_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def normalise_question_text(question):
    """Normalize harmless FPL language variation before intent interpretation."""
    normalized = str(question or "")
    normalized = normalized.replace("’", "'").replace("–", "-").replace("—", "-")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for word, number in _NUMBER_WORDS.items():
        normalized = re.sub(
            r"\b" + word + r"\b", number, normalized, flags=re.IGNORECASE
        )
    normalized = re.sub(r"\bgame[\s-]*weeks?\b", "gameweeks", normalized)
    normalized = re.sub(r"\bgws?\s*(\d{1,2})\b", r"gameweek \1", normalized)
    normalized = re.sub(r"\b(\d{1,2})\s*gws?\b", r"\1 gameweeks", normalized)
    return normalized


def _plan_from_routed_question(question):
    """Translate every deterministic route into the common query-plan contract."""
    routed = route_fpl_question(normalise_question_text(question))
    if not routed:
        return None

    arguments = routed.get("arguments", {})
    intent = routed.get("intent")
    raw = {
        "intent": {
            "current_season_leaderboard": "leaderboard",
        }.get(intent, intent),
        "player_names": [],
        "position": arguments.get("position") or "NONE",
        "metric": arguments.get("metric") or "NONE",
        "scope": {
            "data_status": "data_coverage",
            "current_season_leaderboard": (
                "recent_form"
                if arguments.get("recent_gameweeks") is not None
                else "performance"
            ),
            "team_fixture_horizon": "fixture_horizon",
            "team_strength": (
                "team_attacking_season"
                if arguments.get("metric") == "attacking"
                else "team_defensive_season"
            ) if arguments.get("scope") == "season" else (
                "team_attacking_form"
                if arguments.get("metric") == "attacking"
                else "team_defensive_form"
            ),
            "fpl_picks": "fpl_pick_research",
        }.get(intent, "unknown"),
        "direction": arguments.get("direction", "strongest"),
        "gameweeks": arguments.get(
            "recent_gameweeks",
            arguments.get("gameweeks", arguments.get("horizon", 5)),
        ),
        "form_gameweeks": arguments.get("form_gameweeks", 3),
        "form_window": "gameweeks" if arguments.get("window") == "gameweeks" else "matches",
        "limit": arguments.get("limit", 10),
        "max_price": arguments.get("max_price"),
        "needs_clarification": False,
        "clarification": "",
    }
    return normalise_query_plan(raw)



def _default_metric(position):
    return "points"


def _clean_player_names(names):
    cleaned = []
    for name in names if isinstance(names, list) else []:
        text = re.sub(r"\s+", " ", str(name)).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned[:4]


def _bounded_int(value, lower, upper, default):
    try:
        return max(lower, min(int(value), upper))
    except (TypeError, ValueError):
        return default


def _bounded_price(value):
    try:
        return max(3.0, min(float(value), 20.0))
    except (TypeError, ValueError):
        return None


_PROFILE_SIGNAL_WORDS = (
    "price",
    "ownership",
    "owned",
    "availability",
    "available",
    "status",
    "current form",
    "selected by",
)


def _deterministic_profile_plan(question):
    """Handle common possessive player-profile wording without model routing."""
    normalized = " ".join(str(question).lower().split())
    if not any(signal in normalized for signal in _PROFILE_SIGNAL_WORDS):
        return None

    match = re.search(r"\b([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’-]{1,})[’']s\b", str(question))
    if not match:
        return None

    name = match.group(1)
    if name.casefold() in {"team", "player", "fpl"}:
        return None
    return normalise_query_plan(
        {
            "intent": "player_profile",
            "player_names": [name],
            "position": "NONE",
            "metric": "NONE",
            "scope": "player_research",
            "gameweeks": 5,
            "limit": 10,
            "max_price": None,
            "needs_clarification": False,
            "clarification": "",
        }
    )


_PLAYER_FORM_PATTERN = re.compile(
    r"^\s*how\s+has\s+"
    r"(?P<name>[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’-]*(?:\s+[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’-]*){0,3})"
    r"\s+performed"
    r"(?:\s+(?:(?:over|in|during)\s+)?(?:the\s+)?(?:last|recent)\s+"
    r"(?P<gameweeks>\d{1,2})\s+(?P<window>game\s*weeks?|matches?))?\s*[?!.]*\s*$",
    re.IGNORECASE,
)


def _deterministic_player_form_plan(question):
    """Route explicit 'How has [player] performed?' form questions locally."""
    match = _PLAYER_FORM_PATTERN.match(str(question))
    if not match:
        return None

    return normalise_query_plan(
        {
            "intent": "player_form",
            "player_names": [match.group("name")],
            "position": "NONE",
            "metric": "NONE",
            "scope": "performance",
            "gameweeks": match.group("gameweeks") or 5,
            "form_window": (
                "matches"
                if (match.group("window") or "").lower().startswith("match")
                else "gameweeks"
            ),
            "limit": 10,
            "max_price": None,
            "needs_clarification": False,
            "clarification": "",
        }
    )


_COMPARE_PLAYERS_PATTERN = re.compile(
    r"^\s*(?:compare|comparison\s+of)"
    r"(?:\s+(?:stats?|statistics))?(?:\s+for)?\s+(?P<names>.+?)"
    r"(?:\s+(?:for|in|over)\s+(?:the\s+)?"
    r"(?:current\s+season|(?:last|recent)\s+\d{1,2}\s+game\s*weeks?))?"
    r"\s*[?!.]*\s*$",
    re.IGNORECASE,
)


def _requested_comparison_gameweeks(question):
    """Return an explicit recent comparison window, if the user supplied one."""
    match = re.search(
        r"\b(?:last|recent)\s+(\d{1,2})\s+game\s*weeks?\b",
        str(question),
        re.IGNORECASE,
    )
    if not match:
        return None
    return _bounded_int(match.group(1), 1, 10, 5)


def _deterministic_comparison_plan(question):
    """Route simple two-to-four player comparisons without model variation."""
    match = _COMPARE_PLAYERS_PATTERN.match(str(question))
    if not match:
        return None

    names = [
        part.strip()
        for part in re.split(r"\s*,\s*|\s+(?:and|&)\s+", match.group("names"))
        if part.strip()
    ]
    if not 2 <= len(names) <= 4:
        return None

    recent_gameweeks = _requested_comparison_gameweeks(question)
    return normalise_query_plan(
        {
            "intent": "compare_players",
            "player_names": names,
            "position": "NONE",
            "metric": "NONE",
            "scope": "recent_form" if recent_gameweeks is not None else "player_research",
            "gameweeks": recent_gameweeks or 5,
            "limit": 10,
            "max_price": None,
            "needs_clarification": False,
            "clarification": "",
        }
    )


def normalise_query_plan(raw):
    """Validate a model plan and apply safe, position-aware defaults."""
    raw = raw if isinstance(raw, dict) else {}
    intent = raw.get("intent") if raw.get("intent") in _ALLOWED_INTENTS else "unsupported"
    position = raw.get("position") if raw.get("position") in _ALLOWED_POSITIONS else "NONE"
    metric = raw.get("metric") if raw.get("metric") in _ALLOWED_METRICS else "NONE"
    scope = raw.get("scope") if raw.get("scope") in _ALLOWED_SCOPES else "unknown"
    direction = (
        raw.get("direction")
        if raw.get("direction") in _ALLOWED_DIRECTIONS
        else "strongest"
    )
    names = _clean_player_names(raw.get("player_names"))

    if intent == "leaderboard" and metric == "NONE":
        metric = _default_metric(position)
    if intent == "team_strength" and metric not in {"attacking", "defensive"}:
        metric = "attacking"
    clarification = str(raw.get("clarification") or "").strip()
    needs_clarification = bool(raw.get("needs_clarification"))
    if intent == "fpl_picks":
        if position not in {"MID", "DEF"}:
            intent = "unsupported"
            needs_clarification = True
            clarification = (
                "I can currently provide transparent FPL pick candidates for "
                "midfielders or defenders."
            )
        elif scope == "unknown":
            scope = "fpl_pick_research"
    if intent == "leaderboard" and scope == "unknown":
        if metric == "points":
            scope = "fpl_points"
        else:
            scope = {
                "DEF": "defensive_form",
                "GKP": "goalkeeping_form",
                "MID": "attacking_form",
                "FWD": "attacking_form",
            }.get(position, "fpl_points")


    required_names = {
        "player_form": 1,
        "player_profile": 1,
        "upcoming_fixtures": 1,
        "compare_players": 2,
    }
    if intent in required_names and len(names) < required_names[intent]:
        intent = "unsupported"
        needs_clarification = True
        clarification = (
            "Please name the player" if required_names.get(raw.get("intent")) == 1
            else "Please name the two players you want to compare."
        )
    elif intent in {"player_form", "player_profile", "upcoming_fixtures"}:
        # A single-player lookup must never silently switch to another name.
        names = names[:1]

    return {
        "intent": intent,
        "player_names": names,
        "position": None if position == "NONE" else position,
        "metric": None if metric == "NONE" else metric,
        "scope": scope,
        "direction": direction,
        "gameweeks": _bounded_int(raw.get("gameweeks"), 1, 10, 5),
        "form_gameweeks": _bounded_int(raw.get("form_gameweeks"), 1, 10, 3),
        "form_window": (
            raw.get("form_window")
            if raw.get("form_window") in {"gameweeks", "matches"}
            else "gameweeks"
        ),
        "limit": _bounded_int(raw.get("limit"), 1, 15, 10),
        "max_price": _bounded_price(raw.get("max_price")) if intent == "fpl_picks" else None,
        "needs_clarification": needs_clarification,
        "clarification": clarification,
    }


def plan_fpl_question(client, model, question, conversation_context=""):
    """Ask OpenAI for a constrained plan, then validate it locally."""
    normalized_question = normalise_question_text(question)
    deterministic_profile = _deterministic_profile_plan(normalized_question)
    if deterministic_profile:
        return deterministic_profile

    deterministic_player_form = _deterministic_player_form_plan(normalized_question)
    if deterministic_player_form:
        return deterministic_player_form

    deterministic_comparison = _deterministic_comparison_plan(normalized_question)
    if deterministic_comparison:
        return deterministic_comparison

    routed_plan = _plan_from_routed_question(normalized_question)
    if routed_plan:
        return routed_plan

    response = client.responses.create(
        model=model,
        instructions=PLANNER_INSTRUCTIONS,
        input=[
            {
                "role": "user",
                "content": (
                    "Conversation context (may be empty):\n"
                    f"{conversation_context}\n\n"
                    "Current user question:\n"
                    f"{question}"
                ),
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "fpl_query_plan",
                "strict": True,
                "schema": QUERY_PLAN_SCHEMA,
            }
        },
        max_output_tokens=350,
        store=False,
    )
    try:
        return normalise_query_plan(json.loads(response.output_text))
    except (TypeError, ValueError, json.JSONDecodeError):
        return normalise_query_plan({"intent": "unsupported"})
