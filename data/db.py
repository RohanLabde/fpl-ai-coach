import logging
import unicodedata
from difflib import SequenceMatcher

import streamlit as st
import pandas as pd
from sqlalchemy import text
from collections import Counter


LOGGER = logging.getLogger(__name__)

_NAME_TRANSLITERATION = str.maketrans(
    {
        "æ": "ae",
        "œ": "oe",
        "ø": "o",
        "ð": "d",
        "đ": "d",
        "þ": "th",
        "ł": "l",
    }
)
_SQL_ACCENTED_NAME_CHARACTERS = "àáâãäåāăąçćčďèéêëēĕėęěĝğíìîïīĭįıķĺľńñňóòôõöōŏőřśšşťúùûüūŭůűųýÿźž"
_SQL_PLAIN_NAME_CHARACTERS = "aaaaaaaaacccdeeeeeeeeeggiiiiiiiikllnnnoooooooorssstuuuuuuuuuyyzz"


def _normalise_player_name(value):
    """Return a search key that tolerates common FPL name spellings."""
    decomposed = unicodedata.normalize("NFKD", str(value).casefold())
    without_marks = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    return without_marks.translate(_NAME_TRANSLITERATION)


def _normalised_player_name_sql(column):
    """Build the matching PostgreSQL normalization for a trusted column name."""
    return (
        "REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE("
        f"TRANSLATE(LOWER(COALESCE({column}, '')), "
        f"'{_SQL_ACCENTED_NAME_CHARACTERS}', "
        f"'{_SQL_PLAIN_NAME_CHARACTERS}'), "
        "'ß', 'ss'), 'æ', 'ae'), 'œ', 'oe'), 'ø', 'o'), "
        "'ð', 'd'), 'đ', 'd'), 'þ', 'th')"
    )


def get_database_connection():

    return st.connection(
        "fpl_db",
        type="sql"
    )


def save_players(players):

    conn = get_database_connection()

    sql = text(
        """
        INSERT INTO players (
            player_id,
            first_name,
            second_name,
            team_id,
            team_name,
            position,
            price,
            total_points,
            form,
            selected_by_percent
        )
        VALUES (
            :player_id,
            :first_name,
            :second_name,
            :team_id,
            :team_name,
            :position,
            :price,
            :total_points,
            :form,
            :selected_by_percent
        )
        ON CONFLICT (player_id)
        DO UPDATE SET
            first_name = EXCLUDED.first_name,
            second_name = EXCLUDED.second_name,
            team_id = EXCLUDED.team_id,
            team_name = EXCLUDED.team_name,
            position = EXCLUDED.position,
            price = EXCLUDED.price,
            total_points = EXCLUDED.total_points,
            form = EXCLUDED.form,
            selected_by_percent = EXCLUDED.selected_by_percent
        """
    )

    with conn.session as session:

        for _, player in players.iterrows():

            session.execute(
                sql,
                {
                    "player_id": int(player["id"]),
                    "first_name": player["first_name"],
                    "second_name": player["second_name"],
                    "team_id": int(player["team"]),
                    "team_name": player["team_name"],
                    "position": player["position"],
                    "price": float(player["price"]),
                    "total_points": int(player["total_points"]),
                    "form": float(player["form"] or 0),
                    "selected_by_percent": float(
                        player["selected_by_percent"] or 0
                    )
                }
            )

        session.commit()


def save_historical_data(records):

    conn = get_database_connection()

    sql = text(
        """
        INSERT INTO player_gameweek (
            season,
            gameweek,
            player_id,
            player_name,
            position,
            team_id,
            team_code,
            team_name,
            fixture_id,
            fixture_code,
            opponent_team_id,
            was_home,
            minutes,
            starts,
            total_points,
            goals_scored,
            assists,
            clean_sheets,
            goals_conceded,
            own_goals,
            penalties_saved,
            penalties_missed,
            saves,
            yellow_cards,
            red_cards,
            bonus,
            bps,
            influence,
            creativity,
            threat,
            ict_index,
            clearances_blocks_interceptions,
            recoveries,
            tackles,
            defensive_contribution,
            expected_goals,
            expected_assists,
            expected_goal_involvements,
            expected_goals_conceded,
            price,
            transfers_balance,
            selected,
            transfers_in,
            transfers_out
        )
        VALUES (
            :season,
            :gameweek,
            :player_id,
            :player_name,
            :position,
            :team_id,
            :team_code,
            :team_name,
            :fixture_id,
            :fixture_code,
            :opponent_team_id,
            :was_home,
            :minutes,
            :starts,
            :total_points,
            :goals_scored,
            :assists,
            :clean_sheets,
            :goals_conceded,
            :own_goals,
            :penalties_saved,
            :penalties_missed,
            :saves,
            :yellow_cards,
            :red_cards,
            :bonus,
            :bps,
            :influence,
            :creativity,
            :threat,
            :ict_index,
            :clearances_blocks_interceptions,
            :recoveries,
            :tackles,
            :defensive_contribution,
            :expected_goals,
            :expected_assists,
            :expected_goal_involvements,
            :expected_goals_conceded,
            :price,
            :transfers_balance,
            :selected,
            :transfers_in,
            :transfers_out
        )
        ON CONFLICT (
            season,
            gameweek,
            player_id,
            fixture_id
        )
        DO UPDATE SET
            player_name = EXCLUDED.player_name,
            position = EXCLUDED.position,
            team_id = EXCLUDED.team_id,
            team_code = EXCLUDED.team_code,
            team_name = EXCLUDED.team_name,
            fixture_code = EXCLUDED.fixture_code,
            opponent_team_id = EXCLUDED.opponent_team_id,
            was_home = EXCLUDED.was_home,
            minutes = EXCLUDED.minutes,
            starts = EXCLUDED.starts,
            total_points = EXCLUDED.total_points,
            goals_scored = EXCLUDED.goals_scored,
            assists = EXCLUDED.assists,
            clean_sheets = EXCLUDED.clean_sheets,
            goals_conceded = EXCLUDED.goals_conceded,
            own_goals = EXCLUDED.own_goals,
            penalties_saved = EXCLUDED.penalties_saved,
            penalties_missed = EXCLUDED.penalties_missed,
            saves = EXCLUDED.saves,
            yellow_cards = EXCLUDED.yellow_cards,
            red_cards = EXCLUDED.red_cards,
            bonus = EXCLUDED.bonus,
            bps = EXCLUDED.bps,
            influence = EXCLUDED.influence,
            creativity = EXCLUDED.creativity,
            threat = EXCLUDED.threat,
            ict_index = EXCLUDED.ict_index,
            clearances_blocks_interceptions =
                EXCLUDED.clearances_blocks_interceptions,
            recoveries = EXCLUDED.recoveries,
            tackles = EXCLUDED.tackles,
            defensive_contribution =
                EXCLUDED.defensive_contribution,
            expected_goals = EXCLUDED.expected_goals,
            expected_assists = EXCLUDED.expected_assists,
            expected_goal_involvements =
                EXCLUDED.expected_goal_involvements,
            expected_goals_conceded =
                EXCLUDED.expected_goals_conceded,
            price = EXCLUDED.price,
            transfers_balance = EXCLUDED.transfers_balance,
            selected = EXCLUDED.selected,
            transfers_in = EXCLUDED.transfers_in,
            transfers_out = EXCLUDED.transfers_out
        """
    )

    data = records.to_dict(
        orient="records"
    )

    batch_size = 500
    total = len(data)

    with conn.session as session:

        for start in range(
            0,
            total,
            batch_size
        ):

            batch = data[
                start:start + batch_size
            ]

            session.execute(
                sql,
                batch
            )

            session.commit()

    return total


# The new implementation is deliberately column-driven: adding a feature only
# requires updating this one source of truth, avoiding mismatched INSERT,
# VALUES, and ON CONFLICT lists.
_CORE_PREDICTION_FEATURE_COLUMNS = [
    "season", "gameweek", "player_id", "player_name", "position",
    "team_id", "team_name",
    "next_1gw_fixture_count", "next_1gw_avg_fdr",
    "next_1gw_home_count", "next_1gw_away_count",
    "next_1gw_opponent_avg_5fixture_goals_conceded",
    "next_1gw_opponent_avg_5fixture_clean_sheet_rate",
    "next_1gw_team_avg_5fixture_goals_conceded",
    "next_1gw_team_avg_5fixture_clean_sheet_rate",
    "next_1gw_opponent_avg_5fixture_goals_scored",
    "previous_gw_points", "rolling_3gw_points", "rolling_5gw_points",
    "rolling_10gw_points", "previous_gw_xg", "rolling_3gw_xg",
    "rolling_5gw_xg", "rolling_10gw_xg", "previous_gw_xa",
    "rolling_3gw_xa", "rolling_5gw_xa", "rolling_10gw_xa",
    "previous_gw_xgi", "rolling_3gw_xgi", "rolling_5gw_xgi",
    "rolling_10gw_xgi", "previous_gw_minutes", "rolling_3gw_minutes",
    "rolling_5gw_minutes", "rolling_10gw_minutes", "previous_gw_starts",
    "rolling_3gw_starts", "rolling_5gw_starts", "rolling_10gw_starts",
    "rolling_3gw_start_rate", "rolling_5gw_start_rate",
    "rolling_10gw_start_rate", "previous_gw_played",
    "previous_gw_60_minute_appearance",
    "rolling_3gw_minutes_per_fixture", "rolling_5gw_minutes_per_fixture",
    "rolling_10gw_minutes_per_fixture", "rolling_3gw_play_rate",
    "rolling_5gw_play_rate", "rolling_10gw_play_rate",
    "rolling_3gw_60_minute_appearance_rate",
    "rolling_5gw_60_minute_appearance_rate",
    "rolling_10gw_60_minute_appearance_rate",
    "minutes_trend_3gw_vs_10gw", "start_rate_trend_3gw_vs_10gw",
    "expected_minutes_per_fixture", "expected_minutes_next_gw",
    "next_gw_points",
]
_PLAYER_CONTEXT_METRICS = [
    "goals_scored", "assists", "clean_sheets", "bonus", "threat",
    "creativity", "defensive_contribution",
]
_PLAYER_CONTEXT_FEATURE_COLUMNS = [
    f"previous_gw_{metric}" for metric in _PLAYER_CONTEXT_METRICS
] + [
    f"rolling_{window}gw_{metric}"
    for metric in _PLAYER_CONTEXT_METRICS for window in (3, 5, 10)
] + [
    f"rolling_{window}gw_{metric}_per_90"
    for window in (3, 5)
    for metric in (
        "xgi", "goals_scored", "assists", "threat", "creativity",
        "defensive_contribution",
    )
]
PREDICTION_FEATURE_COLUMNS = (
    _CORE_PREDICTION_FEATURE_COLUMNS[:-1]
    + _PLAYER_CONTEXT_FEATURE_COLUMNS
    + ["next_gw_points"]
)

# These columns are deliberately checked before and after every rebuild.  They
# cover player attacking output, defensive output, and fixture context without
# logging any credentials or sensitive connection details.
PREDICTION_FEATURE_AUDIT_COLUMNS = [
    "previous_gw_goals_scored",
    "rolling_3gw_goals_scored",
    "previous_gw_clean_sheets",
    "rolling_3gw_clean_sheets",
    "previous_gw_threat",
    "rolling_3gw_creativity",
    "rolling_3gw_xgi_per_90",
    "rolling_3gw_defensive_contribution",
    "next_1gw_team_avg_5fixture_goals_conceded",
    "next_1gw_opponent_avg_5fixture_goals_scored",
    "expected_minutes_per_fixture",
    "expected_minutes_next_gw",
]


def save_prediction_features(features):
    """Atomically replace feature rows and verify the saved feature values."""
    missing = [
        column for column in PREDICTION_FEATURE_COLUMNS
        if column not in features.columns
    ]
    if missing:
        raise ValueError(
            f"Prediction features are missing database columns: {missing}"
        )

    records = (
        features[PREDICTION_FEATURE_COLUMNS]
        .astype(object)
        .where(pd.notna(features[PREDICTION_FEATURE_COLUMNS]), None)
        .to_dict(orient="records")
    )
    if not records:
        return 0

    pre_save_counts = {
        column: sum(row[column] is not None for row in records)
        for column in PREDICTION_FEATURE_AUDIT_COLUMNS
    }
    print(
        f"DEBUG: pre-save populated feature counts = {pre_save_counts}",
        flush=True,
    )
    empty_pre_save_columns = [
        column
        for column, count in pre_save_counts.items()
        if count == 0
    ]
    if empty_pre_save_columns:
        raise ValueError(
            "Feature dataframe has no populated values for: "
            f"{empty_pre_save_columns}"
        )

    keys = [(row["season"], row["gameweek"], row["player_id"]) for row in records]
    if len(keys) != len(set(keys)):
        raise ValueError(
            "Feature dataframe contains duplicate (season, gameweek, player_id) keys."
        )

    column_sql = ", ".join(PREDICTION_FEATURE_COLUMNS)
    value_sql = ", ".join(f":{column}" for column in PREDICTION_FEATURE_COLUMNS)
    update_sql = ", ".join(
        f"{column} = EXCLUDED.{column}"
        for column in PREDICTION_FEATURE_COLUMNS
        if column not in {"season", "gameweek", "player_id"}
    )
    insert_sql = text(
        f"""
        INSERT INTO prediction_features ({column_sql})
        VALUES ({value_sql})
        ON CONFLICT (season, gameweek, player_id)
        DO UPDATE SET {update_sql}
        """
    )
    delete_sql = text(
        "DELETE FROM prediction_features WHERE season = :season"
    )
    seasons = sorted({row["season"] for row in records})
    expected_rows_by_season = Counter(row["season"] for row in records)
    audit_select_list = ", ".join(
        ["COUNT(*) AS total_rows"]
        + [f"COUNT({column}) AS {column}" for column in PREDICTION_FEATURE_AUDIT_COLUMNS]
    )
    audit_sql = text(
        f"""
        SELECT {audit_select_list}
        FROM prediction_features
        WHERE season = :season
        """
    )

    conn = get_database_connection()
    with conn.session as session:
        committed = False
        try:
            print(
                f"DEBUG: replacing prediction features for seasons = {seasons}",
                flush=True,
            )
            for season in seasons:
                session.execute(delete_sql, {"season": season})
            total_batches = (len(records) + 499) // 500
            for start in range(0, len(records), 500):
                batch_number = start // 500 + 1
                print(
                    f"DEBUG: inserting prediction feature batch "
                    f"{batch_number}/{total_batches}",
                    flush=True,
                )
                session.execute(insert_sql, records[start:start + 500])
            session.commit()
            committed = True

            for season in seasons:
                audit = dict(
                    session.execute(
                        audit_sql,
                        {"season": season},
                    ).mappings().one()
                )
                print(
                    f"DEBUG: post-commit feature audit for {season} = {audit}",
                    flush=True,
                )
                missing_saved_columns = [
                    column
                    for column in PREDICTION_FEATURE_AUDIT_COLUMNS
                    if audit[column] == 0
                ]
                if audit["total_rows"] != expected_rows_by_season[season]:
                    raise RuntimeError(
                        f"Post-commit row-count mismatch for {season}: "
                        f"expected {expected_rows_by_season[season]}, "
                        f"saved {audit['total_rows']}."
                    )
                if missing_saved_columns:
                    raise RuntimeError(
                        f"Post-commit audit found blank saved columns for "
                        f"{season}: {missing_saved_columns}."
                    )
        except Exception:
            if not committed:
                session.rollback()
                print(
                    "DEBUG: prediction feature rebuild rolled back",
                    flush=True,
                )
            else:
                print(
                    "DEBUG: prediction feature rebuild committed, but the "
                    "post-commit audit failed",
                    flush=True,
                )
            raise

    return len(records)


def _save_prediction_features_legacy(features):

    conn = get_database_connection()

    print(
        "DEBUG: save_prediction_features started",
        flush=True
    )

    print(
        f"DEBUG: total feature rows = {len(features)}",
        flush=True
    )

    sql = text(
        """
        INSERT INTO prediction_features (
            season,
            gameweek,
            player_id,
            player_name,
            position,
            team_id,
            team_name,
            next_1gw_fixture_count,
            next_1gw_avg_fdr,
            next_1gw_home_count,
            next_1gw_away_count,
            next_1gw_opponent_avg_5fixture_goals_conceded,
            next_1gw_opponent_avg_5fixture_clean_sheet_rate,
            
            previous_gw_points,
            rolling_3gw_points,
            rolling_5gw_points,
            rolling_10gw_points,

            previous_gw_xg,
            rolling_3gw_xg,
            rolling_5gw_xg,
            rolling_10gw_xg,

            previous_gw_xa,
            rolling_3gw_xa,
            rolling_5gw_xa,
            rolling_10gw_xa,

            previous_gw_xgi,
            rolling_3gw_xgi,
            rolling_5gw_xgi,
            rolling_10gw_xgi,

            previous_gw_minutes,
            rolling_3gw_minutes,
            rolling_5gw_minutes,
            rolling_10gw_minutes,

            previous_gw_starts,
            rolling_3gw_starts,
            rolling_5gw_starts,
            rolling_10gw_starts,

            rolling_3gw_start_rate,
            rolling_5gw_start_rate,
            rolling_10gw_start_rate,

            next_gw_points
        )
        VALUES (
            :season,
            :gameweek,
            :player_id,
            :player_name,
            :position,
            :team_id,
            :team_name,
            :next_1gw_fixture_count,
            :next_1gw_avg_fdr,
            :next_1gw_home_count,
            :next_1gw_away_count,
            :next_1gw_opponent_avg_5fixture_goals_conceded,
            :next_1gw_opponent_avg_5fixture_clean_sheet_rate,
            
            :previous_gw_points,
            :rolling_3gw_points,
            :rolling_5gw_points,
            :rolling_10gw_points,

            :previous_gw_xg,
            :rolling_3gw_xg,
            :rolling_5gw_xg,
            :rolling_10gw_xg,

            :previous_gw_xa,
            :rolling_3gw_xa,
            :rolling_5gw_xa,
            :rolling_10gw_xa,

            :previous_gw_xgi,
            :rolling_3gw_xgi,
            :rolling_5gw_xgi,
            :rolling_10gw_xgi,

            :previous_gw_minutes,
            :rolling_3gw_minutes,
            :rolling_5gw_minutes,
            :rolling_10gw_minutes,

            :previous_gw_starts,
            :rolling_3gw_starts,
            :rolling_5gw_starts,
            :rolling_10gw_starts,

            :rolling_3gw_start_rate,
            :rolling_5gw_start_rate,
            :rolling_10gw_start_rate,

            :next_gw_points
        )
        ON CONFLICT (
            season,
            gameweek,
            player_id
        )
        DO UPDATE SET
            player_name = EXCLUDED.player_name,
            position = EXCLUDED.position,
            team_id = EXCLUDED.team_id,
            team_name = EXCLUDED.team_name,

            next_1gw_fixture_count = EXCLUDED.next_1gw_fixture_count,
            next_1gw_avg_fdr = EXCLUDED.next_1gw_avg_fdr,
            next_1gw_home_count = EXCLUDED.next_1gw_home_count,
            next_1gw_away_count = EXCLUDED.next_1gw_away_count,
            next_1gw_opponent_avg_5fixture_goals_conceded = EXCLUDED.next_1gw_opponent_avg_5fixture_goals_conceded,
            next_1gw_opponent_avg_5fixture_clean_sheet_rate = EXCLUDED.next_1gw_opponent_avg_5fixture_clean_sheet_rate,
            previous_gw_points = EXCLUDED.previous_gw_points,
            rolling_3gw_points = EXCLUDED.rolling_3gw_points,
            rolling_5gw_points = EXCLUDED.rolling_5gw_points,
            rolling_10gw_points = EXCLUDED.rolling_10gw_points,

            previous_gw_xg = EXCLUDED.previous_gw_xg,
            rolling_3gw_xg = EXCLUDED.rolling_3gw_xg,
            rolling_5gw_xg = EXCLUDED.rolling_5gw_xg,
            rolling_10gw_xg = EXCLUDED.rolling_10gw_xg,

            previous_gw_xa = EXCLUDED.previous_gw_xa,
            rolling_3gw_xa = EXCLUDED.rolling_3gw_xa,
            rolling_5gw_xa = EXCLUDED.rolling_5gw_xa,
            rolling_10gw_xa = EXCLUDED.rolling_10gw_xa,

            previous_gw_xgi = EXCLUDED.previous_gw_xgi,
            rolling_3gw_xgi = EXCLUDED.rolling_3gw_xgi,
            rolling_5gw_xgi = EXCLUDED.rolling_5gw_xgi,
            rolling_10gw_xgi = EXCLUDED.rolling_10gw_xgi,

            previous_gw_minutes = EXCLUDED.previous_gw_minutes,
            rolling_3gw_minutes = EXCLUDED.rolling_3gw_minutes,
            rolling_5gw_minutes = EXCLUDED.rolling_5gw_minutes,
            rolling_10gw_minutes = EXCLUDED.rolling_10gw_minutes,

            previous_gw_starts = EXCLUDED.previous_gw_starts,
            rolling_3gw_starts = EXCLUDED.rolling_3gw_starts,
            rolling_5gw_starts = EXCLUDED.rolling_5gw_starts,
            rolling_10gw_starts = EXCLUDED.rolling_10gw_starts,

            rolling_3gw_start_rate =
                EXCLUDED.rolling_3gw_start_rate,
            rolling_5gw_start_rate =
                EXCLUDED.rolling_5gw_start_rate,
            rolling_10gw_start_rate =
                EXCLUDED.rolling_10gw_start_rate,

            next_gw_points = EXCLUDED.next_gw_points
        """
    )

    delete_sql = text(
        """
        DELETE FROM prediction_features
        WHERE season = :season
        """
    )

    data = features.to_dict(
        orient="records"
    )

    if not data:
        print(
            "DEBUG: no prediction feature rows to save",
            flush=True
        )
        return 0

    seasons = sorted(
        {
            row["season"]
            for row in data
        }
    )

    keys = [
        (
            row["season"],
            row["gameweek"],
            row["player_id"]
        )
        for row in data
    ]

    key_counts = Counter(keys)

    duplicate_keys = {
        key: count
        for key, count in key_counts.items()
        if count > 1
    }

    duplicate_record_count = sum(
        count - 1
        for count in key_counts.values()
        if count > 1
    )

    print(
        f"DEBUG: rebuilding seasons = {seasons}",
        flush=True
    )

    print(
        f"DEBUG: unique (season, gameweek, player_id) keys = "
        f"{len(key_counts)}",
        flush=True
    )

    print(
        f"DEBUG: duplicate key records = "
        f"{duplicate_record_count}",
        flush=True
    )

    print(
        f"DEBUG: number of duplicated keys = "
        f"{len(duplicate_keys)}",
        flush=True
    )

    if duplicate_keys:
        raise ValueError(
            "Feature dataframe contains duplicate "
            "(season, gameweek, player_id) keys."
        )

    batch_size = 500
    total = len(data)
    total_batches = (
        total + batch_size - 1
    ) // batch_size

    print(
        "DEBUG: attempting to open database session",
        flush=True
    )

    with conn.session as session:

        try:

            print(
                "DEBUG: database session opened",
                flush=True
            )

            for season in seasons:

                print(
                    f"DEBUG: deleting existing "
                    f"prediction features for {season}",
                    flush=True
                )

                session.execute(
                    delete_sql,
                    {"season": season}
                )

            for start in range(
                0,
                total,
                batch_size
            ):

                batch_number = (
                    start // batch_size + 1
                )

                batch = data[
                    start:start + batch_size
                ]

                print(
                    f"DEBUG: inserting batch "
                    f"{batch_number}/{total_batches} "
                    f"({len(batch)} rows)",
                    flush=True
                )

                session.execute(
                    sql,
                    batch
                )

            session.commit()

            print(
                "DEBUG: prediction feature rebuild committed",
                flush=True
            )

        except Exception:

            session.rollback()

            print(
                "DEBUG: prediction feature rebuild rolled back",
                flush=True
            )

            raise

    return total


# ============================================================
# FPL COPILOT — READ-ONLY DATA ACCESS
# ============================================================


_FPL_POSITIONS = {"GKP", "DEF", "MID", "FWD"}
_FORM_METRICS = {
    "points": "rolling_3gw_points",
    "xgi": "rolling_3gw_xgi",
    "minutes": "rolling_3gw_minutes",
    "threat": "rolling_3gw_threat",
    "creativity": "rolling_3gw_creativity",
    "defensive_contribution": "rolling_3gw_defensive_contribution",
}


def _read_dataframe(sql, params=None):
    """Run a parameterised read-only query and return a dataframe."""
    try:
        conn = get_database_connection()
        with conn.session as session:
            result = session.execute(text(sql), params or {})
            return pd.DataFrame(result.mappings().all())
    except Exception:
        # Keep request values and credentials out of logs; the query's first
        # keyword is enough to identify the failed database operation.
        operation = str(sql).lstrip().split(None, 1)[0].upper() or "UNKNOWN"
        LOGGER.exception("FPL database lookup failed (operation=%s)", operation)
        raise


def _records(frame):
    """Convert database values to JSON-safe records for the language model."""
    if frame.empty:
        return []
    return (
        frame.astype(object)
        .where(pd.notna(frame), None)
        .to_dict(orient="records")
    )


def _player_name_similarity(query, candidate):
    """Score a short player-name typo against a candidate name.

    This intentionally runs only after the exact, accent-tolerant database
    search has found no rows.  It is for a suggestion, never auto-selection.
    """
    query_key = _normalise_player_name(query).strip()
    candidate_key = _normalise_player_name(candidate).strip()
    if not query_key or not candidate_key:
        return 0.0

    whole_name_score = SequenceMatcher(None, query_key, candidate_key).ratio()
    token_scores = [
        SequenceMatcher(None, query_key, token).ratio()
        for token in candidate_key.split()
    ]
    return max([whole_name_score, *token_scores])


def _fuzzy_player_suggestions(query, position=None, limit=3):
    """Return conservative typo suggestions from live and historical names."""
    query_key = _normalise_player_name(query).strip()
    if len(query_key) < 4:
        return []

    params = {}
    live_position_filter = "AND live.position = :position" if position else ""
    historical_position_filter = "AND history.position = :position" if position else ""
    if position:
        params["position"] = position

    candidates = _read_dataframe(
        f"""
        WITH latest_live_snapshot AS (
            SELECT MAX(snapshot_at) AS snapshot_at
            FROM public.fpl_live_player_snapshots
        ),
        live_candidates AS (
            SELECT
                live.player_id,
                COALESCE(
                    NULLIF(live.first_name || ' ' || live.second_name, ' '),
                    live.web_name
                ) AS player_name,
                live.team_name,
                live.position,
                0 AS source_rank
            FROM public.fpl_live_player_snapshots AS live
            INNER JOIN latest_live_snapshot
                ON live.snapshot_at = latest_live_snapshot.snapshot_at
            WHERE TRUE {live_position_filter}
        ),
        historical_candidates AS (
            SELECT DISTINCT ON (history.player_name, history.team_name)
                history.player_id,
                history.player_name,
                history.team_name,
                history.position,
                1 AS source_rank
            FROM public.player_gameweek AS history
            WHERE TRUE {historical_position_filter}
            ORDER BY history.player_name,
                     history.team_name,
                     history.season DESC,
                     history.gameweek DESC,
                     history.fixture_id DESC
        )
        SELECT * FROM live_candidates
        UNION ALL
        SELECT * FROM historical_candidates
        """,
        params,
    )

    scored = []
    seen_player_ids = set()
    seen_names = set()
    for row in _records(candidates):
        player_name = row.get("player_name")
        team_name = row.get("team_name")
        if not player_name:
            continue
        player_id = row.get("player_id")
        name_key = (
            _normalise_player_name(player_name),
            _normalise_player_name(team_name),
        )
        # A live snapshot and the historical index can use different display
        # names for one FPL element (for example, "Riccardo Calafiori" and
        # "Calafiori"). Prefer the live row and never offer that player twice.
        if player_id is not None and player_id in seen_player_ids:
            continue
        if name_key in seen_names:
            continue
        if player_id is not None:
            seen_player_ids.add(player_id)
        seen_names.add(name_key)
        score = _player_name_similarity(query_key, player_name)
        if score >= 0.78:
            scored.append((score, row))

    scored.sort(
        key=lambda item: (
            -item[0],
            item[1].get("source_rank", 1),
            str(item[1].get("player_name", "")),
        )
    )
    return [row for _, row in scored[:limit]]


def search_fpl_players(query, position=None, limit=8):
    """Find a player in the authoritative live snapshot, then historical data."""
    position = position.upper() if position else None
    if position and position not in _FPL_POSITIONS:
        raise ValueError("position must be one of GKP, DEF, MID, or FWD.")

    normalized_query = str(query).strip()
    if not normalized_query:
        raise ValueError("query must contain a player name.")

    limit = max(1, min(int(limit), 10))
    params = {
        "name_pattern": f"%{normalized_query}%",
        "normalized_name_pattern": f"%{_normalise_player_name(normalized_query)}%",
        "limit": limit,
    }
    # Do not bind a nullable parameter into ``:value IS NULL OR ...``.
    # Psycopg uses prepared statements and PostgreSQL cannot infer the type of
    # that standalone NULL.  Compose the optional predicate instead, so an
    # omitted filter is genuinely absent from the query.
    live_position_filter = "AND live.position = :position" if position else ""
    current_position_filter = "AND stats.position = :position" if position else ""
    historical_position_filter = "AND history.position = :position" if position else ""
    if position:
        params["position"] = position

    live_rows = _read_dataframe(
        f"""
        WITH latest_live_snapshot AS (
            SELECT MAX(snapshot_at) AS snapshot_at
            FROM public.fpl_live_player_snapshots
        )
        SELECT
            live.player_id,
            COALESCE(
                NULLIF(live.first_name || ' ' || live.second_name, ' '),
                live.web_name
            ) AS player_name,
            live.team_name,
            live.position,
            live.price,
            live.total_points,
            live.form,
            live.selected_by_percent,
            live.status,
            live.chance_of_playing_next_round,
            live.news,
            live.snapshot_at
        FROM public.fpl_live_player_snapshots AS live
        INNER JOIN latest_live_snapshot
            ON live.snapshot_at = latest_live_snapshot.snapshot_at
        WHERE (
                (live.first_name || ' ' || live.second_name) ILIKE :name_pattern
                OR live.web_name ILIKE :name_pattern
                OR {_normalised_player_name_sql("live.first_name || ' ' || live.second_name")} LIKE :normalized_name_pattern
                OR {_normalised_player_name_sql("live.web_name")} LIKE :normalized_name_pattern
            )
          {live_position_filter}
        ORDER BY live.total_points DESC NULLS LAST, live.form DESC NULLS LAST
        LIMIT :limit
        """,
        params,
    )
    if not live_rows.empty:
        return {
            "source": "fpl_live_player_snapshots (latest live FPL player snapshot)",
            "rows": _records(live_rows),
        }

    current_rows = _read_dataframe(
        f"""
        WITH latest_season AS (
            SELECT MAX(season) AS season
            FROM public.fpl_completed_gameweek_stats
        ),
        latest_current_rows AS (
            SELECT DISTINCT ON (stats.player_id)
                stats.player_id,
                stats.player_name,
                stats.team_name,
                stats.position,
                stats.season AS latest_current_season,
                stats.gameweek AS latest_current_gameweek
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            WHERE (
                    stats.player_name ILIKE :name_pattern
                    OR {_normalised_player_name_sql("stats.player_name")} LIKE :normalized_name_pattern
                )
              {current_position_filter}
            ORDER BY stats.player_id, stats.gameweek DESC
        )
        SELECT *
        FROM latest_current_rows
        ORDER BY latest_current_gameweek DESC, player_name
        LIMIT :limit
        """,
        params,
    )
    if not current_rows.empty:
        return {
            "source": (
                "fpl_completed_gameweek_stats (current finalized-season "
                "player index)"
            ),
            "rows": _records(current_rows),
        }

    historical_rows = _read_dataframe(
        f"""
        WITH latest_player_rows AS (
            SELECT DISTINCT ON (history.player_id)
                history.player_id,
                history.player_name,
                history.team_name,
                history.position,
                history.season AS latest_historical_season,
                history.gameweek AS latest_historical_gameweek
            FROM public.player_gameweek AS history
            WHERE (
                    history.player_name ILIKE :name_pattern
                    OR {_normalised_player_name_sql("history.player_name")} LIKE :normalized_name_pattern
                )
              {historical_position_filter}
            ORDER BY history.player_id,
                     history.season DESC,
                     history.gameweek DESC,
                     history.fixture_id DESC
        )
        SELECT *
        FROM latest_player_rows
        ORDER BY latest_historical_season DESC,
                 latest_historical_gameweek DESC,
                 player_name
        LIMIT :limit
        """,
        params,
    )
    historical_records = _records(historical_rows)
    if historical_records:
        return {
            "source": (
                "player_gameweek (historical player index; "
                "not a current live player snapshot)"
            ),
            "rows": historical_records,
        }

    return {
        "source": (
            "player_gameweek (historical player index; "
            "not a current live player snapshot)"
        ),
        "rows": [],
        "suggestions": _fuzzy_player_suggestions(normalized_query, position),
    }


def get_player_recent_form(player_id, gameweeks=5, window="gameweeks"):
    """Return finalized player form by gameweek totals or individual matches."""
    gameweeks = max(1, min(int(gameweeks), 10))
    window = window if window in {"gameweeks", "matches"} else "gameweeks"

    if window == "matches":
        rows = _read_dataframe(
            """
            WITH latest_season AS (
                SELECT MAX(season) AS season
                FROM public.fpl_completed_gameweek_stats
            )
            SELECT
                history.season,
                history.gameweek,
                history.fixture_id,
                fixtures.kickoff_time,
                history.player_name,
                history.position,
                COALESCE(history.team_name, history.team) AS team_name,
                history.opponent_team_id,
                CASE
                    WHEN history.was_home THEN fixtures.away_team_name
                    ELSE fixtures.home_team_name
                END AS opponent_team_name,
                history.was_home,
                1 AS fixture_count,
                history.minutes,
                history.starts,
                history.total_points,
                history.goals_scored,
                history.assists,
                history.clean_sheets,
                history.goals_conceded,
                history.own_goals,
                history.penalties_saved,
                history.penalties_missed,
                history.saves,
                history.yellow_cards,
                history.red_cards,
                history.bonus,
                history.bps,
                history.defensive_contribution,
                history.expected_goals,
                history.expected_assists,
                history.expected_goal_involvements,
                history.creativity,
                history.threat,
                live.price,
                live.selected_by_percent,
                'completed_fixture' AS data_grain
            FROM public.player_gameweek AS history
            JOIN public.fpl_fixtures AS fixtures
              ON fixtures.fixture_id = history.fixture_id
            LEFT JOIN public.fpl_live_player_snapshots AS live
              ON live.player_id = history.player_id
             AND live.snapshot_at = (
                 SELECT MAX(snapshot_at)
                 FROM public.fpl_live_player_snapshots
             )
            INNER JOIN latest_season
              ON history.season = latest_season.season
            WHERE history.player_id = :player_id
              AND fixtures.finished IS TRUE
            ORDER BY fixtures.kickoff_time DESC NULLS LAST,
                     history.season DESC,
                     history.gameweek DESC,
                     history.fixture_id DESC
            LIMIT :limit
            """,
            {"player_id": int(player_id), "limit": gameweeks},
        )
        return {
            "source": "finalized fixture-level FPL data",
            "window": "matches",
            "rows": _records(rows),
        }

    rows = _read_dataframe(
        """
        WITH latest_season AS (
            SELECT MAX(season) AS season
            FROM public.fpl_completed_gameweek_stats
        ),
        completed_gameweeks AS (
            SELECT
                fpl_completed_gameweek_stats.season AS season,
                gameweek,
                player_name,
                position,
                team_name,
                NULL::integer AS opponent_team_id,
                NULL::boolean AS was_home,
                fixture_count,
                minutes,
                starts,
                total_points,
                goals_scored,
                assists,
                clean_sheets,
                goals_conceded,
                own_goals,
                penalties_saved,
                penalties_missed,
                saves,
                yellow_cards,
                red_cards,
                bonus,
                bps,
                defensive_contribution,
                expected_goals,
                expected_assists,
                expected_goal_involvements,
                creativity,
                threat,
                defensive_contribution,
                'completed_gameweek_total' AS data_grain
            FROM public.fpl_completed_gameweek_stats
            INNER JOIN latest_season
                ON fpl_completed_gameweek_stats.season = latest_season.season
            WHERE player_id = :player_id
        ),
        fixture_history AS (
            SELECT
                history.season,
                history.gameweek,
                history.player_name,
                history.position,
                history.team_name,
                history.opponent_team_id,
                history.was_home,
                1 AS fixture_count,
                history.minutes,
                history.starts,
                history.total_points,
                history.goals_scored,
                history.assists,
                history.clean_sheets,
                history.goals_conceded,
                history.own_goals,
                history.penalties_saved,
                history.penalties_missed,
                history.saves,
                history.yellow_cards,
                history.red_cards,
                history.bonus,
                history.bps,
                history.defensive_contribution,
                history.expected_goals,
                history.expected_assists,
                history.expected_goal_involvements,
                history.creativity,
                history.threat,
                history.defensive_contribution,
                'historical_fixture' AS data_grain
            FROM public.player_gameweek AS history
            INNER JOIN latest_season
                ON history.season = latest_season.season
            WHERE history.player_id = :player_id
              AND NOT EXISTS (
                  SELECT 1
                  FROM public.fpl_completed_gameweek_stats AS completed
                  WHERE completed.player_id = history.player_id
                    AND completed.season = history.season
                    AND completed.gameweek = history.gameweek
              )
        )
        SELECT form.*, live.price, live.selected_by_percent
        FROM (
            SELECT * FROM completed_gameweeks
            UNION ALL
            SELECT * FROM fixture_history
        ) AS form
        LEFT JOIN public.fpl_live_player_snapshots AS live
          ON live.player_id = :player_id
         AND live.snapshot_at = (
             SELECT MAX(snapshot_at)
             FROM public.fpl_live_player_snapshots
         )
        ORDER BY season DESC, gameweek DESC, data_grain
        LIMIT :limit
        """,
        {"player_id": int(player_id), "limit": gameweeks},
    )
    return {
        "source": "finalized current-season gameweek totals",
        "window": "gameweeks",
        "rows": _records(rows),
    }


def get_latest_feature_snapshot(player_id):
    """Return the latest feature row, clearly labelled as a historical snapshot."""
    rows = _read_dataframe(
        """
        SELECT
            season,
            gameweek AS feature_gameweek,
            player_id,
            player_name,
            position,
            team_name,
            next_1gw_fixture_count,
            next_1gw_avg_fdr,
            expected_minutes_next_gw,
            rolling_3gw_points,
            rolling_3gw_minutes,
            rolling_3gw_xgi,
            rolling_3gw_threat,
            rolling_3gw_creativity,
            rolling_3gw_defensive_contribution,
            next_gw_points AS realised_next_gw_points
        FROM public.prediction_features
        WHERE player_id = :player_id
        ORDER BY season DESC, gameweek DESC
        LIMIT 1
        """,
        {"player_id": int(player_id)},
    )
    return {
        "source": (
            "prediction_features (latest historical feature snapshot; "
            "not a live prediction)"
        ),
        "rows": _records(rows),
    }


def get_form_leaderboard(metric="points", position=None, limit=10):
    """Return leaders from the latest available historical feature snapshot."""
    metric = metric.lower()
    if metric not in _FORM_METRICS:
        raise ValueError(f"metric must be one of {sorted(_FORM_METRICS)}.")

    position = position.upper() if position else None
    if position and position not in _FPL_POSITIONS:
        raise ValueError("position must be one of GKP, DEF, MID, or FWD.")

    limit = max(1, min(int(limit), 15))
    metric_column = _FORM_METRICS[metric]
    position_filter = "WHERE pf.position = :position" if position else ""
    parameters = {"limit": limit}
    if position:
        parameters["position"] = position

    rows = _read_dataframe(
        f"""
        WITH latest_snapshot AS (
            SELECT season, MAX(gameweek) AS gameweek
            FROM public.prediction_features
            GROUP BY season
            ORDER BY season DESC
            LIMIT 1
        )
        SELECT
            pf.player_id,
            pf.player_name,
            pf.position,
            pf.team_name,
            pf.gameweek AS feature_gameweek,
            pf.{metric_column} AS metric_value,
            pf.rolling_3gw_points,
            pf.rolling_3gw_xgi,
            pf.rolling_3gw_minutes,
            pf.expected_minutes_next_gw,
            pf.next_1gw_fixture_count,
            pf.next_1gw_avg_fdr
        FROM public.prediction_features pf
        INNER JOIN latest_snapshot latest
            ON pf.season = latest.season
           AND pf.gameweek = latest.gameweek
        {position_filter}
        ORDER BY pf.{metric_column} DESC NULLS LAST, pf.player_name
        LIMIT :limit
        """,
        parameters,
    )
    return {
        "source": (
            "prediction_features (latest historical feature snapshot; "
            "not a live recommendation)"
        ),
        "metric": metric,
        "rows": _records(rows),
    }

# Ranking profiles keep ordinary FPL language position-aware.  They are
# deliberately transparent rather than opaque weighted scores: every profile
# states the first-order metrics used to order the result.
_CURRENT_SEASON_RANKINGS = {
    "attacking": {
        "order_by": (
            "total_xgi DESC NULLS LAST, xgi_per_90 DESC NULLS LAST, "
            "minutes DESC, total_points DESC, player_name"
        ),
        "basis": (
            "Attacking form: total expected goal involvement first, then "
            "xGI per 90 among players who meet the starts threshold."
        ),
    },
    "points": {
        "order_by": "total_points DESC, minutes DESC, player_name",
        "basis": "FPL points leaders among players who meet the starts threshold.",
    },
    "xgi": {
        "order_by": (
            "total_xgi DESC NULLS LAST, xgi_per_90 DESC NULLS LAST, "
            "minutes DESC, player_name"
        ),
        "basis": "Expected goal involvement (xGI), with xGI per 90 as a tiebreaker.",
    },
    "goals": {
        "order_by": "total_goals DESC, minutes DESC, player_name",
        "basis": "Goals scored among players who meet the starts threshold.",
    },
    "assists": {
        "order_by": "total_assists DESC, minutes DESC, player_name",
        "basis": "Assists among players who meet the starts threshold.",
    },
    "threat": {
        "order_by": "total_threat DESC, threat_per_90 DESC NULLS LAST, minutes DESC, player_name",
        "basis": "FPL threat, with threat per 90 as a tiebreaker.",
    },
    "creativity": {
        "order_by": (
            "total_creativity DESC, creativity_per_90 DESC NULLS LAST, "
            "minutes DESC, player_name"
        ),
        "basis": "FPL creativity, with creativity per 90 as a tiebreaker.",
    },
    "defensive": {
        "order_by": (
            "clean_sheet_rate DESC NULLS LAST, "
            "defensive_contribution_per_90 DESC NULLS LAST, "
            "total_clean_sheets DESC, minutes DESC, player_name"
        ),
        "basis": (
            "Defensive form: clean-sheet rate first, then defensive "
            "contribution per 90. Goals and assists do not determine this ranking."
        ),
    },
    "clean_sheets": {
        "order_by": "total_clean_sheets DESC, clean_sheet_rate DESC NULLS LAST, minutes DESC, player_name",
        "basis": "Clean sheets, with clean-sheet rate as a tiebreaker.",
    },
    "defensive_contribution": {
        "order_by": (
            "defensive_contribution_per_90 DESC NULLS LAST, "
            "total_defensive_contribution DESC, minutes DESC, player_name"
        ),
        "basis": "Defensive contribution per 90, then total defensive contribution.",
    },
    "goalkeeping": {
        "order_by": (
            "total_clean_sheets DESC, saves_per_90 DESC NULLS LAST, "
            "goals_conceded_per_90 ASC NULLS LAST, minutes DESC, player_name"
        ),
        "basis": (
            "Goalkeeping form: clean sheets, saves per 90, and fewer goals "
            "conceded per 90. Goals and assists do not determine this ranking."
        ),
    },
}


def compare_fpl_players(player_ids, recent_gameweeks=None):
    """Return comparable player rows for the season or a finalized GW window."""
    if not isinstance(player_ids, (list, tuple, set)):
        raise ValueError("player_ids must contain two to four FPL player IDs.")

    ids = []
    for player_id in player_ids:
        value = int(player_id)
        if value not in ids:
            ids.append(value)
    if not 2 <= len(ids) <= 4:
        raise ValueError("Choose between two and four different FPL players to compare.")
    if recent_gameweeks is not None:
        recent_gameweeks = max(1, min(int(recent_gameweeks), 10))

    parameters = {
        f"player_{index}_id": player_id for index, player_id in enumerate(ids)
    }
    id_placeholders = ", ".join(f":player_{index}_id" for index in range(len(ids)))
    player_order = ", ".join(str(player_id) for player_id in ids)
    requested_player_values = ", ".join(
        f"(:player_{index}_id)" for index in range(len(ids))
    )
    recent_gameweeks_cte = ""
    recent_gameweeks_join = ""
    if recent_gameweeks is not None:
        recent_gameweeks_cte = """
        recent_gameweeks AS (
            SELECT DISTINCT stats.gameweek
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            ORDER BY stats.gameweek DESC
            LIMIT :recent_gameweeks
        ),
        """
        recent_gameweeks_join = """
            INNER JOIN recent_gameweeks
                ON fpl_completed_gameweek_stats.gameweek = recent_gameweeks.gameweek
        """
        parameters["recent_gameweeks"] = recent_gameweeks

    rows = _read_dataframe(
        f"""
        WITH latest_live_snapshot AS (
            SELECT MAX(snapshot_at) AS snapshot_at
            FROM public.fpl_live_player_snapshots
        ),
        latest_season AS (
            SELECT MAX(season) AS season
            FROM public.fpl_completed_gameweek_stats
        ),
        {recent_gameweeks_cte}
        requested_players AS (
            SELECT player_id
            FROM (VALUES {requested_player_values}) AS requested(player_id)
        ),
        live_rows AS (
            SELECT live.*
            FROM public.fpl_live_player_snapshots AS live
            INNER JOIN latest_live_snapshot
                ON live.snapshot_at = latest_live_snapshot.snapshot_at
        ),
        current_identity AS (
            SELECT DISTINCT ON (stats.player_id)
                stats.player_id,
                stats.player_name,
                stats.team_name,
                stats.position
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            WHERE stats.player_id IN ({id_placeholders})
            ORDER BY stats.player_id, stats.gameweek DESC
        ),
        historical_identity AS (
            SELECT DISTINCT ON (history.player_id)
                history.player_id,
                history.player_name,
                history.team_name,
                history.position
            FROM public.player_gameweek AS history
            WHERE history.player_id IN ({id_placeholders})
            ORDER BY history.player_id, history.season DESC, history.gameweek DESC,
                     history.fixture_id DESC
        ),
        player_identity AS (
            SELECT
                requested.player_id,
                COALESCE(
                    live.web_name,
                    NULLIF(CONCAT_WS(' ', live.first_name, live.second_name), ''),
                    current_player.player_name,
                    historical.player_name
                ) AS player_name,
                COALESCE(live.position, current_player.position, historical.position) AS position,
                COALESCE(live.team_name, current_player.team_name, historical.team_name) AS team_name,
                live.price,
                live.status,
                live.chance_of_playing_next_round,
                live.selected_by_percent,
                live.news,
                live.snapshot_at
            FROM requested_players AS requested
            LEFT JOIN live_rows AS live ON live.player_id = requested.player_id
            LEFT JOIN current_identity AS current_player
                ON current_player.player_id = requested.player_id
            LEFT JOIN historical_identity AS historical ON historical.player_id = requested.player_id
        ),
        season_totals AS (
            SELECT
                player_id,
                SUM(COALESCE(minutes, 0)) AS season_minutes,
                SUM(COALESCE(starts, 0)) AS season_starts,
                SUM(COALESCE(total_points, 0)) AS season_points,
                SUM(COALESCE(goals_scored, 0)) AS season_goals,
                SUM(COALESCE(assists, 0)) AS season_assists,
                SUM(COALESCE(clean_sheets, 0)) AS season_clean_sheets,
                SUM(COALESCE(bonus, 0)) AS season_bonus,
                SUM(COALESCE(bps, 0)) AS season_bps,
                SUM(COALESCE(defensive_contribution, 0)) AS season_defensive_contribution,
                SUM(COALESCE(saves, 0)) AS season_saves,
                SUM(COALESCE(expected_goal_involvements, 0)) AS season_xgi,
                SUM(COALESCE(expected_goals_conceded, 0)) AS season_xgc
            FROM public.fpl_completed_gameweek_stats
            INNER JOIN latest_season
                ON fpl_completed_gameweek_stats.season = latest_season.season
            {recent_gameweeks_join}
            WHERE player_id IN ({id_placeholders})
            GROUP BY player_id
        )
        SELECT
            identity.player_id,
            identity.player_name,
            identity.position,
            identity.team_name,
            identity.price,
            identity.status,
            identity.chance_of_playing_next_round,
            identity.selected_by_percent,
            identity.news,
            identity.snapshot_at,
            COALESCE(totals.season_minutes, 0) AS season_minutes,
            COALESCE(totals.season_starts, 0) AS season_starts,
            COALESCE(totals.season_points, 0) AS season_points,
            COALESCE(totals.season_goals, 0) AS season_goals,
            COALESCE(totals.season_assists, 0) AS season_assists,
            COALESCE(totals.season_clean_sheets, 0) AS season_clean_sheets,
            COALESCE(totals.season_bonus, 0) AS season_bonus,
            COALESCE(totals.season_bps, 0) AS season_bps,
            COALESCE(totals.season_defensive_contribution, 0)
                AS season_defensive_contribution,
            COALESCE(totals.season_saves, 0) AS season_saves,
            COALESCE(totals.season_xgi, 0) AS season_xgi,
            COALESCE(totals.season_xgc, 0) AS season_xgc,
            CASE
                WHEN COALESCE(totals.season_minutes, 0) > 0
                    THEN totals.season_bonus * 90.0 / totals.season_minutes
            END AS season_bonus_per_90,
            CASE
                WHEN COALESCE(totals.season_minutes, 0) > 0
                    THEN totals.season_bps * 90.0 / totals.season_minutes
            END AS season_bps_per_90,
            CASE
                WHEN COALESCE(totals.season_minutes, 0) > 0
                    THEN totals.season_xgi * 90.0 / totals.season_minutes
            END AS season_xgi_per_90,
            CASE
                WHEN COALESCE(totals.season_minutes, 0) > 0
                    THEN totals.season_defensive_contribution * 90.0
                         / totals.season_minutes
            END AS season_defensive_contribution_per_90,
            CASE
                WHEN COALESCE(totals.season_minutes, 0) > 0
                    THEN totals.season_saves * 90.0 / totals.season_minutes
            END AS season_saves_per_90
        FROM player_identity AS identity
        LEFT JOIN season_totals AS totals
            ON totals.player_id = identity.player_id
        ORDER BY array_position(ARRAY[{player_order}]::integer[], identity.player_id)
        """,
        parameters,
    )
    return {
        "source": (
            "unified live/current/historical player index plus finalized "
            "gameweek totals"
        ),
        "recent_gameweeks": recent_gameweeks,
        "rows": _records(rows),
    }


def get_current_season_leaderboard(
    metric="points", position=None, limit=10, minimum_start_rate=0.6,
    recent_gameweeks=None,
):
    """Rank current-season players, optionally over latest finalized GWs."""
    metric = metric.lower()
    if metric not in _CURRENT_SEASON_RANKINGS:
        raise ValueError(
            f"metric must be one of {sorted(_CURRENT_SEASON_RANKINGS)}."
        )

    position = position.upper() if position else None
    if position and position not in _FPL_POSITIONS:
        raise ValueError("position must be one of GKP, DEF, MID, or FWD.")

    limit = max(1, min(int(limit), 15))
    minimum_start_rate = max(0.0, min(float(minimum_start_rate), 1.0))
    if recent_gameweeks is not None:
        recent_gameweeks = max(1, min(int(recent_gameweeks), 10))
    profile = _CURRENT_SEASON_RANKINGS[metric]
    position_filter = "WHERE stats.position = :position" if position else ""
    parameters = {
        "limit": limit,
        "minimum_start_rate": minimum_start_rate,
    }
    if position:
        parameters["position"] = position
    recent_gameweeks_cte = ""
    recent_gameweeks_join = ""
    if recent_gameweeks is not None:
        recent_gameweeks_cte = """
        recent_gameweeks AS (
            SELECT DISTINCT stats.gameweek
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            ORDER BY stats.gameweek DESC
            LIMIT :recent_gameweeks
        ),
        """
        recent_gameweeks_join = """
            INNER JOIN recent_gameweeks
                ON stats.gameweek = recent_gameweeks.gameweek
        """
        parameters["recent_gameweeks"] = recent_gameweeks

    rows = _read_dataframe(
        f"""
        WITH latest_season AS (
            SELECT MAX(season) AS season
            FROM public.fpl_completed_gameweek_stats
        ),
        latest_live AS (
            SELECT *
            FROM public.fpl_live_player_snapshots
            WHERE snapshot_at = (
                SELECT MAX(snapshot_at)
                FROM public.fpl_live_player_snapshots
            )
        ),
        {recent_gameweeks_cte}
        season_context AS (
            SELECT
                stats.season,
                COUNT(DISTINCT stats.gameweek) AS season_completed_gameweeks
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            {recent_gameweeks_join}
            GROUP BY stats.season
        ),
        totals AS (
            SELECT
                stats.player_id,
                MAX(stats.player_name) AS player_name,
                MAX(stats.position) AS position,
                MAX(stats.team_name) AS team_name,
                COUNT(*) AS completed_gameweeks,
                MAX(season_context.season_completed_gameweeks)
                    AS season_completed_gameweeks,
                SUM(COALESCE(stats.fixture_count, 0)) AS fixtures,
                SUM(COALESCE(stats.minutes, 0)) AS minutes,
                SUM(COALESCE(stats.starts, 0)) AS starts,
                SUM(COALESCE(stats.total_points, 0)) AS total_points,
                SUM(COALESCE(stats.goals_scored, 0)) AS total_goals,
                SUM(COALESCE(stats.assists, 0)) AS total_assists,
                SUM(COALESCE(stats.clean_sheets, 0)) AS total_clean_sheets,
                SUM(COALESCE(stats.bonus, 0)) AS total_bonus,
                SUM(COALESCE(stats.bps, 0)) AS total_bps,
                SUM(COALESCE(stats.goals_conceded, 0)) AS total_goals_conceded,
                SUM(COALESCE(stats.saves, 0)) AS total_saves,
                SUM(COALESCE(stats.defensive_contribution, 0))
                    AS total_defensive_contribution,
                SUM(COALESCE(stats.expected_goal_involvements, 0)) AS total_xgi,
                SUM(COALESCE(stats.expected_goals_conceded, 0)) AS total_xgc,
                SUM(COALESCE(stats.threat, 0)) AS total_threat,
                SUM(COALESCE(stats.creativity, 0)) AS total_creativity
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            INNER JOIN season_context
                ON stats.season = season_context.season
            {recent_gameweeks_join}
            {position_filter}
            GROUP BY stats.player_id
        ),
        eligible AS (
            SELECT
                *,
                GREATEST(
                    1,
                    CEIL(season_completed_gameweeks * :minimum_start_rate)
                )::integer AS minimum_starts_required,
                CASE WHEN fixtures > 0
                    THEN total_clean_sheets * 1.0 / fixtures
                END AS clean_sheet_rate,
                CASE WHEN minutes > 0
                    THEN total_defensive_contribution * 90.0 / minutes
                END AS defensive_contribution_per_90,
                CASE WHEN minutes > 0
                    THEN total_saves * 90.0 / minutes
                END AS saves_per_90,
                CASE WHEN minutes > 0
                    THEN total_goals_conceded * 90.0 / minutes
                END AS goals_conceded_per_90,
                CASE WHEN minutes > 0
                    THEN total_xgc * 90.0 / minutes
                END AS xgc_per_90,
                CASE WHEN minutes > 0
                    THEN total_bonus * 90.0 / minutes
                END AS bonus_per_90,
                CASE WHEN minutes > 0
                    THEN total_bps * 90.0 / minutes
                END AS bps_per_90,
                CASE WHEN minutes > 0
                    THEN total_xgi * 90.0 / minutes
                END AS xgi_per_90,
                CASE WHEN minutes > 0
                    THEN total_threat * 90.0 / minutes
                END AS threat_per_90,
                CASE WHEN minutes > 0
                    THEN total_creativity * 90.0 / minutes
                END AS creativity_per_90
            FROM totals
        ),
        ranked AS (
            SELECT *
            FROM eligible
            WHERE starts >= minimum_starts_required
        )
        SELECT
            ranked.*,
            live.price,
            live.selected_by_percent,
            live.status,
            live.chance_of_playing_next_round,
            live.news,
            live.snapshot_at
        FROM ranked
        LEFT JOIN latest_live AS live
            ON live.player_id = ranked.player_id
        ORDER BY {profile["order_by"]}
        LIMIT :limit
        """,
        parameters,
    )
    return {
        "source": (
            f"fpl_completed_gameweek_stats (latest {recent_gameweeks} finalized "
            "gameweeks)"
            if recent_gameweeks is not None
            else "fpl_completed_gameweek_stats "
            "(finalized current-season gameweek totals)"
        ),
        "metric": metric,
        "ranking_basis": (
            f"{profile['basis']} Based on the latest {recent_gameweeks} "
            "finalized gameweeks."
            if recent_gameweeks is not None
            else profile["basis"]
        ),
        "gameweeks": recent_gameweeks,
        "minimum_start_rate": minimum_start_rate,
        "minimum_starts": (
            rows.iloc[0]["minimum_starts_required"] if not rows.empty else None
        ),
        "rows": _records(rows),
    }



def get_fpl_pick_leaderboard(
    position, max_price=None, horizon=5, form_gameweeks=3, limit=10
):
    """Rank non-personal FPL pick candidates from live and finalized data.

    This is a transparent candidate ranking, not personalised transfer advice.
    It requires availability, a minimum recent-starts threshold, and combines
    position-specific finalized form with the team's upcoming FPL difficulty.
    """
    position = str(position).upper()
    profiles = {
        "MID": {
            "order_by": (
                "form_xgi DESC NULLS LAST, form_xgi_per_90 DESC NULLS LAST, "
                "average_fdr ASC NULLS LAST, form_points_per_price DESC NULLS LAST, "
                "price ASC, player_name"
            ),
            "basis": (
                "Midfield picks: recent xGI first, then xGI per 90, easier "
                "upcoming fixtures, and recent points per £m."
            ),
        },
        "DEF": {
            "order_by": (
                "form_clean_sheet_rate DESC NULLS LAST, "
                "form_defensive_contribution_per_90 DESC NULLS LAST, "
                "average_fdr ASC NULLS LAST, form_points_per_price DESC NULLS LAST, "
                "price ASC, player_name"
            ),
            "basis": (
                "Defender picks: recent clean-sheet rate first, then defensive "
                "contribution per 90, easier upcoming fixtures, and recent "
                "points per £m."
            ),
        },
    }
    if position not in profiles:
        raise ValueError("position must be MID or DEF for FPL pick rankings.")

    horizon = max(1, min(int(horizon), 8))
    form_gameweeks = max(1, min(int(form_gameweeks), 10))
    limit = max(1, min(int(limit), 15))
    if max_price is not None:
        max_price = max(3.0, min(float(max_price), 20.0))

    profile = profiles[position]
    price_filter = "AND live.price <= :max_price" if max_price is not None else ""
    parameters = {
        "position": position,
        "horizon": horizon,
        "form_gameweeks": form_gameweeks,
        "limit": limit,
    }
    if max_price is not None:
        parameters["max_price"] = max_price
    rows = _read_dataframe(
        f"""
        WITH latest_live AS (
            SELECT *
            FROM public.fpl_live_player_snapshots
            WHERE snapshot_at = (
                SELECT MAX(snapshot_at)
                FROM public.fpl_live_player_snapshots
            )
              AND snapshot_at >= now() - interval '12 hours'
        ),
        latest_season AS (
            SELECT MAX(season) AS season
            FROM public.fpl_completed_gameweek_stats
        ),
        recent_gameweeks AS (
            SELECT DISTINCT stats.gameweek
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            ORDER BY stats.gameweek DESC
            LIMIT :form_gameweeks
        ),
        form_stats AS (
            SELECT
                stats.player_id,
                SUM(COALESCE(stats.fixture_count, 0)) AS form_fixtures,
                SUM(COALESCE(stats.minutes, 0)) AS form_minutes,
                SUM(COALESCE(stats.starts, 0)) AS form_starts,
                SUM(COALESCE(stats.total_points, 0)) AS form_points,
                SUM(COALESCE(stats.bonus, 0)) AS form_bonus,
                SUM(COALESCE(stats.expected_goal_involvements, 0)) AS form_xgi,
                SUM(COALESCE(stats.clean_sheets, 0)) AS form_clean_sheets,
                SUM(COALESCE(stats.defensive_contribution, 0))
                    AS form_defensive_contribution,
                COUNT(*) AS form_gameweeks_covered,
                MAX(COALESCE(stats.starts, 0)) FILTER (
                    WHERE stats.gameweek = (SELECT MAX(gameweek) FROM recent_gameweeks)
                ) AS latest_gameweek_starts,
                MAX(COALESCE(stats.minutes, 0)) FILTER (
                    WHERE stats.gameweek = (SELECT MAX(gameweek) FROM recent_gameweeks)
                ) AS latest_gameweek_minutes
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            INNER JOIN recent_gameweeks
                ON stats.gameweek = recent_gameweeks.gameweek
            GROUP BY stats.player_id
        ),
        season_stats AS (
            SELECT
                stats.player_id,
                SUM(COALESCE(stats.fixture_count, 0)) AS season_fixtures,
                SUM(COALESCE(stats.minutes, 0)) AS season_minutes,
                SUM(COALESCE(stats.starts, 0)) AS season_starts,
                SUM(COALESCE(stats.total_points, 0)) AS season_points,
                SUM(COALESCE(stats.goals_scored, 0)) AS season_goals,
                SUM(COALESCE(stats.assists, 0)) AS season_assists,
                SUM(COALESCE(stats.bonus, 0)) AS season_bonus,
                SUM(COALESCE(stats.expected_goal_involvements, 0)) AS season_xgi
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            GROUP BY stats.player_id
        ),
        live_teams AS (
            SELECT DISTINCT team_id, team_name
            FROM latest_live
        ),
        team_fixtures AS (
            SELECT
                teams.team_id,
                fixtures.kickoff_time,
                fixtures.gameweek,
                fixtures.away_team_name AS opponent_team_name,
                fixtures.home_difficulty AS fixture_difficulty,
                'H' AS venue
            FROM live_teams AS teams
            INNER JOIN public.fpl_fixtures AS fixtures
                ON fixtures.home_team_id = teams.team_id
            WHERE COALESCE(fixtures.finished, false) = false
              AND fixtures.kickoff_time >= now()

            UNION ALL

            SELECT
                teams.team_id,
                fixtures.kickoff_time,
                fixtures.gameweek,
                fixtures.home_team_name AS opponent_team_name,
                fixtures.away_difficulty AS fixture_difficulty,
                'A' AS venue
            FROM live_teams AS teams
            INNER JOIN public.fpl_fixtures AS fixtures
                ON fixtures.away_team_id = teams.team_id
            WHERE COALESCE(fixtures.finished, false) = false
              AND fixtures.kickoff_time >= now()
        ),
        ranked_team_fixtures AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY team_id
                    ORDER BY kickoff_time, gameweek
                ) AS fixture_number
            FROM team_fixtures
        ),
        fixture_horizon AS (
            SELECT
                team_id,
                ROUND(AVG(fixture_difficulty)::numeric, 2) AS average_fdr,
                STRING_AGG(
                    opponent_team_name || ' (' || venue || ')',
                    ', ' ORDER BY kickoff_time
                ) AS upcoming_fixtures
            FROM ranked_team_fixtures
            WHERE fixture_number <= :horizon
            GROUP BY team_id
        ),
        candidates AS (
            SELECT
                live.player_id,
                COALESCE(live.web_name,
                         CONCAT_WS(' ', live.first_name, live.second_name))
                    AS player_name,
                live.team_name,
                live.position,
                live.price,
                live.status,
                live.total_points AS live_total_points,
                live.form AS live_form,
                live.selected_by_percent,
                live.chance_of_playing_next_round,
                season.season_fixtures,
                season.season_minutes,
                season.season_starts,
                season.season_points,
                season.season_goals,
                season.season_assists,
                season.season_bonus,
                season.season_xgi,
                form.form_fixtures,
                form.form_minutes,
                form.form_starts,
                form.form_points,
                form.form_bonus,
                form.form_xgi,
                form.form_clean_sheets,
                form.form_defensive_contribution,
                form.form_gameweeks_covered,
                form.latest_gameweek_starts,
                form.latest_gameweek_minutes,
                fixture.average_fdr,
                fixture.upcoming_fixtures,
                CASE WHEN form.form_minutes > 0
                    THEN form.form_xgi * 90.0 / form.form_minutes
                END AS form_xgi_per_90,
                CASE WHEN form.form_fixtures > 0
                    THEN form.form_clean_sheets * 1.0 / form.form_fixtures
                END AS form_clean_sheet_rate,
                CASE WHEN form.form_minutes > 0
                    THEN form.form_defensive_contribution * 90.0 / form.form_minutes
                END AS form_defensive_contribution_per_90,
                CASE WHEN live.price > 0
                    THEN form.form_points * 1.0 / live.price
                END AS form_points_per_price,
                GREATEST(
                    1,
                    CEIL(form.form_gameweeks_covered * 0.6)
                )::integer AS minimum_recent_starts_required,
                CASE
                    WHEN COALESCE(form.latest_gameweek_starts, 0) = 0
                        THEN 'Recent non-start'
                    WHEN form.form_starts < form.form_gameweeks_covered
                        THEN 'Some recent rotation'
                    ELSE 'Strong recent minutes'
                END AS minutes_reliability,
                CASE
                    WHEN COALESCE(form.latest_gameweek_starts, 0) = 0 THEN 2
                    WHEN form.form_starts < form.form_gameweeks_covered THEN 1
                    ELSE 0
                END AS minutes_risk_rank
            FROM latest_live AS live
            INNER JOIN form_stats AS form
                ON form.player_id = live.player_id
            INNER JOIN season_stats AS season
                ON season.player_id = live.player_id
            INNER JOIN fixture_horizon AS fixture
                ON fixture.team_id = live.team_id
            WHERE live.position = :position
              AND COALESCE(live.status, 'a') = 'a'
              AND COALESCE(live.chance_of_playing_next_round, 100) >= 75
              {price_filter}
              AND form.form_starts >= GREATEST(
                  1, CEIL(form.form_gameweeks_covered * 0.6)
              )::integer
        )
        SELECT *
        FROM candidates
        ORDER BY minutes_risk_rank ASC, {profile["order_by"]}
        LIMIT :limit
        """,
        parameters,
    )
    return {
        "source": (
            "latest stored live player snapshot, finalized current-season "
            "gameweek totals, and stored live fixtures"
        ),
        "position": position,
        "max_price": max_price,
        "horizon": horizon,
        "form_gameweeks": form_gameweeks,
        "ranking_basis": profile["basis"],
        "minimum_recent_starts": (
            rows.iloc[0]["minimum_recent_starts_required"]
            if not rows.empty
            else None
        ),
        "minimum_playing_chance": 75,
        "live_snapshot_max_age_hours": 12,
        "rows": _records(rows),
    }

def get_fpl_data_status():
    """Describe historical coverage and the newest stored live FPL snapshot."""
    players = _read_dataframe(
        "SELECT COUNT(*) AS player_count FROM public.players"
    )
    history = _read_dataframe(
        """
        SELECT MAX(season) AS latest_historical_season,
               MAX(gameweek) AS latest_historical_gameweek,
               COUNT(*) AS historical_rows
        FROM public.player_gameweek
        """
    )
    completed_gameweeks = _read_dataframe(
        """
        SELECT MAX(season) AS latest_completed_season,
               MAX(gameweek) AS latest_completed_gameweek,
               COUNT(*) AS completed_gameweek_player_rows
        FROM public.fpl_completed_gameweek_stats
        """
    )
    features = _read_dataframe(
        """
        SELECT MAX(season) AS latest_feature_season,
               MAX(gameweek) AS latest_feature_gameweek,
               COUNT(*) AS feature_rows
        FROM public.prediction_features
        """
    )
    live = _read_dataframe(
        """
        SELECT snapshot_at AS latest_live_snapshot_at,
               current_gameweek,
               COUNT(*) AS player_snapshot_rows
        FROM public.fpl_live_player_snapshots
        WHERE snapshot_at = (
            SELECT MAX(snapshot_at) FROM public.fpl_live_player_snapshots
        )
        GROUP BY snapshot_at, current_gameweek
        """
    )
    fixtures = _read_dataframe(
        """
        SELECT MAX(updated_at) AS latest_fixture_refresh_at,
               COUNT(*) FILTER (WHERE COALESCE(finished, false) = false)
                   AS upcoming_fixture_rows
        FROM public.fpl_fixtures
        """
    )
    refresh = _read_dataframe(
        """
        SELECT status, completed_at, current_gameweek, latest_finished_gameweek,
               player_snapshot_rows, fixture_rows, message
        FROM public.fpl_refresh_runs
        ORDER BY refresh_id DESC
        LIMIT 1
        """
    )
    return {
        "source": "database coverage and live refresh metadata",
        "players": _records(players),
        "historical_data": _records(history),
        "completed_gameweek_data": _records(completed_gameweeks),
        "feature_data": _records(features),
        "live_snapshot": _records(live),
        "live_fixtures": _records(fixtures),
        "latest_refresh": _records(refresh),
    }


# ============================================================
# LIVE FPL SNAPSHOTS AND REFRESH AUDIT
# ============================================================


def _database_records(frame):
    """Convert a dataframe to database-ready records with SQL NULLs."""
    return (
        frame.astype(object)
        .where(pd.notna(frame), None)
        .to_dict(orient="records")
    )


def save_live_fpl_snapshot(players, fixtures, team_names, current_gameweek,
                           latest_finished_gameweek):
    """Save one immutable player snapshot and the current fixture state.

    The mutable players table remains useful for quick lookups; this function
    additionally preserves an as-of snapshot and a refresh audit record.
    """
    snapshot_at = pd.Timestamp.now(tz="UTC").to_pydatetime()
    players = players.copy()
    fixtures = fixtures.copy()

    snapshot_frame = pd.DataFrame({
        "snapshot_at": snapshot_at,
        "player_id": pd.to_numeric(players["id"], errors="coerce"),
        "first_name": players.get("first_name"),
        "second_name": players.get("second_name"),
        "web_name": players.get("web_name"),
        "team_id": pd.to_numeric(players["team"], errors="coerce"),
        "team_name": players.get("team_name"),
        "position": players.get("position"),
        "price": pd.to_numeric(players.get("price"), errors="coerce"),
        "total_points": pd.to_numeric(
            players.get("total_points"), errors="coerce"
        ),
        "form": pd.to_numeric(players.get("form"), errors="coerce"),
        "selected_by_percent": pd.to_numeric(
            players.get("selected_by_percent"), errors="coerce"
        ),
        "status": players.get("status"),
        "chance_of_playing_next_round": pd.to_numeric(
            players.get("chance_of_playing_next_round"), errors="coerce"
        ),
        "news": players.get("news"),
        "current_gameweek": current_gameweek,
    }).dropna(subset=["player_id"])

    fixture_frame = pd.DataFrame({
        "fixture_id": pd.to_numeric(fixtures.get("id"), errors="coerce"),
        "gameweek": pd.to_numeric(fixtures.get("event"), errors="coerce"),
        "kickoff_time": fixtures.get("kickoff_time"),
        "started": fixtures.get("started"),
        "finished": fixtures.get("finished"),
        "finished_provisional": fixtures.get("finished_provisional"),
        "home_team_id": pd.to_numeric(fixtures.get("team_h"), errors="coerce"),
        "home_team_name": fixtures.get("team_h").map(team_names),
        "away_team_id": pd.to_numeric(fixtures.get("team_a"), errors="coerce"),
        "away_team_name": fixtures.get("team_a").map(team_names),
        "home_difficulty": pd.to_numeric(
            fixtures.get("team_h_difficulty"), errors="coerce"
        ),
        "away_difficulty": pd.to_numeric(
            fixtures.get("team_a_difficulty"), errors="coerce"
        ),
    }).dropna(subset=["fixture_id"])

    snapshot_frame["player_id"] = snapshot_frame["player_id"].astype(int)
    fixture_frame["fixture_id"] = fixture_frame["fixture_id"].astype(int)
    fixture_frame["gameweek"] = fixture_frame["gameweek"].astype("Int64")

    snapshot_records = _database_records(snapshot_frame)
    fixture_records = _database_records(fixture_frame)
    conn = get_database_connection()

    snapshot_sql = text(
        """
        INSERT INTO public.fpl_live_player_snapshots (
            snapshot_at, player_id, first_name, second_name, web_name,
            team_id, team_name, position, price, total_points, form,
            selected_by_percent, status, chance_of_playing_next_round, news,
            current_gameweek
        )
        VALUES (
            :snapshot_at, :player_id, :first_name, :second_name, :web_name,
            :team_id, :team_name, :position, :price, :total_points, :form,
            :selected_by_percent, :status, :chance_of_playing_next_round,
            :news, :current_gameweek
        )
        """
    )
    fixture_sql = text(
        """
        INSERT INTO public.fpl_fixtures (
            fixture_id, gameweek, kickoff_time, started, finished,
            finished_provisional, home_team_id, home_team_name, away_team_id,
            away_team_name, home_difficulty, away_difficulty, updated_at
        )
        VALUES (
            :fixture_id, :gameweek, :kickoff_time, :started, :finished,
            :finished_provisional, :home_team_id, :home_team_name,
            :away_team_id, :away_team_name, :home_difficulty,
            :away_difficulty, now()
        )
        ON CONFLICT (fixture_id)
        DO UPDATE SET
            gameweek = EXCLUDED.gameweek,
            kickoff_time = EXCLUDED.kickoff_time,
            started = EXCLUDED.started,
            finished = EXCLUDED.finished,
            finished_provisional = EXCLUDED.finished_provisional,
            home_team_id = EXCLUDED.home_team_id,
            home_team_name = EXCLUDED.home_team_name,
            away_team_id = EXCLUDED.away_team_id,
            away_team_name = EXCLUDED.away_team_name,
            home_difficulty = EXCLUDED.home_difficulty,
            away_difficulty = EXCLUDED.away_difficulty,
            updated_at = now()
        """
    )
    run_sql = text(
        """
        INSERT INTO public.fpl_refresh_runs (
            refresh_type, status, completed_at, source, current_gameweek,
            latest_finished_gameweek, player_snapshot_rows, fixture_rows,
            message
        )
        VALUES (
            'live_snapshot', 'completed', now(), :source, :current_gameweek,
            :latest_finished_gameweek, :player_snapshot_rows, :fixture_rows,
            'Live player snapshot and fixtures refreshed successfully.'
        )
        """
    )
    failed_run_sql = text(
        """
        INSERT INTO public.fpl_refresh_runs (
            refresh_type, status, completed_at, source, current_gameweek,
            latest_finished_gameweek, message
        )
        VALUES (
            'live_snapshot', 'failed', now(), 'FPL bootstrap-static + fixtures',
            :current_gameweek, :latest_finished_gameweek, :message
        )
        """
    )

    try:
        # Keep the existing current-player lookup table current as well.
        save_players(players)
        with conn.session as session:
            for start in range(0, len(snapshot_records), 500):
                session.execute(snapshot_sql, snapshot_records[start:start + 500])
            for start in range(0, len(fixture_records), 500):
                session.execute(fixture_sql, fixture_records[start:start + 500])
            session.execute(
                run_sql,
                {
                    "source": "FPL bootstrap-static + fixtures",
                    "current_gameweek": current_gameweek,
                    "latest_finished_gameweek": latest_finished_gameweek,
                    "player_snapshot_rows": len(snapshot_records),
                    "fixture_rows": len(fixture_records),
                },
            )
            session.commit()
    except Exception as error:
        try:
            with conn.session as session:
                session.execute(
                    failed_run_sql,
                    {
                        "current_gameweek": current_gameweek,
                        "latest_finished_gameweek": latest_finished_gameweek,
                        "message": str(error)[:1000],
                    },
                )
                session.commit()
        except Exception:
            pass
        raise

    return {
        "snapshot_at": snapshot_at.isoformat(),
        "player_snapshot_rows": len(snapshot_records),
        "fixture_rows": len(fixture_records),
        "current_gameweek": current_gameweek,
        "latest_finished_gameweek": latest_finished_gameweek,
    }


def get_live_player_profile(player_id):
    """Return the newest stored live snapshot for a player."""
    rows = _read_dataframe(
        """
        WITH latest_season AS (
            SELECT MAX(season) AS season
            FROM public.fpl_completed_gameweek_stats
        ),
        season_totals AS (
            SELECT
                stats.player_id,
                SUM(COALESCE(stats.bonus, 0)) AS season_bonus,
                SUM(COALESCE(stats.bps, 0)) AS season_bps,
                SUM(COALESCE(stats.minutes, 0)) AS season_minutes
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            WHERE stats.player_id = :player_id
            GROUP BY stats.player_id
        )
        SELECT
            live.snapshot_at, live.player_id,
            live.first_name || ' ' || live.second_name AS player_name,
            live.web_name, live.team_name, live.position, live.price,
            live.total_points, live.form, live.selected_by_percent, live.status,
            live.chance_of_playing_next_round, live.news, live.current_gameweek,
            COALESCE(totals.season_bonus, 0) AS season_bonus,
            COALESCE(totals.season_bps, 0) AS season_bps,
            CASE WHEN COALESCE(totals.season_minutes, 0) > 0
                THEN totals.season_bonus * 90.0 / totals.season_minutes
            END AS season_bonus_per_90
        FROM public.fpl_live_player_snapshots AS live
        LEFT JOIN season_totals AS totals
            ON totals.player_id = live.player_id
        WHERE live.player_id = :player_id
        ORDER BY live.snapshot_at DESC
        LIMIT 1
        """,
        {"player_id": int(player_id)},
    )
    return {
        "source": "fpl_live_player_snapshots (latest stored live FPL snapshot)",
        "rows": _records(rows),
    }


def get_player_upcoming_fixtures(player_id, limit=5):
    """Return the next stored fixtures for a player based on the latest snapshot."""
    limit = max(1, min(int(limit), 8))
    rows = _read_dataframe(
        """
        WITH latest_player AS (
            SELECT DISTINCT ON (player_id)
                player_id,
                COALESCE(
                    web_name,
                    NULLIF(CONCAT_WS(' ', first_name, second_name), '')
                ) AS player_name,
                team_id,
                team_name,
                price,
                selected_by_percent,
                snapshot_at
            FROM public.fpl_live_player_snapshots
            WHERE player_id = :player_id
            ORDER BY player_id, snapshot_at DESC
        )
        SELECT
            lp.snapshot_at,
            lp.player_name,
            lp.team_name,
            lp.price,
            lp.selected_by_percent,
            ff.gameweek,
            ff.kickoff_time,
            CASE
                WHEN ff.home_team_id = lp.team_id THEN 'home'
                ELSE 'away'
            END AS venue,
            CASE
                WHEN ff.home_team_id = lp.team_id THEN ff.away_team_name
                ELSE ff.home_team_name
            END AS opponent_team_name,
            CASE
                WHEN ff.home_team_id = lp.team_id THEN ff.home_difficulty
                ELSE ff.away_difficulty
            END AS fixture_difficulty
        FROM latest_player lp
        JOIN public.fpl_fixtures ff
          ON ff.home_team_id = lp.team_id OR ff.away_team_id = lp.team_id
        WHERE COALESCE(ff.finished, false) = false
          AND ff.kickoff_time >= now()
        ORDER BY ff.kickoff_time
        LIMIT :limit
        """,
        {"player_id": int(player_id), "limit": limit},
    )
    return {
        "source": "fpl_fixtures + fpl_live_player_snapshots (stored live data)",
        "rows": _records(rows),
    }


def get_team_fixture_horizon(horizon=5, limit=10, window="fixtures"):
    """Rank teams by the average FPL difficulty of their next fixtures."""
    horizon = max(1, min(int(horizon), 10 if window == "gameweeks" else 8))
    limit = max(1, min(int(limit), 15))
    if window not in {"fixtures", "gameweeks"}:
        raise ValueError("window must be fixtures or gameweeks")
    if window == "gameweeks":
        rows = _read_dataframe(
            """
            WITH next_round AS (
                SELECT MIN(gameweek) AS first_gw
                FROM public.fpl_fixtures
                WHERE gameweek IS NOT NULL AND kickoff_time >= now()
                  AND COALESCE(finished, false) = false
            ), teams AS (
                SELECT DISTINCT team_id, team_name
                FROM public.fpl_live_player_snapshots
                WHERE snapshot_at = (SELECT MAX(snapshot_at) FROM public.fpl_live_player_snapshots)
                  AND team_id IS NOT NULL
            ), team_fixtures AS (
                SELECT home_team_id AS team_id, gameweek, kickoff_time,
                       away_team_name AS opponent, home_difficulty AS fdr, 'H' AS venue
                FROM public.fpl_fixtures
                UNION ALL
                SELECT away_team_id, gameweek, kickoff_time,
                       home_team_name, away_difficulty, 'A'
                FROM public.fpl_fixtures
            ), rounds AS (
                SELECT generate_series(first_gw, LEAST(first_gw + :horizon - 1, 38)) AS gameweek
                FROM next_round WHERE first_gw IS NOT NULL
            )
            SELECT teams.team_name, MIN(rounds.gameweek) AS first_gameweek,
                   MAX(rounds.gameweek) AS last_gameweek,
                   COUNT(f.opponent) AS fixture_count,
                   ROUND(AVG(f.fdr)::numeric, 2) AS average_fdr,
                   SUM(CASE WHEN f.venue = 'H' THEN 1 ELSE 0 END) AS home_fixtures,
                   SUM(CASE WHEN f.venue = 'A' THEN 1 ELSE 0 END) AS away_fixtures,
                   STRING_AGG('GW' || rounds.gameweek || ': ' ||
                     COALESCE(f.opponent || ' (' || f.venue || ', FDR ' ||
                              COALESCE(f.fdr::text, 'unknown') || ')', 'Blank'),
                     ', ' ORDER BY rounds.gameweek, f.kickoff_time, f.opponent) AS upcoming_fixtures,
                   COUNT(DISTINCT rounds.gameweek) - COUNT(DISTINCT f.gameweek) AS blank_gameweeks,
                   COUNT(f.opponent) - COUNT(DISTINCT f.gameweek) AS extra_fixtures
            FROM teams CROSS JOIN rounds
            LEFT JOIN team_fixtures f ON f.team_id = teams.team_id AND f.gameweek = rounds.gameweek
            GROUP BY teams.team_id, teams.team_name
            ORDER BY average_fdr ASC NULLS LAST, teams.team_name
            LIMIT :limit
            """,
            {"horizon": horizon, "limit": limit},
        )
        return {
            "source": "fpl_fixtures and latest live team snapshot",
            "horizon": horizon,
            "window": window,
            "ranking_basis": "lowest average official FPL difficulty per scheduled fixture",
            "rows": _records(rows),
        }
    rows = _read_dataframe(
        """
        WITH team_fixtures AS (
            SELECT
                home_team_id AS team_id,
                home_team_name AS team_name,
                gameweek,
                kickoff_time,
                away_team_name AS opponent_team_name,
                home_difficulty AS fixture_difficulty,
                'home' AS venue
            FROM public.fpl_fixtures
            WHERE COALESCE(finished, false) = false
              AND kickoff_time >= now()

            UNION ALL

            SELECT
                away_team_id AS team_id,
                away_team_name AS team_name,
                gameweek,
                kickoff_time,
                home_team_name AS opponent_team_name,
                away_difficulty AS fixture_difficulty,
                'away' AS venue
            FROM public.fpl_fixtures
            WHERE COALESCE(finished, false) = false
              AND kickoff_time >= now()
        ),
        ranked_fixtures AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY team_id
                    ORDER BY kickoff_time, gameweek
                ) AS fixture_number
            FROM team_fixtures
        )
        SELECT
            team_name,
            COUNT(*) AS fixture_count,
            ROUND(AVG(fixture_difficulty)::numeric, 2) AS average_fdr,
            SUM(CASE WHEN venue = 'home' THEN 1 ELSE 0 END) AS home_fixtures,
            SUM(CASE WHEN venue = 'away' THEN 1 ELSE 0 END) AS away_fixtures,
            STRING_AGG(
                opponent_team_name || CASE
                    WHEN venue = 'home' THEN ' (H)'
                    ELSE ' (A)'
                END,
                ', ' ORDER BY kickoff_time
            ) AS upcoming_fixtures
        FROM ranked_fixtures
        WHERE fixture_number <= :horizon
        GROUP BY team_id, team_name
        ORDER BY average_fdr ASC, team_name ASC
        LIMIT :limit
        """,
        {"horizon": horizon, "limit": limit},
    )
    return {
        "source": "fpl_fixtures (stored live fixture schedule)",
        "horizon": horizon,
        "ranking_basis": (
            "lowest average official FPL fixture difficulty over the next "
            f"{horizon} fixtures"
        ),
        "rows": _records(rows),
    }


def get_team_strength_leaderboard(
    metric="attacking", gameweeks=5, limit=10, direction="strongest", scope="recent"
):
    """Rank teams from finalized data with explicit direction and time scope."""
    metric = str(metric).lower()
    direction = str(direction).lower()
    scope = str(scope).lower()
    profiles = {
        "attacking": {
            "strongest_order": "expected_goals DESC, goals_scored DESC, team_name ASC",
            "weakest_order": "expected_goals ASC, goals_scored ASC, team_name ASC",
        },
        "defensive": {
            "strongest_order": (
                "clean_sheet_rate DESC, clean_sheets DESC, team_name ASC"
            ),
            "weakest_order": "clean_sheet_rate ASC, clean_sheets ASC, team_name ASC",
        },
    }
    if metric not in profiles:
        raise ValueError("metric must be 'attacking' or 'defensive'")
    if direction not in {"strongest", "weakest"}:
        raise ValueError("direction must be 'strongest' or 'weakest'")
    if scope not in {"recent", "season"}:
        raise ValueError("scope must be 'recent' or 'season'")

    gameweeks = max(1, min(int(gameweeks), 10))
    limit = max(1, min(int(limit), 15))
    profile = profiles[metric]
    recent_gameweeks_cte = ""
    recent_gameweeks_join = ""
    if scope == "recent":
        recent_gameweeks_cte = """
        recent_gameweeks AS (
            SELECT DISTINCT stats.gameweek
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            ORDER BY stats.gameweek DESC
            LIMIT :gameweeks
        ),
        """
        recent_gameweeks_join = """
            INNER JOIN recent_gameweeks
                ON stats.gameweek = recent_gameweeks.gameweek
        """
    time_label = (
        "current-season" if scope == "season"
        else f"latest {gameweeks} finalized gameweeks"
    )
    if metric == "defensive":
        basis = (
            f"{time_label} defensive weakness: lowest clean-sheet rate first, "
            "then fewest clean sheets"
            if direction == "weakest"
            else f"{time_label} defensive strength: highest clean-sheet rate first, then total clean sheets"
        )
    else:
        basis = (
            f"{time_label} attacking weakness: lowest expected goals first, then goals scored"
            if direction == "weakest"
            else f"{time_label} attacking strength: expected goals first, then goals scored"
        )
    rows = _read_dataframe(
        f"""
        WITH latest_season AS (
            SELECT season
            FROM public.fpl_completed_gameweek_stats
            ORDER BY season DESC
            LIMIT 1
        ),
        {recent_gameweeks_cte}
        team_gameweeks AS (
            SELECT
                stats.team_id,
                MAX(stats.team_name) AS team_name,
                stats.gameweek,
                MAX(COALESCE(stats.fixture_count, 1)) AS fixtures,
                SUM(COALESCE(stats.goals_scored, 0)) AS goals_scored,
                SUM(COALESCE(stats.expected_goals, 0)) AS expected_goals,
                MAX(COALESCE(stats.clean_sheets, 0)) AS clean_sheets
            FROM public.fpl_completed_gameweek_stats AS stats
            INNER JOIN latest_season
                ON stats.season = latest_season.season
            {recent_gameweeks_join}
            GROUP BY stats.team_id, stats.gameweek
        ),
        team_totals AS (
            SELECT
                team_id,
                MAX(team_name) AS team_name,
                SUM(fixtures) AS fixtures,
                SUM(goals_scored) AS goals_scored,
                SUM(expected_goals) AS expected_goals,
                SUM(clean_sheets) AS clean_sheets
            FROM team_gameweeks
            GROUP BY team_id
        )
        SELECT
            team_name,
            fixtures,
            goals_scored,
            ROUND(expected_goals::numeric, 2) AS expected_goals,
            clean_sheets,
            ROUND(
                clean_sheets * 1.0 / NULLIF(fixtures, 0), 2
            ) AS clean_sheet_rate,
            ROUND(
                goals_scored * 1.0 / NULLIF(fixtures, 0), 2
            ) AS goals_per_fixture,
            ROUND(
                expected_goals * 1.0 / NULLIF(fixtures, 0), 2
            ) AS expected_goals_per_fixture
        FROM team_totals
        ORDER BY {profile[f"{direction}_order"]}
        LIMIT :limit
        """,
        {"gameweeks": gameweeks, "limit": limit},
    )
    return {
        "source": (
            "fpl_completed_gameweek_stats (finalized current-season "
            "player-gameweek totals)"
        ),
        "metric": metric,
        "gameweeks": gameweeks if scope == "recent" else None,
        "scope": scope,
        "direction": direction,
        "ranking_basis": basis,
        "rows": _records(rows),
    }
