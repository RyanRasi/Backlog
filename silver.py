"""
Bronze -> Silver transformation for the IGDB dataset.

The silver layer is the canonical, typed, 3NF representation of IGDB data.
Every array column in bronze is exploded into a junction table, every
Unix-epoch timestamp is cast to a proper datetime, and every redundant
reverse-index (companies.developed, franchises.games, collections.games)
is dropped. The output schema maps 1:1 to PostgreSQL types and is safe
to bulk-load via COPY or a framework like SQLAlchemy.

All transformations are expressed in SQL on top of DuckDB's parquet
reader. This has three nice properties:
    1. The exact same SQL will run on PostgreSQL when you promote gold.
    2. DuckDB streams parquet without loading it all into RAM.
    3. Transformations are declarative and easy to read.

Usage
-----
    # default paths
    python silver.py

    # custom paths
    python silver.py --bronze-dir ./bronze --silver-dir ./silver

    # run a subset while iterating
    python silver.py --only games game_genres game_platforms

Outputs (silver/)
-----------------
Dimensions:
    games, genres, themes, platforms, game_modes, player_perspectives,
    keywords, franchises, collections, game_engines, companies,
    release_dates, age_ratings, release_date_regions,
    age_rating_organizations, age_rating_categories, game_types,
    game_statuses, involved_companies

Junctions (exploded from game arrays):
    game_genres, game_themes, game_platforms, game_game_modes,
    game_player_perspectives, game_keywords, game_franchises,
    game_collections, game_game_engines, game_dlcs,
    game_similar_games, game_age_ratings
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import duckdb

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_BRONZE_DIR = Path("bronze")
DEFAULT_SILVER_DIR = Path("silver")
GAMES_FILENAME = "ps3_games.parquet"  # rename to games.parquet when multi-platform


@dataclass(frozen=True)
class Paths:
    """Resolved I/O paths for a single pipeline run."""
    bronze: Path
    silver: Path

    def bronze_file(self, name: str) -> Path:
        return self.bronze / f"{name}.parquet"

    def silver_file(self, name: str) -> Path:
        return self.silver / f"{name}.parquet"


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

def configure_logging(level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    return logging.getLogger("silver")


log = configure_logging()


# --------------------------------------------------------------------------- #
# DuckDB helpers
# --------------------------------------------------------------------------- #

def _write_parquet(con: duckdb.DuckDBPyConnection, select_sql: str, dest: Path) -> int:
    """Materialise a SELECT to parquet and return the row count.

    Using COPY ... TO keeps everything on DuckDB's streaming path; we never
    pull the dataset into Python memory.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    # rows written via a second cheap query; DuckDB caches the parquet metadata
    con.execute(f"COPY ({select_sql}) TO '{dest}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    n = con.execute(f"SELECT count(*) FROM read_parquet('{dest}')").fetchone()[0]
    return int(n)


def _run(
    con: duckdb.DuckDBPyConnection,
    name: str,
    select_sql: str,
    paths: Paths,
) -> None:
    """Run one silver transformation and log the result."""
    t0 = time.perf_counter()
    try:
        rows = _write_parquet(con, select_sql, paths.silver_file(name))
    except duckdb.Error as exc:
        log.error("%-32s FAILED: %s", name, exc)
        raise
    log.info("%-32s %8d rows  (%4.2fs)", name, rows, time.perf_counter() - t0)


# --------------------------------------------------------------------------- #
# Dimension transformations
#
# Each function returns a (name, SQL) pair. SQL reads directly from bronze
# parquet via read_parquet() so there is no intermediate table.
# --------------------------------------------------------------------------- #

def sql_games(paths: Paths) -> str:
    """Cast the games fact, drop opaque/unused columns, keep array columns for
    downstream explode steps (they're dropped from the silver games file)."""
    src = paths.bronze_file(GAMES_FILENAME.removesuffix(".parquet"))
    return f"""
        SELECT
            id                                              AS game_id,
            name,
            slug,
            CAST(summary   AS VARCHAR)                      AS summary,
            CAST(storyline AS VARCHAR)                      AS storyline,
            url,
            version_title,
            CAST(rating               AS DOUBLE)            AS rating,
            CAST(rating_count         AS INTEGER)           AS rating_count,
            CAST(aggregated_rating    AS DOUBLE)            AS aggregated_rating,
            CAST(aggregated_rating_count AS INTEGER)        AS aggregated_rating_count,
            CAST(total_rating         AS DOUBLE)            AS total_rating,
            CAST(total_rating_count   AS INTEGER)           AS total_rating_count,
            CAST(hypes                AS INTEGER)           AS hypes,
            franchise                                       AS primary_franchise_id,
            parent_game                                     AS parent_game_id,
            version_parent                                  AS version_parent_id,
            game_type                                       AS game_type_id,
            game_status                                     AS game_status_id,
            status                                          AS legacy_status_id,
            cover                                           AS cover_id,
            to_timestamp(first_release_date)                AS first_release_date,
            to_timestamp(created_at)                        AS created_at,
            to_timestamp(updated_at)                        AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_lookup(paths: Paths, table: str) -> str:
    """Generic cast for simple lookup tables: id, name, slug, url, timestamps."""
    src = paths.bronze_file(table)
    return f"""
        SELECT
            id,
            name,
            slug,
            url,
            to_timestamp(created_at) AS created_at,
            to_timestamp(updated_at) AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_platforms(paths: Paths) -> str:
    src = paths.bronze_file("platforms")
    return f"""
        SELECT
            id,
            name,
            slug,
            abbreviation,
            alternative_name,
            summary,
            platform_family,
            platform_type,
            generation,
            platform_logo                      AS platform_logo_id,
            url,
            to_timestamp(created_at)           AS created_at,
            to_timestamp(updated_at)           AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_franchises(paths: Paths) -> str:
    """Drop the massive 'games' reverse-index array; we have games.franchises."""
    src = paths.bronze_file("franchises")
    return f"""
        SELECT
            id,
            name,
            slug,
            url,
            to_timestamp(created_at) AS created_at,
            to_timestamp(updated_at) AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_collections(paths: Paths) -> str:
    src = paths.bronze_file("collections")
    return f"""
        SELECT
            id,
            name,
            slug,
            url,
            type                              AS collection_type_id,
            to_timestamp(created_at)          AS created_at,
            to_timestamp(updated_at)          AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_game_engines(paths: Paths) -> str:
    src = paths.bronze_file("game_engines")
    return f"""
        SELECT
            id,
            name,
            slug,
            description,
            logo                              AS logo_id,
            url,
            to_timestamp(created_at)          AS created_at,
            to_timestamp(updated_at)          AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_covers(paths: Paths) -> str:
    """Game cover art. The canonical CDN URL is built from image_id; callers
    can swap the `t_cover_big` template for `t_thumb`, `t_cover_small`,
    `t_720p`, `t_1080p` etc. for other resolutions."""
    src = paths.bronze_file("covers")
    return f"""
        SELECT
            id                                AS cover_id,
            game                              AS game_id,
            image_id,
            width,
            height,
            alpha_channel,
            animated,
            'https://images.igdb.com/igdb/image/upload/t_cover_big/'
                || image_id || '.jpg'         AS cover_url,
            checksum
        FROM read_parquet('{src}')
    """


def sql_external_games(paths: Paths) -> str:
    """Maps IGDB games to external-store IDs (PSN, Steam, GOG, Xbox, etc.).

    IGDB is migrating from the integer `category` enum to a reference table
    `external_game_sources`; we preserve both and also decode `category`
    into a friendly name so a collection tracker can filter without another
    join.
    """
    src = paths.bronze_file("external_games")
    return f"""
        SELECT
            id                                AS external_game_id,
            game                              AS game_id,
            platform                          AS platform_id,
            category                          AS source_category,
            CASE category
                WHEN 1  THEN 'Steam'
                WHEN 5  THEN 'GOG'
                WHEN 11 THEN 'Microsoft Store'
                WHEN 13 THEN 'Apple App Store'
                WHEN 14 THEN 'Twitch'
                WHEN 15 THEN 'Android'
                WHEN 20 THEN 'Amazon ASIN'
                WHEN 22 THEN 'Amazon Luna'
                WHEN 23 THEN 'Amazon ADG'
                WHEN 26 THEN 'Epic Games Store'
                WHEN 28 THEN 'Oculus'
                WHEN 29 THEN 'Utomik'
                WHEN 30 THEN 'iTunes'
                WHEN 31 THEN 'Xbox Marketplace'
                WHEN 32 THEN 'Kartridge'
                WHEN 36 THEN 'PlayStation Store'
                WHEN 37 THEN 'Focus Entertainment'
                WHEN 54 THEN 'Xbox Game Pass Ultimate Cloud'
                WHEN 55 THEN 'GameJolt'
                ELSE 'Other'
            END                               AS source_name,
            uid                               AS external_id,
            name                              AS external_name,
            url                               AS external_url,
            year,
            media,
            countries,
            checksum
        FROM read_parquet('{src}')
    """


def sql_alternative_names(paths: Paths) -> str:
    """Regional titles, abbreviations, working titles, fan names. Critical for
    search recall — users type "FFVII" not "Final Fantasy VII"."""
    src = paths.bronze_file("alternative_names")
    return f"""
        SELECT
            id                                AS alternative_name_id,
            game                              AS game_id,
            name,
            comment,
            checksum
        FROM read_parquet('{src}')
    """


def sql_languages(paths: Paths) -> str:
    """Standalone language lookup. NOTE: without language_supports (game↔language
    bridge) and language_support_types (audio/subtitles/interface), this dim
    can't yet tell you which languages a game ships with. Grab those next."""
    src = paths.bronze_file("languages")
    return f"""
        SELECT
            id,
            name,
            native_name,
            locale,
            to_timestamp(created_at)          AS created_at,
            to_timestamp(updated_at)          AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_companies(paths: Paths) -> str:
    """Drop 'developed' and 'published' reverse-indexes (several MB per company)
    — involved_companies is the authoritative bridge."""
    src = paths.bronze_file("companies")
    return f"""
        SELECT
            id,
            name,
            slug,
            description,
            country,
            logo                              AS logo_id,
            url,
            parent                            AS parent_company_id,
            start_date,
            start_date_format,
            company_size,
            status                            AS company_status,
            to_timestamp(created_at)          AS created_at,
            to_timestamp(updated_at)          AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_involved_companies(paths: Paths) -> str:
    src = paths.bronze_file("involved_companies")
    return f"""
        SELECT
            id,
            game                              AS game_id,
            company                           AS company_id,
            developer,
            publisher,
            porting,
            supporting,
            to_timestamp(created_at)          AS created_at,
            to_timestamp(updated_at)          AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_release_dates(paths: Paths) -> str:
    src = paths.bronze_file("release_dates")
    return f"""
        SELECT
            id,
            game                              AS game_id,
            platform                          AS platform_id,
            release_region                    AS region_id,
            status                            AS status_id,
            date_format,
            human                             AS human_date,
            y                                 AS release_year,
            m                                 AS release_month,
            to_timestamp(date)                AS release_date,
            to_timestamp(created_at)          AS created_at,
            to_timestamp(updated_at)          AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_age_ratings(paths: Paths) -> str:
    src = paths.bronze_file("age_ratings")
    return f"""
        SELECT
            id,
            organization                      AS organization_id,
            rating_category                   AS rating_category_id,
            synopsis,
            checksum
        FROM read_parquet('{src}')
    """


def sql_age_rating_categories(paths: Paths) -> str:
    src = paths.bronze_file("age_rating_categories")
    return f"""
        SELECT
            id,
            rating,
            organization                      AS organization_id,
            to_timestamp(created_at)          AS created_at,
            to_timestamp(updated_at)          AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


def sql_small_lookup(paths: Paths, table: str, payload_col: str) -> str:
    """Tiny lookups with a single non-id column (name / rating / type)."""
    src = paths.bronze_file(table)
    return f"""
        SELECT
            id,
            {payload_col},
            to_timestamp(created_at)          AS created_at,
            to_timestamp(updated_at)          AS updated_at,
            checksum
        FROM read_parquet('{src}')
    """


# --------------------------------------------------------------------------- #
# Junction-table transformations
#
# Each game array column becomes game_<thing> with (game_id, <thing>_id).
# UNNEST explodes the array; the WHERE filters out empty/null arrays so we
# don't emit (game_id, NULL) rows.
# --------------------------------------------------------------------------- #

def sql_game_junction(paths: Paths, array_col: str, fk_col: str) -> str:
    src = paths.bronze_file(GAMES_FILENAME.removesuffix(".parquet"))
    return f"""
        SELECT
            id AS game_id,
            UNNEST({array_col}) AS {fk_col}
        FROM read_parquet('{src}')
        WHERE {array_col} IS NOT NULL AND len({array_col}) > 0
    """


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #

# (silver_name, sql_builder). Keeping these as a list (not a dict) preserves
# execution order for logging; dimensions land before junctions.
TransformFn = Callable[[Paths], str]

PIPELINE: list[tuple[str, TransformFn]] = [
    # ----- dimensions -----
    ("games",                       sql_games),
    ("genres",                      lambda p: sql_lookup(p, "genres")),
    ("themes",                      lambda p: sql_lookup(p, "themes")),
    ("game_modes",                  lambda p: sql_lookup(p, "game_modes")),
    ("player_perspectives",         lambda p: sql_lookup(p, "player_perspectives")),
    ("keywords",                    lambda p: sql_lookup(p, "keywords")),
    ("platforms",                   sql_platforms),
    ("franchises",                  sql_franchises),
    ("collections",                 sql_collections),
    ("game_engines",                sql_game_engines),
    ("covers",                      sql_covers),
    ("external_games",              sql_external_games),
    ("alternative_names",           sql_alternative_names),
    ("languages",                   sql_languages),
    ("companies",                   sql_companies),
    ("involved_companies",          sql_involved_companies),
    ("release_dates",               sql_release_dates),
    ("age_ratings",                 sql_age_ratings),
    ("age_rating_categories",       sql_age_rating_categories),
    ("age_rating_organizations",    lambda p: sql_small_lookup(p, "age_rating_organizations", "name")),
    ("release_date_regions",        lambda p: sql_small_lookup(p, "release_date_regions",    "region")),
    ("game_types",                  lambda p: sql_small_lookup(p, "game_types",              "type")),
    ("game_statuses",               lambda p: sql_small_lookup(p, "game_statuses",           "status")),
    # ----- junction tables (exploded from games arrays) -----
    ("game_genres",                 lambda p: sql_game_junction(p, "genres",              "genre_id")),
    ("game_themes",                 lambda p: sql_game_junction(p, "themes",              "theme_id")),
    ("game_platforms",              lambda p: sql_game_junction(p, "platforms",           "platform_id")),
    ("game_game_modes",             lambda p: sql_game_junction(p, "game_modes",          "game_mode_id")),
    ("game_player_perspectives",    lambda p: sql_game_junction(p, "player_perspectives", "player_perspective_id")),
    ("game_keywords",               lambda p: sql_game_junction(p, "keywords",            "keyword_id")),
    ("game_franchises",             lambda p: sql_game_junction(p, "franchises",          "franchise_id")),
    ("game_collections",            lambda p: sql_game_junction(p, "collections",         "collection_id")),
    ("game_game_engines",           lambda p: sql_game_junction(p, "game_engines",        "game_engine_id")),
    ("game_dlcs",                   lambda p: sql_game_junction(p, "dlcs",                "dlc_game_id")),
    ("game_similar_games",          lambda p: sql_game_junction(p, "similar_games",       "similar_game_id")),
    ("game_age_ratings",            lambda p: sql_game_junction(p, "age_ratings",         "age_rating_id")),
]


# --------------------------------------------------------------------------- #
# Integrity sanity checks (cheap, printed at end)
# --------------------------------------------------------------------------- #

def check_referential_integrity(con: duckdb.DuckDBPyConnection, paths: Paths) -> None:
    """Spot-check a few FK relationships. Warnings only — IGDB's own data is
    known to have dangling references (e.g. keyword IDs that were deleted)."""
    checks = [
        ("game_genres -> genres",
         f"""SELECT count(*) FROM read_parquet('{paths.silver_file("game_genres")}') j
             LEFT JOIN read_parquet('{paths.silver_file("genres")}') d ON j.genre_id = d.id
             WHERE d.id IS NULL"""),
        ("game_platforms -> platforms",
         f"""SELECT count(*) FROM read_parquet('{paths.silver_file("game_platforms")}') j
             LEFT JOIN read_parquet('{paths.silver_file("platforms")}') d ON j.platform_id = d.id
             WHERE d.id IS NULL"""),
        ("involved_companies.company -> companies",
         f"""SELECT count(*) FROM read_parquet('{paths.silver_file("involved_companies")}') ic
             LEFT JOIN read_parquet('{paths.silver_file("companies")}') c ON ic.company_id = c.id
             WHERE c.id IS NULL"""),
        ("release_dates.game -> games (PS3 slice)",
         f"""SELECT count(*) FROM read_parquet('{paths.silver_file("release_dates")}') rd
             JOIN read_parquet('{paths.silver_file("game_platforms")}') gp
               ON rd.game_id = gp.game_id AND gp.platform_id = 9
             LEFT JOIN read_parquet('{paths.silver_file("games")}') g ON rd.game_id = g.game_id
             WHERE g.game_id IS NULL"""),
    ]
    log.info("referential integrity checks")
    for name, sql in checks:
        orphans = con.execute(sql).fetchone()[0]
        level = log.warning if orphans else log.info
        level("  %-48s %d orphans", name, orphans)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

# Tables that are allowed to be missing from bronze — the pipeline will
# log a warning and skip them rather than crash. Anything not listed here
# is considered required and its absence is a hard error.
OPTIONAL_TABLES: set[str] = {
    "covers",
    "external_games",
    "alternative_names",
    "languages",
    # Future additions: grab these next to make language data useful.
    "language_supports",
    "language_support_types",
}


def run(paths: Paths, only: list[str] | None = None) -> None:
    paths.silver.mkdir(parents=True, exist_ok=True)
    log.info("bronze = %s", paths.bronze.resolve())
    log.info("silver = %s", paths.silver.resolve())

    with duckdb.connect() as con:
        # a light PRAGMA that speeds up the parquet-heavy workload
        con.execute("PRAGMA threads=4;")
        con.execute("PRAGMA enable_progress_bar=false;")

        for name, builder in PIPELINE:
            if only and name not in only:
                continue
            if name in OPTIONAL_TABLES and not paths.bronze_file(name).exists():
                log.warning("%-32s SKIPPED (bronze/%s.parquet not found)", name, name)
                continue
            sql = builder(paths)
            _run(con, name, sql, paths)

        if not only:
            check_referential_integrity(con, paths)

    log.info("silver build complete")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bronze-dir", type=Path, default=DEFAULT_BRONZE_DIR)
    p.add_argument("--silver-dir", type=Path, default=DEFAULT_SILVER_DIR)
    p.add_argument("--only", nargs="+", default=None,
                   help="Run only the named silver tables (e.g. --only games game_genres).")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    try:
        run(Paths(bronze=args.bronze_dir, silver=args.silver_dir), only=args.only)
    except duckdb.Error as exc:
        log.error("silver pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())