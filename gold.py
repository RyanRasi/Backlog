"""
Silver -> Gold transformation for the IGDB dataset.

The gold layer is purpose-built for downstream consumers:

    dim_games           One wide row per game, with arrays of joined names
                        (genres, themes, platforms, developers, publishers,
                        franchises, keywords). Drives the collection-tracker
                        UI: every filter/facet is a single column access.

    dim_main_games      Subset of dim_games where game_type_name = 'Main Game'.
    dim_dlcs            Subset for DLCs / Expansions / Standalone Expansions.
                        These two are the canonical "main vs add-on" split
                        that the collection tracker uses.

    fact_releases       One row per (game, platform, region) release.
                        This is what you query to answer "show me every
                        PAL PS3 release" or "was X released in Japan?".
                        Region collectors live here.

    dim_companies       Companies enriched with a developed/published count.

    dim_franchises      Franchises with game counts and aggregated ratings.

    game_text_corpus    One row per game with a single `corpus` text column
                        concatenating title, summary, storyline, genres,
                        themes, keywords, developer, and franchise. This
                        is the input to your embedding pipeline.

A companion DDL file (`gold_postgres_ddl.sql`) is emitted alongside the
parquet outputs. It contains CREATE TABLE statements with the right PG
types plus indexes on foreign keys -- pipe it into psql to bootstrap the
production database, then COPY the parquet files in.

Usage
-----
    python gold.py
    python gold.py --silver-dir ./silver --gold-dir ./gold
    python gold.py --platform-id 9          # restrict gold to PS3 (default)
    python gold.py --platform-id 0          # 0 = no platform filter
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb

DEFAULT_SILVER_DIR = Path("silver")
DEFAULT_GOLD_DIR = Path("gold")
DEFAULT_PLATFORM_ID = 9  # PS3


@dataclass(frozen=True)
class Paths:
    silver: Path
    gold: Path

    def s(self, name: str) -> str:
        """Quoted parquet path for use inside SQL."""
        return f"'{self.silver / f'{name}.parquet'}'"

    def silver_has(self, name: str) -> bool:
        """True when the named silver parquet exists on disk."""
        return (self.silver / f"{name}.parquet").exists()

    def g(self, name: str) -> Path:
        return self.gold / f"{name}.parquet"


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
    return logging.getLogger("gold")


log = configure_logging()


# --------------------------------------------------------------------------- #
# DuckDB helpers
# --------------------------------------------------------------------------- #

def _materialise(con: duckdb.DuckDBPyConnection, name: str, select_sql: str, paths: Paths) -> int:
    """Register a gold table as a DuckDB VIEW (so later steps can reference it
    by name) *and* persist it to parquet."""
    con.execute(f"CREATE OR REPLACE VIEW {name} AS {select_sql};")
    dest = paths.g(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY (SELECT * FROM {name}) TO '{dest}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    return int(con.execute(f"SELECT count(*) FROM {name}").fetchone()[0])


def _run(con: duckdb.DuckDBPyConnection, name: str, sql: str, paths: Paths) -> None:
    t0 = time.perf_counter()
    try:
        rows = _materialise(con, name, sql, paths)
    except duckdb.Error as exc:
        log.error("%-24s FAILED: %s", name, exc)
        raise
    log.info("%-24s %8d rows  (%4.2fs)", name, rows, time.perf_counter() - t0)


# --------------------------------------------------------------------------- #
# Helpers for building the wide dim_games view
# --------------------------------------------------------------------------- #

def _name_array_cte(paths: Paths, junction: str, fk: str, dim: str) -> str:
    """CTE that turns game_<thing>(game_id, <fk>) + <dim>(id, name) into
    (game_id, names :: VARCHAR[]). The LIST_SORT keeps array order
    deterministic so parquet diffs stay clean between runs."""
    return f"""
        SELECT j.game_id,
               LIST_SORT(LIST(d.name)) AS names
        FROM   read_parquet({paths.s(junction)}) j
        JOIN   read_parquet({paths.s(dim)})      d ON j.{fk} = d.id
        GROUP BY j.game_id
    """


# --------------------------------------------------------------------------- #
# Gold builders
# --------------------------------------------------------------------------- #

def build_dim_games(con: duckdb.DuckDBPyConnection, paths: Paths, platform_id: int) -> None:
    """Wide denormalised game dimension. Expensive query; runs once."""
    platform_filter = ""
    if platform_id:
        platform_filter = f"""
            AND EXISTS (
                SELECT 1 FROM read_parquet({paths.s("game_platforms")}) gp
                WHERE gp.game_id = g.game_id AND gp.platform_id = {platform_id}
            )
        """

    sql = f"""
        WITH
        genres       AS ({_name_array_cte(paths, "game_genres",              "genre_id",              "genres")}),
        themes       AS ({_name_array_cte(paths, "game_themes",              "theme_id",              "themes")}),
        platforms    AS ({_name_array_cte(paths, "game_platforms",           "platform_id",           "platforms")}),
        modes        AS ({_name_array_cte(paths, "game_game_modes",          "game_mode_id",          "game_modes")}),
        perspectives AS ({_name_array_cte(paths, "game_player_perspectives", "player_perspective_id", "player_perspectives")}),
        keywords     AS ({_name_array_cte(paths, "game_keywords",            "keyword_id",            "keywords")}),
        franchises   AS ({_name_array_cte(paths, "game_franchises",          "franchise_id",          "franchises")}),
        collections  AS ({_name_array_cte(paths, "game_collections",         "collection_id",         "collections")}),
        engines      AS ({_name_array_cte(paths, "game_game_engines",        "game_engine_id",        "game_engines")}),

        -- involved_companies splits a single bridge row into two logical roles
        devs AS (
            SELECT ic.game_id, LIST_SORT(LIST(c.name)) AS names
            FROM   read_parquet({paths.s("involved_companies")}) ic
            JOIN   read_parquet({paths.s("companies")})          c  ON ic.company_id = c.id
            WHERE  ic.developer = TRUE
            GROUP BY ic.game_id
        ),
        pubs AS (
            SELECT ic.game_id, LIST_SORT(LIST(c.name)) AS names
            FROM   read_parquet({paths.s("involved_companies")}) ic
            JOIN   read_parquet({paths.s("companies")})          c  ON ic.company_id = c.id
            WHERE  ic.publisher = TRUE
            GROUP BY ic.game_id
        ),

        -- Optional silver tables: when absent, the CTE returns an empty result
        -- set with the right schema so the downstream SELECT keeps a stable
        -- column list. Consumers can rely on cover_url / alternative_names
        -- always existing, just with NULL / [] when unpopulated.
        covers_cte AS (
            {
                f"SELECT cover_id, image_id, cover_url FROM read_parquet({paths.s('covers')})"
                if paths.silver_has("covers")
                else "SELECT CAST(NULL AS BIGINT) AS cover_id,"
                     " CAST(NULL AS VARCHAR) AS image_id,"
                     " CAST(NULL AS VARCHAR) AS cover_url"
                     " WHERE FALSE"
            }
        ),
        alt_names AS (
            {
                "SELECT game_id, LIST_SORT(LIST(name)) AS names"
                f" FROM read_parquet({paths.s('alternative_names')})"
                " WHERE name IS NOT NULL GROUP BY game_id"
                if paths.silver_has("alternative_names")
                else "SELECT CAST(NULL AS BIGINT) AS game_id,"
                     " CAST([] AS VARCHAR[]) AS names"
                     " WHERE FALSE"
            }
        )

        SELECT
            g.game_id,
            g.name,
            g.slug,
            g.summary,
            g.storyline,
            g.url,
            g.cover_id,
            covers_cte.image_id             AS cover_image_id,
            covers_cte.cover_url,
            -- scalars from lookups
            gt.type                         AS game_type_name,
            gs.status                       AS game_status_name,
            -- role flags: the single source of truth for "is this a DLC?"
            (gt.type = 'Main Game')         AS is_main_game,
            (gt.type IN ('DLC', 'Expansion', 'Standalone Expansion', 'Pack',
                         'Bundle', 'Season', 'Mod', 'Episode', 'Expanded Game',
                         'Port', 'Fork', 'Remake', 'Remaster', 'Update'))
                                            AS is_addon_or_derivative,
            -- denormalised name arrays
            COALESCE(genres.names,        []) AS genre_names,
            COALESCE(themes.names,        []) AS theme_names,
            COALESCE(platforms.names,     []) AS platform_names,
            COALESCE(modes.names,         []) AS game_mode_names,
            COALESCE(perspectives.names,  []) AS player_perspective_names,
            COALESCE(keywords.names,      []) AS keyword_names,
            COALESCE(franchises.names,    []) AS franchise_names,
            COALESCE(collections.names,   []) AS collection_names,
            COALESCE(engines.names,       []) AS game_engine_names,
            COALESCE(devs.names,          []) AS developer_names,
            COALESCE(pubs.names,          []) AS publisher_names,
            COALESCE(alt_names.names,     []) AS alternative_names,
            -- ratings
            g.rating,
            g.rating_count,
            g.total_rating,
            g.total_rating_count,
            g.aggregated_rating,
            g.aggregated_rating_count,
            g.hypes,
            -- dates
            g.first_release_date,
            EXTRACT(year FROM g.first_release_date)::INT AS release_year,
            g.parent_game_id,
            g.version_parent_id,
            g.version_title,
            g.updated_at
        FROM       read_parquet({paths.s("games")})       g
        LEFT JOIN  read_parquet({paths.s("game_types")})    gt ON g.game_type_id   = gt.id
        LEFT JOIN  read_parquet({paths.s("game_statuses")}) gs ON g.game_status_id = gs.id
        LEFT JOIN  covers_cte   ON covers_cte.cover_id  = g.cover_id
        LEFT JOIN  genres       ON genres.game_id       = g.game_id
        LEFT JOIN  themes       ON themes.game_id       = g.game_id
        LEFT JOIN  platforms    ON platforms.game_id    = g.game_id
        LEFT JOIN  modes        ON modes.game_id        = g.game_id
        LEFT JOIN  perspectives ON perspectives.game_id = g.game_id
        LEFT JOIN  keywords     ON keywords.game_id     = g.game_id
        LEFT JOIN  franchises   ON franchises.game_id   = g.game_id
        LEFT JOIN  collections  ON collections.game_id  = g.game_id
        LEFT JOIN  engines      ON engines.game_id      = g.game_id
        LEFT JOIN  devs         ON devs.game_id         = g.game_id
        LEFT JOIN  pubs         ON pubs.game_id         = g.game_id
        LEFT JOIN  alt_names    ON alt_names.game_id    = g.game_id
        WHERE 1=1
        {platform_filter}
    """
    _run(con, "dim_games", sql, paths)


def build_splits(con: duckdb.DuckDBPyConnection, paths: Paths) -> None:
    """Main-game and DLC splits. These are physical parquet files so a
    consumer app doesn't have to know about the is_addon_or_derivative flag."""
    _run(con, "dim_main_games",
         "SELECT * FROM dim_games WHERE is_main_game",
         paths)
    _run(con, "dim_dlcs",
         "SELECT * FROM dim_games WHERE is_addon_or_derivative OR parent_game_id IS NOT NULL",
         paths)


def build_fact_releases(con: duckdb.DuckDBPyConnection, paths: Paths, platform_id: int) -> None:
    """One row per (game, platform, region, date). Drives 'what's in my PAL
    PS3 collection' queries — the collection_tracker filters here."""
    platform_filter = f"AND rd.platform_id = {platform_id}" if platform_id else ""
    sql = f"""
        SELECT
            rd.id                       AS release_date_id,
            rd.game_id,
            g.name                      AS game_name,
            g.slug                      AS game_slug,
            rd.platform_id,
            pl.name                     AS platform_name,
            rd.region_id,
            r.region                    AS region_name,
            rd.release_date,
            rd.release_year,
            rd.release_month,
            rd.human_date,
            rd.status_id
        FROM       read_parquet({paths.s("release_dates")})        rd
        JOIN       read_parquet({paths.s("games")})                 g  ON rd.game_id    = g.game_id
        LEFT JOIN  read_parquet({paths.s("platforms")})             pl ON rd.platform_id = pl.id
        LEFT JOIN  read_parquet({paths.s("release_date_regions")})  r  ON rd.region_id   = r.id
        WHERE 1=1 {platform_filter}
    """
    _run(con, "fact_releases", sql, paths)


def build_dim_companies(con: duckdb.DuckDBPyConnection, paths: Paths) -> None:
    sql = f"""
        WITH counts AS (
            SELECT
                company_id,
                COUNT(*) FILTER (WHERE developer) AS games_developed,
                COUNT(*) FILTER (WHERE publisher) AS games_published,
                COUNT(*) FILTER (WHERE porting)   AS games_ported,
                COUNT(*) FILTER (WHERE supporting) AS games_supported
            FROM read_parquet({paths.s("involved_companies")})
            GROUP BY company_id
        )
        SELECT
            c.id                         AS company_id,
            c.name,
            c.slug,
            c.description,
            c.country,
            c.url,
            c.parent_company_id,
            c.start_date,
            c.company_size,
            c.company_status,
            COALESCE(cnt.games_developed, 0) AS games_developed,
            COALESCE(cnt.games_published, 0) AS games_published,
            COALESCE(cnt.games_ported,    0) AS games_ported,
            COALESCE(cnt.games_supported, 0) AS games_supported
        FROM      read_parquet({paths.s("companies")}) c
        LEFT JOIN counts cnt ON cnt.company_id = c.id
    """
    _run(con, "dim_companies", sql, paths)


def build_dim_external_game_ids(con: duckdb.DuckDBPyConnection, paths: Paths,
                                 platform_id: int) -> None:
    """Maps IGDB game_ids to their IDs on external storefronts — PSN, Steam,
    GOG, Xbox, etc. This is the table a collection tracker joins against
    when a user imports their PSN library: match a PSN product ID here, get
    back the IGDB game_id, then fan out to dim_games for everything else.

    No-op (skipped) when external_games silver is missing."""
    if not paths.silver_has("external_games"):
        log.warning("%-24s SKIPPED (silver/external_games.parquet not found)",
                    "dim_external_game_ids")
        return

    # Only keep external IDs for the target platform so PS3 builds don't carry
    # Steam/Xbox rows. platform_id=0 disables the filter (multi-platform build).
    platform_filter = f"WHERE eg.platform_id = {platform_id}" if platform_id else ""

    sql = f"""
        SELECT
            eg.external_game_id,
            eg.game_id,
            eg.source_category,
            eg.source_name,
            eg.external_id,
            eg.external_name,
            eg.external_url,
            eg.year,
            eg.platform_id,
            pl.name                          AS platform_name,
            eg.countries
        FROM      read_parquet({paths.s("external_games")}) eg
        LEFT JOIN read_parquet({paths.s("platforms")})      pl ON eg.platform_id = pl.id
        {platform_filter}
    """
    _run(con, "dim_external_game_ids", sql, paths)


def build_dim_franchises(con: duckdb.DuckDBPyConnection, paths: Paths) -> None:
    sql = f"""
        WITH stats AS (
            SELECT
                gf.franchise_id,
                COUNT(DISTINCT gf.game_id)     AS game_count,
                AVG(g.total_rating)            AS avg_rating,
                MIN(g.first_release_date)      AS first_release,
                MAX(g.first_release_date)      AS latest_release
            FROM      read_parquet({paths.s("game_franchises")}) gf
            LEFT JOIN read_parquet({paths.s("games")}) g ON g.game_id = gf.game_id
            GROUP BY gf.franchise_id
        )
        SELECT
            f.id       AS franchise_id,
            f.name,
            f.slug,
            f.url,
            COALESCE(s.game_count, 0) AS game_count,
            s.avg_rating,
            s.first_release,
            s.latest_release
        FROM      read_parquet({paths.s("franchises")}) f
        LEFT JOIN stats s ON s.franchise_id = f.id
    """
    _run(con, "dim_franchises", sql, paths)


def build_game_text_corpus(con: duckdb.DuckDBPyConnection, paths: Paths) -> None:
    """LLM embedding input. Each game's full text identity in a single column.

    Format matters here — structured labels ('Genres: ...') help retrieval
    models lock onto the right facets. Uses dim_games so we inherit the
    platform filter applied there.
    """
    sql = """
        SELECT
            game_id,
            name,
            'Title: '       || name                                                   || chr(10) ||
            CASE WHEN summary     IS NOT NULL AND length(summary) > 0
                 THEN 'Summary: '     || summary                      || chr(10) ELSE '' END ||
            CASE WHEN storyline   IS NOT NULL AND length(storyline) > 0
                 THEN 'Storyline: '   || storyline                    || chr(10) ELSE '' END ||
            CASE WHEN len(genre_names)     > 0
                 THEN 'Genres: '      || array_to_string(genre_names,     ', ') || chr(10) ELSE '' END ||
            CASE WHEN len(theme_names)     > 0
                 THEN 'Themes: '      || array_to_string(theme_names,     ', ') || chr(10) ELSE '' END ||
            CASE WHEN len(keyword_names)   > 0
                 THEN 'Keywords: '    || array_to_string(keyword_names,   ', ') || chr(10) ELSE '' END ||
            CASE WHEN len(franchise_names) > 0
                 THEN 'Franchise: '   || array_to_string(franchise_names, ', ') || chr(10) ELSE '' END ||
            CASE WHEN len(developer_names) > 0
                 THEN 'Developer: '   || array_to_string(developer_names, ', ') || chr(10) ELSE '' END ||
            CASE WHEN len(publisher_names) > 0
                 THEN 'Publisher: '   || array_to_string(publisher_names, ', ') || chr(10) ELSE '' END ||
            CASE WHEN len(alternative_names) > 0
                 THEN 'Also known as: ' || array_to_string(alternative_names, ', ') || chr(10) ELSE '' END
            AS corpus,
            summary,
            storyline,
            genre_names,
            theme_names,
            keyword_names,
            franchise_names,
            developer_names,
            publisher_names,
            alternative_names,
            first_release_date,
            total_rating,
            total_rating_count
        FROM dim_games
    """
    _run(con, "game_text_corpus", sql, paths)


# --------------------------------------------------------------------------- #
# PostgreSQL DDL emitter
#
# Writes a CREATE TABLE statement per gold table using the silver/gold
# parquet schemas. Run the resulting SQL in psql to bootstrap production.
# --------------------------------------------------------------------------- #

DUCKDB_TO_PG = {
    "BIGINT": "bigint",
    "INTEGER": "integer",
    "SMALLINT": "smallint",
    "BOOLEAN": "boolean",
    "DOUBLE": "double precision",
    "FLOAT": "real",
    "VARCHAR": "text",
    "TIMESTAMP": "timestamp",
    "TIMESTAMP WITH TIME ZONE": "timestamptz",
    "DATE": "date",
}


def _pg_type(duckdb_type: str) -> str:
    t = duckdb_type.upper().strip()
    if t.endswith("[]"):
        return _pg_type(t[:-2]) + "[]"
    return DUCKDB_TO_PG.get(t, "text")


def emit_postgres_ddl(con: duckdb.DuckDBPyConnection, paths: Paths,
                      tables: list[str]) -> None:
    """Dump CREATE TABLE DDL for each gold view to gold_postgres_ddl.sql."""
    lines: list[str] = [
        "-- Auto-generated from gold.py — PostgreSQL DDL for the gold layer.",
        "-- Load strategy:",
        "--   1. Run this file: psql ... -f gold_postgres_ddl.sql",
        "--   2. Bulk-load each parquet via \\copy or pg_parquet/duckdb_fdw.",
        "-- Primary keys are declared where unambiguous; collection-app tables",
        "-- (users, user_collections, user_game_items) belong in your app schema.",
        "",
    ]
    pk_map = {
        "dim_games":              "game_id",
        "dim_main_games":         "game_id",
        "dim_dlcs":               "game_id",
        "dim_companies":          "company_id",
        "dim_franchises":         "franchise_id",
        "fact_releases":          "release_date_id",
        "dim_external_game_ids":  "external_game_id",
        "game_text_corpus":       "game_id",
    }

    for table in tables:
        schema = con.execute(f"DESCRIBE {table}").fetchall()
        cols = []
        for name, duckdb_type, *_ in schema:
            cols.append(f"    {name} {_pg_type(duckdb_type)}")
        pk = pk_map.get(table)
        if pk:
            cols.append(f"    PRIMARY KEY ({pk})")
        lines.append(f"DROP TABLE IF EXISTS {table} CASCADE;")
        lines.append(f"CREATE TABLE {table} (")
        lines.append(",\n".join(cols))
        lines.append(");")
        lines.append("")

    # indexes that pay for themselves immediately
    lines += [
        "CREATE INDEX IF NOT EXISTS idx_fact_releases_platform_region ON fact_releases (platform_id, region_id);",
        "CREATE INDEX IF NOT EXISTS idx_fact_releases_game            ON fact_releases (game_id);",
        "CREATE INDEX IF NOT EXISTS idx_dim_games_slug                ON dim_games (slug);",
        "CREATE INDEX IF NOT EXISTS idx_dim_games_parent              ON dim_games (parent_game_id);",
        "CREATE INDEX IF NOT EXISTS idx_dim_games_main                ON dim_games (is_main_game);",
        "-- GIN indexes unlock array-containment queries (WHERE 'Shooter' = ANY(genre_names))",
        "CREATE INDEX IF NOT EXISTS idx_dim_games_genres_gin          ON dim_games USING gin (genre_names);",
        "CREATE INDEX IF NOT EXISTS idx_dim_games_platforms_gin       ON dim_games USING gin (platform_names);",
        "CREATE INDEX IF NOT EXISTS idx_dim_games_keywords_gin        ON dim_games USING gin (keyword_names);",
        "CREATE INDEX IF NOT EXISTS idx_dim_games_alt_names_gin       ON dim_games USING gin (alternative_names);",
        "-- External ID lookups: the critical path for collection-tracker imports",
        "CREATE INDEX IF NOT EXISTS idx_external_source_uid           ON dim_external_game_ids (source_name, external_id);",
        "CREATE INDEX IF NOT EXISTS idx_external_game                 ON dim_external_game_ids (game_id);",
        "",
    ]

    out = paths.gold / "gold_postgres_ddl.sql"
    out.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s (%d tables)", out, len(tables))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

GOLD_TABLES = [
    "dim_games",
    "dim_main_games",
    "dim_dlcs",
    "fact_releases",
    "dim_companies",
    "dim_franchises",
    "dim_external_game_ids",
    "game_text_corpus",
]


def run(paths: Paths, platform_id: int) -> None:
    paths.gold.mkdir(parents=True, exist_ok=True)
    log.info("silver = %s", paths.silver.resolve())
    log.info("gold   = %s", paths.gold.resolve())
    log.info("platform filter = %s", platform_id or "none (multi-platform build)")

    with duckdb.connect() as con:
        con.execute("PRAGMA threads=4;")

        build_dim_games(con, paths, platform_id)
        build_splits(con, paths)
        build_fact_releases(con, paths, platform_id)
        build_dim_companies(con, paths)
        build_dim_franchises(con, paths)
        build_dim_external_game_ids(con, paths, platform_id)
        build_game_text_corpus(con, paths)

        # Only ask for DDL for tables that actually materialised this run
        existing = [t for t in GOLD_TABLES
                    if con.execute(
                        "SELECT 1 FROM duckdb_views() WHERE view_name = ? "
                        "UNION ALL SELECT 1 FROM duckdb_tables() WHERE table_name = ?",
                        [t, t]).fetchone() is not None]
        emit_postgres_ddl(con, paths, existing)

    log.info("gold build complete")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--silver-dir", type=Path, default=DEFAULT_SILVER_DIR)
    p.add_argument("--gold-dir",   type=Path, default=DEFAULT_GOLD_DIR)
    p.add_argument("--platform-id", type=int, default=DEFAULT_PLATFORM_ID,
                   help="Restrict gold to a single platform; 0 = no filter. Default: 9 (PS3).")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    try:
        run(Paths(silver=args.silver_dir, gold=args.gold_dir), platform_id=args.platform_id)
    except duckdb.Error as exc:
        log.error("gold pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())