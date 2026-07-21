#!/usr/bin/env python3
"""
singlestore_bulk_update.py

Connects to a SingleStore (MemSQL) database, counts rows in a given
schema/table matching a filter, and updates a set of columns on those
same rows to new values.

Requires:
    pip install singlestoredb

Usage examples
--------------
Dry run (just shows the count and the SQL that would run):
    python singlestore_bulk_update.py \
        --host mydb-host.svc.singlestore.com \
        --port 3306 \
        --user admin \
        --password '******' \
        --database mydb \
        --schema mydb \
        --table orders \
        --filter "status='pending',region='EU'" \
        --set "status='cancelled',updated_by='batch_job'" \
        --dry-run

Actually perform the update:
    python singlestore_bulk_update.py \
        --host mydb-host.svc.singlestore.com \
        --user admin \
        --password '******' \
        --database mydb \
        --table orders \
        --filter "status='pending',region='EU'" \
        --set "status='cancelled',updated_by='batch_job'"

You can also set connection details via environment variables instead
of passing them on the command line:
    SS_HOST, SS_PORT, SS_USER, SS_PASSWORD, SS_DATABASE

Filter / Set syntax
--------------------
--filter and --set both take a comma-separated list of
    column=value
pairs. Values are parsed with Python's literal rules where possible
(numbers, quoted strings, True/False/None); anything else is treated
as a plain string. Column names are validated against a strict
identifier pattern to prevent SQL injection via column names (values
are always sent as bound parameters, never string-interpolated).

If you need more complex filter logic (OR, IN, ranges, etc.) than
simple "col=value AND col=value", use --where to pass a raw SQL WHERE
clause instead of --filter. --where is inserted as-is, so only use it
with trusted, hand-written SQL -- never with untrusted user input.
"""

import argparse
import os
import sys
import re
import logging

try:
    import singlestoredb as s2
except ImportError:
    print(
        "Missing dependency 'singlestoredb'. Install it with:\n"
        "    pip install singlestoredb",
        file=sys.stderr,
    )
    sys.exit(1)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def quote_ident(name: str) -> str:
    """Validate and backtick-quote a SQL identifier (column/table/schema name)."""
    if not IDENTIFIER_RE.match(name):
        raise ValueError(
            f"Refusing to use {name!r} as an identifier: only letters, "
            "digits, and underscores are allowed, and it must not start "
            "with a digit."
        )
    return f"`{name}`"


def parse_literal(raw: str):
    """Best-effort parse of a value string into a Python literal (int, float,
    bool, None, or quoted string). Falls back to the raw string if nothing
    else matches."""
    raw = raw.strip()

    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]

    low = raw.lower()
    if low == "null" or low == "none":
        return None
    if low == "true":
        return True
    if low == "false":
        return False

    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass

    return raw


def parse_pairs(spec: str):
    """Parse 'col1=val1,col2=val2' into an ordered list of (col, value)
    tuples. Handles values that themselves contain commas if quoted."""
    pairs = []
    # Split on commas that are not inside quotes.
    tokens = re.findall(r"""(?:[^,'"]|'[^']*'|"[^"]*")+""", spec)
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Malformed column=value pair: {token!r}")
        col, val = token.split("=", 1)
        col = col.strip()
        quote_ident(col)  # validates, raises if invalid
        pairs.append((col, parse_literal(val)))
    return pairs


def build_where(filter_pairs, raw_where):
    """Build a parameterized WHERE clause from either --filter pairs or a
    raw --where string. Returns (where_sql, params)."""
    if raw_where:
        return raw_where, []

    if not filter_pairs:
        raise ValueError(
            "Refusing to run without a filter. Pass --filter or --where "
            "to scope the operation. If you really intend to affect every "
            "row, pass --where '1=1' explicitly."
        )

    clauses = []
    params = []
    for col, val in filter_pairs:
        if val is None:
            clauses.append(f"{quote_ident(col)} IS NULL")
        else:
            clauses.append(f"{quote_ident(col)} = %s")
            params.append(val)
    return " AND ".join(clauses), params


def build_set_clause(set_pairs):
    clauses = []
    params = []
    for col, val in set_pairs:
        clauses.append(f"{quote_ident(col)} = %s")
        params.append(val)
    return ", ".join(clauses), params


def qualified_table(schema, table):
    if schema:
        return f"{quote_ident(schema)}.{quote_ident(table)}"
    return quote_ident(table)


def main():
    parser = argparse.ArgumentParser(
        description="Count and bulk-update rows in a SingleStore table.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", default=os.environ.get("SS_HOST"), help="DB host")
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("SS_PORT", 3306)), help="DB port"
    )
    parser.add_argument("--user", default=os.environ.get("SS_USER"), help="DB user")
    parser.add_argument(
        "--password",
        default=os.environ.get("SS_PASSWORD"),
        help="DB password (prefer env var SS_PASSWORD to keep it off the CLI history)",
    )
    parser.add_argument(
        "--database", default=os.environ.get("SS_DATABASE"), help="Default database to connect to"
    )
    parser.add_argument("--schema", default=None, help="Schema/database the table lives in (defaults to --database)")
    parser.add_argument("--table", required=True, help="Table name")
    parser.add_argument(
        "--filter",
        default=None,
        help="Comma-separated col=value pairs, ANDed together, e.g. \"status='pending',region='EU'\"",
    )
    parser.add_argument(
        "--where",
        default=None,
        help="Raw SQL WHERE clause (overrides --filter). Use only with trusted input.",
    )
    parser.add_argument(
        "--set",
        required=True,
        help="Comma-separated col=value pairs to update, e.g. \"status='done',updated_by='job'\"",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional: cap rows updated per UPDATE statement using LIMIT (requires an ORDER BY-friendly table); omit for a single UPDATE covering all matching rows.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show the count and the SQL that would run; do not modify data.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive confirmation prompt before updating.",
    )
    args = parser.parse_args()

    missing = [n for n in ("host", "user", "password", "database") if not getattr(args, n)]
    if missing:
        parser.error(
            "Missing required connection info: "
            + ", ".join(f"--{m}" for m in missing)
            + " (or set SS_HOST / SS_USER / SS_PASSWORD / SS_DATABASE)"
        )

    schema = args.schema or args.database
    table_ref = qualified_table(schema, args.table)

    try:
        filter_pairs = parse_pairs(args.filter) if args.filter else []
        set_pairs = parse_pairs(args.set)
        where_sql, where_params = build_where(filter_pairs, args.where)
        set_sql, set_params = build_set_clause(set_pairs)
    except ValueError as e:
        log.error(str(e))
        sys.exit(1)

    count_sql = f"SELECT COUNT(*) FROM {table_ref} WHERE {where_sql}"
    update_sql = f"UPDATE {table_ref} SET {set_sql} WHERE {where_sql}"
    if args.batch_size:
        update_sql += f" LIMIT {int(args.batch_size)}"

    log.info("Connecting to %s:%s as %s ...", args.host, args.port, args.user)
    conn = s2.connect(
        host=args.host,
        port=args.port,
        user=args.user,
        password=args.password,
        database=args.database,
    )

    try:
        with conn.cursor() as cur:
            cur.execute(count_sql, where_params)
            (matched,) = cur.fetchone()
            log.info("Rows matching filter: %d", matched)
            log.info("COUNT SQL:  %s", count_sql)
            log.info("UPDATE SQL: %s", update_sql)

            if matched == 0:
                log.info("Nothing to update.")
                return

            if args.dry_run:
                log.info("Dry run only -- no changes made.")
                return

            if not args.yes:
                resp = input(
                    f"About to update {matched} row(s) in {schema}.{args.table}. Proceed? [y/N] "
                )
                if resp.strip().lower() not in ("y", "yes"):
                    log.info("Aborted by user.")
                    return

            if args.batch_size:
                total_updated = 0
                while True:
                    cur.execute(update_sql, set_params + where_params)
                    affected = cur.rowcount
                    conn.commit()
                    total_updated += affected
                    log.info("Batch updated %d rows (total so far: %d)", affected, total_updated)
                    if affected == 0:
                        break
                log.info("Done. Total rows updated: %d", total_updated)
            else:
                cur.execute(update_sql, set_params + where_params)
                conn.commit()
                log.info("Done. Rows updated: %d", cur.rowcount)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
