"""The ``lake`` command. Run ``uv run lake --help``."""

from __future__ import annotations

from datetime import date

import typer

from lake import doctor
from lake.config import get_settings
from lake.storage import open_store

app = typer.Typer(no_args_is_help=True, add_completion=False, help="ShahAgent AI data lake pipeline.")


@app.callback()
def main() -> None:
    """Bronze -> silver -> gold. Settings come from LAKE_* environment variables."""


@app.command("doctor")
def doctor_command(
    since: str | None = typer.Option(None, help="Only objects from this UTC day on (YYYY-MM-DD)."),
) -> None:
    """Parse every bronze line and report counts per dataset. Exits 1 when anything is unusable."""
    settings = get_settings()
    since_day = date.fromisoformat(since) if since else None
    reports = doctor.check(open_store(settings), since_day)

    typer.echo(f"mode={settings.mode.value} prefix={settings.bronze_prefix}")
    header = f"{'dataset':32} {'objects':>8} {'lines':>9} {'valid':>9} {'bad':>6}  days"
    typer.echo(header)
    typer.echo("-" * len(header))
    for report in reports:
        bad = sum(report.failures.values()) + report.tenant_mismatches
        days = f"{report.first_day}..{report.last_day}" if report.first_day else "-"
        typer.echo(f"{report.dataset:32} {report.objects:>8} {report.lines:>9} {report.valid:>9} {bad:>6}  {days}")
        for reason, count in sorted(report.failures.items()):
            typer.echo(f"    {reason}: {count}")
        for schema, count in sorted(report.unknown_schemas.items()):
            typer.echo(f"    unknown schema {schema}: {count}")
        if report.tenant_mismatches:
            typer.echo(f"    tenant_id differs from the object's partition: {report.tenant_mismatches}")
        if report.unreadable_objects:
            typer.echo(f"    unreadable objects: {report.unreadable_objects}")

    if not all(report.ok for report in reports):
        raise typer.Exit(code=1)


def _print_ingest(report) -> None:
    header = f"{'dataset':32} {'objects':>8} {'lines':>9} {'written':>9} {'retry':>6}"
    typer.echo(header)
    typer.echo("-" * len(header))
    for item in report.datasets:
        typer.echo(
            f"{item.dataset:32} {item.objects:>8} {item.lines:>9} {item.rows_written:>9} {item.objects_to_retry:>6}"
        )
        for reason, count in sorted(item.skipped.items()):
            typer.echo(f"    skipped {reason}: {count}")
    if report.stale_objects:
        typer.echo(
            f"{report.stale_objects} objects were redacted by an older REDACTION_VERSION: "
            "run `lake rebuild-silver --all`."
        )


@app.command("ingest")
def ingest_command() -> None:
    """Bronze -> silver for every object not ingested yet. Safe to re-run."""
    from lake.catalog import open_catalog
    from lake.silver.ingest import ingest
    from lake.silver.redact import Redactor

    settings = get_settings()
    report = ingest(open_store(settings), open_catalog(settings), Redactor(settings.redaction_key_bytes))
    _print_ingest(report)


@app.command("rebuild-silver")
def rebuild_silver_command(
    table: list[str] = typer.Option([], "--table", help="Silver table to rebuild; repeat for several."),
    all_tables: bool = typer.Option(False, "--all", help="Rebuild every silver table."),
) -> None:
    """Drop silver tables and ingest their bronze again, e.g. after REDACTION_VERSION changes."""
    from lake.catalog import open_catalog
    from lake.silver import tables
    from lake.silver.ingest import rebuild
    from lake.silver.redact import Redactor

    names = list(tables.TABLES) if all_tables else table
    unknown = [name for name in names if name not in tables.TABLES]
    if not names or unknown:
        typer.echo(f"Name tables with --table ({', '.join(tables.TABLES)}) or pass --all.", err=True)
        raise typer.Exit(code=2)

    settings = get_settings()
    report = rebuild(open_store(settings), open_catalog(settings), Redactor(settings.redaction_key_bytes), names)
    _print_ingest(report)
