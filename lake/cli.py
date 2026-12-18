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
