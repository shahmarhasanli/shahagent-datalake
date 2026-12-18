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
    catalog = open_catalog(settings)
    report = ingest(open_store(settings), catalog, Redactor(settings.redaction_key_bytes))
    _print_ingest(report)
    _apply_deletions(catalog)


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
    catalog = open_catalog(settings)
    report = rebuild(open_store(settings), catalog, Redactor(settings.redaction_key_bytes), names)
    _print_ingest(report)
    _apply_deletions(catalog)


def _print_deletions(report) -> None:
    typer.echo(f"contact deletions applied: {report.contact_deletions}")
    for name, count in sorted(report.rows_deleted.items()):
        if count:
            typer.echo(f"    rows removed from {name}: {count}")
    for tenant in report.workspaces_purged:
        typer.echo(f"workspace purged (deleted 30+ days): {tenant}")


def _apply_deletions(catalog) -> None:
    """Re-applied after every ingest, so data re-read from bronze can't come back."""
    from lake.governance import apply_deletions

    settings = get_settings()
    _print_deletions(apply_deletions(catalog, fallback_terms_version=settings.current_terms_version))


governance_app = typer.Typer(no_args_is_help=True, help="Consent and deletions.")
app.add_typer(governance_app, name="governance")


@governance_app.command("status")
def governance_status_command() -> None:
    """Each workspace's consent state, by hashed id. Only eligible workspaces reach gold."""
    from lake.catalog import open_catalog
    from lake.governance import resolve, tenant_hash

    settings = get_settings()
    governance = resolve(open_catalog(settings), fallback_terms_version=settings.current_terms_version)
    typer.echo(f"current terms version: {governance.current_terms_version or 'unknown'}")
    header = f"{'workspace':14} {'eligible':9} {'reason':22} {'terms':10} {'deleted':12} purge_due"
    typer.echo(header)
    typer.echo("-" * len(header))
    for status in sorted(governance.workspaces.values(), key=lambda item: (not item.eligible, item.reason)):
        deleted = status.deleted_at.date().isoformat() if status.deleted_at else "-"
        typer.echo(
            f"{tenant_hash(status.tenant_id):14} {'yes' if status.eligible else 'no':9} {status.reason:22} "
            f"{status.terms_version or '-':10} {deleted:12} {'yes' if status.purge_due else 'no'}"
        )
    typer.echo(f"eligible: {len(governance.eligible_tenants)} of {len(governance.workspaces)}")


@app.command("apply-deletions")
def apply_deletions_command(
    purge_bronze: bool = typer.Option(False, "--purge-bronze", help="Also delete bronze of purged workspaces."),
    confirm: bool = typer.Option(False, "--confirm", help="Needed with --purge-bronze: bronze deletes are final."),
) -> None:
    """Apply contact deletions and purge workspaces deleted 30+ days ago from silver."""
    from lake.catalog import open_catalog
    from lake.governance import apply_deletions

    settings = get_settings()
    report = apply_deletions(
        open_catalog(settings),
        open_store(settings),
        purge_bronze=purge_bronze and confirm,
        fallback_terms_version=settings.current_terms_version,
    )
    _print_deletions(report)
    if purge_bronze and not confirm:
        typer.echo(
            f"{report.bronze_objects} bronze objects belong to purged workspaces. Nothing was deleted from "
            "bronze: run again with --purge-bronze --confirm to delete them for good."
        )
        raise typer.Exit(code=2)
    if report.bronze_deleted:
        typer.echo(f"bronze objects deleted: {report.bronze_objects}")


@app.command("build-gold")
def build_gold_command(
    dataset: str = typer.Argument(..., help="sft_chat, tool_calls, dpo_pairs or eval_holdout."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the counts only; write nothing."),
) -> None:
    """Build a new version of a gold dataset from the eligible workspaces' silver data."""
    from lake.catalog import open_catalog
    from lake.gold.build import build
    from lake.gold.builders import DATASETS
    from lake.storage import open_gold_store

    if dataset not in DATASETS:
        typer.echo(f"Unknown dataset {dataset!r}; one of {', '.join(DATASETS)}.", err=True)
        raise typer.Exit(code=2)
    settings = get_settings()
    result = build(
        dataset,
        open_catalog(settings),
        open_gold_store(settings),
        settings.gold_prefix,
        dry_run=dry_run,
        fallback_terms_version=settings.current_terms_version,
    )
    manifest = result.manifest
    selection = manifest["selection"]
    typer.echo(f"{dataset}: eligible workspaces {manifest['eligible_workspaces']}, found {selection['found']}, "
               f"near-duplicates dropped {selection['near_duplicates_dropped']}, "
               f"cap dropped {selection['tenant_cap']['dropped']}")  # fmt: skip
    if selection["tenant_cap"]["note"]:
        typer.echo(f"  tenant cap {selection['tenant_cap']['note']}")
    for split, counts in manifest["splits"].items():
        typer.echo(f"  {split}: {counts['rows']} rows, languages {counts['by_language']}, "
                   f"labels {counts['by_label_source']}")  # fmt: skip
    if result.prefix:
        typer.echo(f"written: {result.prefix}/ (manifest.json last)")


@app.command("readiness")
def readiness_command() -> None:
    """Is there enough consented data for a fine-tuning smoke run? Exits 1 when not."""
    from lake.catalog import open_catalog
    from lake.readiness import check
    from lake.storage import open_gold_store

    settings = get_settings()
    result = check(
        open_catalog(settings),
        open_gold_store(settings),
        settings.gold_prefix,
        fallback_terms_version=settings.current_terms_version,
    )
    for item in result.checks:
        mark = {True: "PASS", False: "FAIL", None: "info"}[item.passed]
        typer.echo(f"{mark:5} {item.name:26} {item.detail}")
    typer.echo("ready for a smoke run" if result.ready else "not ready")
    if not result.ready:
        raise typer.Exit(code=1)
