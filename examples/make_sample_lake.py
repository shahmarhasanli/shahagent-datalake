"""Writes a small bronze lake with made-up conversations, so you can try the pipeline without a backend.

uv run python examples/make_sample_lake.py

It writes to the local lake folder (``LAKE_LOCAL_ROOT``, default ``lake-data``) and never into one that has bronze.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lake.config import LakeMode, Settings
from tests.bronze_factory import BronzeWriter
from tests.lake_builder import DAY, Lake

QUESTIONS = [
    (
        "Hello, my name is Laura Bennett. Is {n}:15 tomorrow free? My number is +44 20 7946 0{n:03d}.",
        "Yes, {n}:15 is free.",
    ),
    ("Salam, {n} nömrəli sifarişim haradadır? E-poçtum: aysel{n}@example.com", "Sifarişiniz {n} yoldadır."),
    ("Merhaba, {n} numaralı ürünün fiyatı nedir?", "{n} numaralı ürün {n}0 lira."),
]


def main() -> None:
    settings = Settings()
    if settings.mode != LakeMode.local:
        sys.exit("This writes a local lake only. Unset LAKE_MODE.")
    root = Path(settings.local_root)
    if (root / settings.bronze_prefix).exists():
        sys.exit(
            f"{root / settings.bronze_prefix} already exists. Delete it, or set LAKE_LOCAL_ROOT to another folder."
        )

    bronze = BronzeWriter(root, settings.bronze_prefix)
    lake = Lake(bronze, store=None, catalog=None, redactor=None)  # used here only to write bronze
    sharing = lake.workspace()
    not_sharing = lake.workspace(sharing=False)
    for n in range(10, 40):
        question, answer = QUESTIONS[n % len(QUESTIONS)]
        reply = lake.reply(sharing, user=question.format(n=n), answer=answer.format(n=n), tools=n % 5 == 0)
        if n % 4 == 0:
            lake.vote(reply, "up")
        elif n % 7 == 0:
            lake.vote(reply, "down")
    for _ in range(5):
        lake.reply(not_sharing)
    bronze.write("governance/consent_snapshots", lake.snapshot_lines, DAY)
    print(f"Wrote 35 made-up AI replies from 2 workspaces to {root}. One of the workspaces doesn't share its data.")


if __name__ == "__main__":
    main()
