#!/usr/bin/env python3
from __future__ import annotations

import traceback
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from huggingface_hub import model_info
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.common import PROJECT_DIR, ensure_dir, load_models


def main() -> None:
    rows = []
    ensure_dir(PROJECT_DIR / "outputs/reports")
    for model in load_models():
        started = datetime.now()
        status = "ok"
        error = ""
        actual_dim = None
        resolved_revision = None
        try:
            requested_revision = str(model["revision"])
            resolved_revision = model_info(
                model["model_id"],
                revision=requested_revision,
            ).sha
            if resolved_revision != requested_revision:
                raise ValueError(
                    f"requested revision {requested_revision} resolved to "
                    f"{resolved_revision}"
                )
            st = SentenceTransformer(
                model["model_id"],
                revision=requested_revision,
                trust_remote_code=bool(
                    model.get("trust_remote_code", False)
                ),
            )
            text = (model.get("document_prefix") or "") + "This is a test sentence."
            emb = st.encode([text], normalize_embeddings=bool(model.get("normalize_embeddings", True)))
            actual_dim = int(emb.shape[1])
            if actual_dim != int(model["expected_dimension"]):
                status = "dimension_mismatch"
                error = f"expected {model['expected_dimension']} got {actual_dim}"
        except Exception:
            status = "failed"
            error = traceback.format_exc()
        rows.append(
            {
                **model,
                "requested_revision": model["revision"],
                "resolved_revision": resolved_revision,
                "status": status,
                "actual_dimension": actual_dim,
                "error": error,
                "started_at": started.isoformat(),
                "finished_at": datetime.now().isoformat(),
            }
        )
        print(f"{model['model_slug']}: {status} {error[:120]}")
    df = pd.DataFrame(rows)
    csv_path = PROJECT_DIR / "outputs/reports/model_download_status.csv"
    md_path = PROJECT_DIR / "outputs/reports/model_download_status.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(
        "# Model Download Status\n\n```csv\n"
        + df[
            [
                "model_slug",
                "model_id",
                "requested_revision",
                "resolved_revision",
                "status",
                "actual_dimension",
                "error",
            ]
        ].to_csv(index=False)
        + "```\n",
        encoding="utf-8",
    )
    print(f"Wrote {csv_path} and {md_path}")
    failed = df[df["status"] != "ok"]
    if not failed.empty:
        failed_models = ", ".join(failed["model_slug"].astype(str))
        raise SystemExit(
            f"Model validation failed for {len(failed)} model(s): {failed_models}"
        )


if __name__ == "__main__":
    main()
