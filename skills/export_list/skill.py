"""Skill that exports the Candidate list or the Original list as a CSV file.

The file is written to the session ``outputs`` folder and its path is returned
under the ``output_files`` key so the agent can attach it to the chat answer.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from core.formatter import ResponseFormatter
from core.logger import get_logger
from core.session import SessionPaths
from core.state import LITERATURE_ACCESSIONS_KEY, SessionState
from skills.base import Skill

logger = get_logger(__name__)

# Key of the tool result that the agent scans to attach files to the answer.
OUTPUT_FILES_KEY = "output_files"


class ExportListSkill(Skill):
    """Write the full Candidate or Original list to a CSV file."""

    name = "export_list"
    description = (
        "Export a list of the session as a CSV file that the user can download. "
        "which='candidate' (default) whenever the user asks for the accessions, the list, the "
        "final/current/filtered list; which='original' ONLY when the user explicitly asks for "
        "the original/initial list; which='literature' when the user asks for the accessions "
        "found in papers/publications by literature_search (full list, in Genesys or not; "
        "works without a loaded list)."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "which": {
                "type": "string",
                "enum": ["candidate", "original", "literature"],
                "description": (
                    "List to export: 'candidate' (working list), 'original', or 'literature' "
                    "(every accession code found by the last literature discovery)."
                ),
            }
        },
        "required": [],
    }

    def __init__(self) -> None:
        """Create the skill with its own formatter (only the export methods are used)."""
        self._formatter = ResponseFormatter()

    def run(
        self,
        state: SessionState,
        paths: SessionPaths,
        which: str = "candidate",
        **_: Any,
    ) -> dict[str, Any]:
        """Export the requested list.

        Args:
            state: Session state holding the lists.
            paths: Session folders; the CSV goes to ``paths.outputs``.
            which: ``"candidate"``, ``"original"`` or ``"literature"``.
            **_: Extra arguments sent by the model are ignored.

        Returns:
            Tool result with the CSV path in ``output_files``.
        """
        # The Candidate list is what the user receives unless the Original one is asked explicitly.
        target = (which or "candidate").strip().lower() or "candidate"

        # The literature list does not depend on a loaded list.
        if target == "literature":
            return self._export_literature(state, paths)

        # Nothing can be exported before a list is loaded.
        if not state.has_data:
            return self.error(
                "No accession list is loaded in this session yet. Ask the user to upload a "
                "file or to request accessions from Genesys first."
            )

        try:
            # Choose the list and let the formatter write the timestamped CSV.
            if target == "candidate":
                csv_path = self._formatter.export_candidate_list(state, paths)
                rows = state.candidate_count
            elif target == "original":
                csv_path = self._formatter.export_original_list(state, paths)
                rows = state.original_count
            else:
                return self.error(f"Unknown list '{which}'. Use 'candidate', 'original' or 'literature'.")
        except ValueError as exc:
            return self.error(str(exc))

        description = f"Exported the {target} list ({rows} accessions) to '{csv_path.name}'"
        state.log_activity(self.name, description)

        return self.ok(
            f"{description}. The file is attached to the answer for download.",
            list=target,
            rows=rows,
            file_name=csv_path.name,
            **{OUTPUT_FILES_KEY: [str(csv_path)]},
        )

    def _export_literature(self, state: SessionState, paths: SessionPaths) -> dict[str, Any]:
        """Write every accession code found by the last literature discovery."""
        found = state.extras.get(LITERATURE_ACCESSIONS_KEY) or {}
        rows = found.get("rows") or []

        if not rows:
            return self.error(
                "No accessions from a literature search are available in this session. "
                "Run literature_search with action='discover' first."
            )

        paths.outputs.mkdir(parents=True, exist_ok=True)
        csv_path = paths.outputs / f"literature_accessions_list_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

        in_genesys = sum(1 for row in rows if row.get("in_genesys"))
        description = (
            f"Exported the {len(rows)} accession codes found in the literature "
            f"('{found.get('query', '')}', {in_genesys} in Genesys) to '{csv_path.name}'"
        )
        state.log_activity(self.name, description)

        return self.ok(
            f"{description}. The file is attached to the answer for download.",
            list="literature",
            rows=len(rows),
            in_genesys=in_genesys,
            file_name=csv_path.name,
            **{OUTPUT_FILES_KEY: [str(csv_path)]},
        )
