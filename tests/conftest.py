"""A tiny made-up corpus for the unit tests: placeholder words only, no real or realistic records.

Two visits (IDs 1 and 2) from two persons, with every kind of source the document builder handles, plus the two
excluded tables holding a marker word that must never reach the text.
"""
import csv

import pytest


def write(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def toy_data(tmp_path):
    t, tr = tmp_path / "Tables", tmp_path / "Transcripts"
    t.mkdir()
    tr.mkdir()
    write(t / "visit_occurrence.csv",
          ["id", "person_id", "provider_id", "visit_start_date", "visit_source_value", "tier_id"],
          [[1, 10, 100, "2024-03-01", "alpha clinic", "2"], [2, 20, 100, "2024-06-15", "beta clinic", ""]])
    write(t / "person.csv", ["id", "year_of_birth", "gender_source_value", "gender_concept_id"],
          [[10, "1950", "gx", "9001"], [20, "1960", "gy", "9002"]])
    write(t / "provider.csv", ["id", "year_of_birth", "gender_source_value"], [[100, "1970", "gz"]])
    write(t / "concept.csv", ["concept_id", "concept_name"],
          [["9001", "conceptone"], ["9002", "concepttwo"], ["7001", "official zork name"]])
    write(t / "note.csv",
          ["id", "person_id", "provider_id", "visit_occurrence_id", "note_date", "note_text", "note_type",
           "note_status"],
          [[1, 10, 100, 1, "2024-03-01", "other words &amp; more", "Letter", "signed"],
           [2, 10, 100, 1, "2024-03-02", "progress words here", "Progress Notes", "signed"],
           [3, 20, 100, 2, "2024-06-15", "plain words for two", "Progress Notes", "final"]])
    write(t / "condition_occurrence.csv",
          ["id", "visit_occurrence_id", "is_primary_dx", "condition_source_value", "condition_concept_id",
           "concept_code"],
          [[5, 1, "Y", "zork thing", "7001", "Z99.1"]])
    write(t / "patient_survey.csv", ["visit_occurrence_id", "visit_related_4", "open_ended_1"],
          [[1, "3", "free answer words"]])
    write(t / "labs.csv",
          ["id", "person_id", "ordering_date_shifted", "procedure_id", "procedure_name", "comp_result_name",
           "ord_value", "person_display_id"],
          [[1, 10, "2023-03-02", 1, "labx", "compa", "old", "D1"],     # 365 days before visit 1: in
           [2, 10, "2023-03-01", 1, "labx", "compb", "tooold", "D1"],  # 366 days before: out
           [3, 10, "2024-03-31", 1, "laby", "compa", "late", "D1"],    # 30 days after: in
           [4, 10, "2024-04-01", 1, "laby", "compb", "toolate", "D1"],  # 31 days after: out
           [5, 10, "2024-02-01", 1, "labx", "compa", "newer", "D1"],   # same test as row 1, later: kept
           [6, 10, "", 1, "labz", "compa", "nodate", "D1"],            # no date: out
           [7, 20, "2024-06-01T10:00:00Z", 1, "labx", "compa", "two", "D2"]])
    write(t / "audit_logs.csv", ["id", "visit_occurrence_id", "action"], [[1, 1, "forbiddenmarker"]])
    write(t / "observation.csv", ["id", "visit_occurrence_id", "path"], [[1, 1, "forbiddenmarker"]])
    head = ["Timestamp", "Speaker", "Transcript", "Affect", "Proficiency"]
    write(tr / "1.csv", head, [["00:00:05", "S1", "second line", "", ""], ["00:00:01", "S2", "first line", "A", "P"]])
    write(tr / "2.csv", head, [["00:00:01", "S1", "only line", "B", "Q"]])
    return t, tr
