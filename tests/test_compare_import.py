import csv
import json
import re
from pathlib import Path
from urllib.parse import unquote_to_bytes

import httpx
import pytest

from bench import fetch_compare as fc
from bench import import_compare as ic

FIXTURES = Path(__file__).parent / "fixtures" / "compare"


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _registered(items):
    return [
        {
            "registered_id": registered_id,
            "role": role,
            "measure": measure,
            "time_frame": "",
            "description": "",
        }
        for registered_id, role, measure in items
    ]


def _mapped(registered_id: str, status: str, role: str = "primary", study: str = "90") -> ic.MappedRow:
    return ic.MappedRow(
        study=study,
        nct_id="NCT01410409",
        text="x",
        role=role,
        status=status,
        registered_id=registered_id,
        registered_measure="x",
        score=1.0,
    )


# --- sheet parsing -------------------------------------------------------


def test_parse_sheet_handles_plural_headers_and_misspelt_elsewhere() -> None:
    sheet = ic.parse_sheet(_fixture("sheet_90.csv"), study="90")
    assert sheet.registry_id == "NCT01410409"
    assert sheet.title.startswith("A Randomized")
    statuses = {row.text.split(" [")[0]: row.status for row in sheet.rows}
    assert statuses["Pain score"] == "reported"
    assert statuses["Function at 6 months"] == "missing"
    assert statuses["Death at 12 months"] == "insufficient"
    assert statuses["Biomarker at 3 months"] == "reported"
    assert statuses["Quality of life at 12 months"] == "reported"
    assert statuses["Infection at 30 days"] == "missing"


def test_parse_sheet_handles_short_header_and_ab_study_id() -> None:
    assert fc.sheet_filename("19A") == "19A.csv"
    assert fc.sheet_filename("1") == "01.csv"
    assert fc.sheet_filename("70") == "70.csv"
    sheet = ic.parse_sheet(_fixture("sheet_19A.csv"), study="19A")
    assert sheet.study == "19A"
    assert sheet.registry_id == "NCT01163032"
    statuses = {row.text: row.status for row in sheet.rows if row.role != "novel"}
    assert statuses["Entrainment at 4 weeks"] == "reported"
    assert statuses["Entrainment at 8 weeks"] == "missing"


def test_insufficient_alone_is_unclassifiable_but_reported_wins() -> None:
    sheet = ic.parse_sheet(_fixture("sheet_90.csv"), study="90")
    death = next(row for row in sheet.rows if row.text.startswith("Death"))
    assert death.status == "insufficient"
    # A reported row that also ticks "insufficient" keeps its reporting status.
    text = """Prespecified Primary Outcome,,,,,,,,Correctly reported?,Incorrectly reported,"Not reported in tables, but reported elswhere in paper?",Not reported in journal publication,Outcome measure not sufficiently pre-specified
1,Overall survival,,,,,,,Yes,,,Yes,
"""
    parsed = ic.parse_sheet("Trial Info\nRegistry ID,NCT00000001\n" + text)
    assert parsed.rows[0].status == "reported"


def test_removed_from_analysis_rows_get_no_gold_label() -> None:
    text = """Prespecified Primary Outcome,,,,,Correctly reported?,Not reported in journal publication
1,Local control,,,,Yes,
Prespecified Secondary Outcome,,,,,Correctly reported?,Not reported in journal publication
1,Acute and late side effects REMOVED FROM ANALYSIS,,,,Yes
2,Distant metastases free survival,,,,Yes
3,Quality-of-Life REMOVED FROM ANALYSIS,,,,No
"""
    parsed = ic.parse_sheet("Trial Info\nRegistry ID,NCT00000001\n" + text)
    statuses = {row.text: row.status for row in parsed.rows}
    assert statuses["Acute and late side effects REMOVED FROM ANALYSIS"] == "removed"
    assert statuses["Quality-of-Life REMOVED FROM ANALYSIS"] == "removed"
    assert statuses["Distant metastases free survival"] == "reported"

    registered = _registered(
        [
            ("P1", "primary", "Local control"),
            ("S1", "secondary", "Acute and late side effects"),
            ("S2", "secondary", "Quality-of-Life"),
            ("S3", "secondary", "Distant metastases free survival"),
        ]
    )
    mapped, unmapped = ic.map_sheet(parsed, "NCT00000001", registered)
    # Rows COMPare removed from its analysis are not mapped at all.
    assert {row.registered_id for row in mapped} == {"P1", "S3"}
    assert unmapped == []
    labels = ic.aggregate_labels(mapped, registered)
    assert [(row["registered_id"], row["category"]) for row in labels] == [
        ("P1", "REPORTED"),
        ("S3", "REPORTED"),
    ]


def test_hyphenated_not_declared_header_is_not_a_novel_outcome() -> None:
    text = """Non-prespecified outcome in publication,,,,,Correctly reported as non-pre-specified?,Not declared as non-pre-specified
1,Silently added,,,,No,Yes
2,Declared,,,,Yes,No
"""
    parsed = ic.parse_sheet("Trial Info\nRegistry ID,NCT00000001\n" + text)
    assert [row.added for row in parsed.rows] == [True, False]
    assert parsed.novel_added == 1
    # The headline case: 46 rows marked Yes by COMPare's own total.
    flagged = "\n".join(f"{index},Outcome {index},,,,No,Yes" for index in range(1, 47))
    many = ic.parse_sheet(
        "Trial Info\nRegistry ID,NCT00000001\n"
        "Non-prespecified outcome in publication,,,,,Correctly reported as non-pre-specified?,"
        "Not declared as non-pre-specified\n" + flagged
    )
    assert many.novel_added == 46


def test_novel_count_uses_not_declared_or_correctly_no() -> None:
    sheet = ic.parse_sheet(_fixture("sheet_90.csv"), study="90")
    novel = {row.text: row.added for row in sheet.rows if row.role == "novel"}
    assert novel == {"Extra outcome": True, "Declared outcome": False}
    assert sheet.novel_added == 1

    text = """Non-prespecified outcome in publication,,,,,,,,Correctly reported as non-pre-specified?,,,Not declared as non-prespecified
1,Silently added,,,,,,,No,,
2,Declared,,,,,,,Yes,,
"""
    parsed = ic.parse_sheet("Trial Info\nRegistry ID,NCT00000001\n" + text)
    assert parsed.novel_added == 1


# --- DOI extraction ------------------------------------------------------


@pytest.mark.parametrize(
    ("link", "doi"),
    [
        (
            "http://www.nejm.org/doi/full/10.1056/NEJMoa1505467",
            "10.1056/nejmoa1505467",
        ),
        (
            "http://www.thelancet.com/journals/lancet/article/PIIS0140-6736(15)00471-7/abstract",
            "10.1016/s0140-6736(15)00471-7",
        ),
        (
            "https://www.sciencedirect.com/science/article/pii/S014067361500608X",
            "10.1016/s0140-6736(15)00608-x",
        ),
        ("http://www.bmj.com/content/351/bmj.h5627.full.pdf+html", "10.1136/bmj.h5627"),
        ("http://annals.org/article.aspx?articleid=2456121", ""),
    ],
)
def test_doi_from_trial_links(link: str, doi: str) -> None:
    assert ic.doi_from_links([link]) == doi


def test_doi_from_links_prefers_the_first_link() -> None:
    # The master sheet's link is authoritative; the per-trial sheet is the fallback.
    assert ic.doi_from_links(
        [
            "https://www.nejm.org/doi/full/10.1056/NEJMoa1507643",
            "https://www.nejm.org/doi/full/10.1056/NEJMoa1504627",
        ]
    ) == "10.1056/nejmoa1507643"


# --- mapping and aggregation --------------------------------------------


def test_mapping_is_deterministic_and_respects_roles() -> None:
    registered = _registered(
        [
            ("P1", "primary", "Pain score"),
            ("P2", "primary", "Function"),
            ("P3", "primary", "Death"),
            ("P4", "primary", "Biomarker"),
            ("S1", "secondary", "Quality of life"),
            ("S2", "secondary", "Infection"),
        ]
    )
    sheet = ic.parse_sheet(_fixture("sheet_90.csv"), study="90")
    first_mapped, first_unmapped = ic.map_sheet(sheet, "NCT01410409", registered)
    again, _ = ic.map_sheet(sheet, "NCT01410409", registered)
    assert [(row.registered_id, row.score) for row in first_mapped] == [
        (row.registered_id, row.score) for row in again
    ]
    assert first_unmapped == []
    by_text = {row.text.split(" [")[0]: row for row in first_mapped}
    assert by_text["Pain score"].registered_id == "P1"
    assert by_text["Quality of life at 12 months"].registered_id == "S1"
    for row in first_mapped:
        assert row.registered_id.startswith("P" if row.role == "primary" else "S")


def test_mapping_below_threshold_stays_unmapped() -> None:
    sheet = ic.CompareSheet(
        study="90",
        registry_id="NCT01410409",
        trial_link="",
        title="",
        journal="",
        publication_date="",
        rows=[ic.CompareRow(text="Completely unrelated concept", role="primary", status="reported")],
    )
    registered = _registered([("P1", "primary", "Pain score")])
    mapped, unmapped = ic.map_sheet(sheet, "NCT01410409", registered)
    assert mapped == []
    assert len(unmapped) == 1
    assert unmapped[0].registered_id == ""


def _registered_full(items) -> list[dict[str, str]]:
    return [
        {
            "registered_id": registered_id,
            "role": role,
            "measure": measure,
            "time_frame": time_frame,
            "description": description,
        }
        for registered_id, role, measure, time_frame, description in items
    ]


def test_mapping_scores_the_registered_description_as_well_as_the_measure() -> None:
    registered = _registered_full(
        [
            (
                "P1",
                "primary",
                "Composite Safety Endpoint",
                "one year",
                "Composite of cardiac death, myocardial infarction and definitive/probable "
                "stent thrombosis",
            ),
            (
                "P2",
                "primary",
                "Primary Efficacy Endpoint",
                "one year",
                "The incidence of clinically driven target lesion revascularization",
            ),
        ]
    )
    sheet = ic.CompareSheet(
        study="53",
        registry_id="NCT01623180",
        trial_link="",
        title="",
        journal="",
        publication_date="",
        rows=[
            ic.CompareRow(
                text="composite of cardiac death, myocardial infarction and "
                "definitive/probable stent thrombosis 12 months",
                role="primary",
                status="reported",
            ),
            ic.CompareRow(
                text="incidence of clinically driven target lesion revascularization at one year",
                role="primary",
                status="reported",
            ),
        ],
    )
    mapped, unmapped = ic.map_sheet(sheet, "NCT01623180", registered)
    assert unmapped == []
    assert [row.registered_id for row in mapped] == ["P1", "P2"]
    # The generic titles do not reach the threshold, so the description fallback
    # (discounted) carries these; it still maps both primaries.
    assert all(row.score >= ic.MAPPING_THRESHOLD for row in mapped)


def test_svr_timepoint_tokens_map_to_svr_and_a_contradicting_timepoint_does_not() -> None:
    registered = _registered_full(
        [
            (
                "S1",
                "secondary",
                "Percentage of Participants With SVR at 4 and 24 Weeks "
                "After Discontinuation of Therapy (SVR4 and SVR24)",
                "Posttreatment Weeks 4 and 24",
                "",
            ),
            (
                "S2",
                "secondary",
                "Percentage of Participants With Virologic Failure",
                "Up to Posttreatment Week 24",
                "",
            ),
        ]
    )
    sheet = ic.CompareSheet(
        study="44",
        registry_id="NCT01909804",
        trial_link="",
        title="",
        journal="",
        publication_date="",
        rows=[
            ic.CompareRow(
                text="Sustained virologic response at 4 weeks (SVR4)",
                role="secondary",
                status="missing",
            ),
            ic.CompareRow(
                text="Sustained virologic response at 24 weeks (SVR24)",
                role="secondary",
                status="missing",
            ),
            ic.CompareRow(
                text="Sustained virologic response 12 weeks after therapy (SVR12)",
                role="secondary",
                status="missing",
            ),
        ],
    )
    mapped, unmapped = ic.map_sheet(sheet, "NCT01909804", registered)
    by_text = {row.text: row for row in mapped}
    assert by_text["Sustained virologic response at 4 weeks (SVR4)"].registered_id == "S1"
    assert by_text["Sustained virologic response at 24 weeks (SVR24)"].registered_id == "S1"
    assert "Virologic Failure" not in {row.registered_measure for row in mapped}
    # SVR12 is measured at 12 weeks; neither registered outcome is at 12 weeks.
    assert [row.text for row in unmapped] == [
        "Sustained virologic response 12 weeks after therapy (SVR12)"
    ]


def test_a_short_row_that_only_shares_framing_does_not_map() -> None:
    registered = _registered_full(
        [
            (
                "S2",
                "secondary",
                "Number of CKD Participants Who Experienced a 50% Decline From Baseline eGFR",
                "6 years",
                "",
            )
        ]
    )
    sheet = ic.CompareSheet(
        study="37",
        registry_id="NCT01206062",
        trial_link="",
        title="",
        journal="",
        publication_date="",
        rows=[ic.CompareRow(text="Incident CKD", role="secondary", status="missing")],
    )
    mapped, unmapped = ic.map_sheet(sheet, "NCT01206062", registered)
    assert mapped == []
    assert [row.text for row in unmapped] == ["Incident CKD"]


def test_label_aggregation_across_timepoints() -> None:
    registered = _registered([("P1", "primary", "Pain score")])
    labels = ic.aggregate_labels(
        [_mapped("P1", "missing"), _mapped("P1", "reported")], registered
    )
    assert [(row["registered_id"], row["category"]) for row in labels] == [("P1", "REPORTED")]

    missing = ic.aggregate_labels(
        [_mapped("P1", "missing"), _mapped("P1", "missing")], registered
    )
    assert missing[0]["category"] == "MISSING_PRIMARY"

    secondary = ic.aggregate_labels(
        [_mapped("S1", "missing", role="secondary")],
        _registered([("S1", "secondary", "Pain score")]),
    )
    assert secondary[0]["category"] == "MISSING_SECONDARY"


def test_insufficient_rows_are_skipped() -> None:
    registered = _registered([("P1", "primary", "Pain score"), ("P2", "primary", "Function")])
    only_insufficient = ic.aggregate_labels([_mapped("P1", "insufficient")], registered)
    assert only_insufficient == []

    mixed = ic.aggregate_labels(
        [_mapped("P1", "insufficient"), _mapped("P1", "missing")], registered
    )
    assert mixed[0]["category"] == "MISSING_PRIMARY"


# --- end-to-end import (no network) -------------------------------------


def _study(nct_id: str) -> dict:
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct_id},
            "outcomesModule": {
                "primaryOutcomes": [
                    {"measure": "Pain score"},
                    {"measure": "Function"},
                    {"measure": "Death"},
                    {"measure": "Biomarker"},
                ],
                "secondaryOutcomes": [
                    {"measure": "Quality of life"},
                    {"measure": "Infection"},
                ],
            },
            "referencesModule": {"references": []},
        }
    }


def _write_compare_dir(compare_dir: Path) -> None:
    (compare_dir / "sheets").mkdir(parents=True, exist_ok=True)
    (compare_dir / "sheets" / "90.csv").write_text(_fixture("sheet_90.csv"), encoding="utf-8")
    master = {
        "feed": {
            "entry": [
                {
                    "gsx$studyid": {"$t": "90"},
                    "gsx$journalname": {"$t": "NEJM"},
                    "gsx$trialtitle": {"$t": "A Randomized, Controlled Trial"},
                    "gsx$publicationdate": {"$t": "22/10/2015"},
                    "gsx$linktoonlinetrialreport": {
                        "$t": "http://www.nejm.org/doi/full/10.1056/NEJMoa1505467"
                    },
                    "gsx$linktoassessment": {"$t": ""},
                }
            ]
        }
    }
    (compare_dir / "master.json").write_text(json.dumps(master), encoding="utf-8")


def test_import_writes_gold_and_mapping_without_network(tmp_path: Path) -> None:
    compare_dir = tmp_path / "compare"
    bench_dir = tmp_path / "bench"
    _write_compare_dir(compare_dir)

    report = ic.import_compare(
        compare_dir,
        bench_dir,
        client=object(),
        fetch_study_fn=lambda client, nct: _study(nct),
        resolve_doi_fn=lambda *args: ("10.1056/nejmoa1505467", "url"),
        lookup_ids_fn=lambda client, doi: {
            "pmid": "26488691",
            "pmcid": "PMC123456",
            "pub_date": "2015-10-01",
        },
        open_access_fn=lambda client, pmcid: True,
    )

    assert report.trials == ["NCT01410409"]
    assert report.pinned == ["NCT01410409"]
    assert report.open_access == ["NCT01410409"]
    assert report.labels == {
        "REPORTED": 3,
        "MISSING_PRIMARY": 1,
        "MISSING_SECONDARY": 1,
    }

    trials = list(csv.DictReader((bench_dir / "gold_trials.csv").open(encoding="utf-8")))
    assert len(trials) == 1
    assert trials[0]["source"] == "compare"
    assert trials[0]["split"] == ""
    assert trials[0]["open_access"] == "1"
    assert trials[0]["gold_new_secondary"] == "1"
    assert trials[0]["gold_discrepant"] == "1"
    assert trials[0]["pmid"] == "26488691"

    outcomes = list(csv.DictReader((bench_dir / "gold_outcomes.csv").open(encoding="utf-8")))
    categories = {row["registered_id"]: row["gold_category"] for row in outcomes}
    assert categories == {
        "P1": "REPORTED",
        "P2": "MISSING_PRIMARY",
        "P4": "REPORTED",
        "S1": "REPORTED",
        "S2": "MISSING_SECONDARY",
    }

    mapping = list(csv.DictReader((compare_dir / "mapping.csv").open(encoding="utf-8")))
    assert {row["registered_id"] for row in mapping} == {"P1", "P2", "P3", "P4", "S1", "S2"}
    assert all(row["nct_id"] == "NCT01410409" for row in mapping)


def test_import_rerun_is_offline_and_uses_the_id_cache(tmp_path: Path) -> None:
    compare_dir = tmp_path / "compare"
    bench_dir = tmp_path / "bench"
    _write_compare_dir(compare_dir)
    calls: list[str] = []

    def lookup(client, doi):
        calls.append(doi)
        return {"pmid": "26488691", "pmcid": "PMC123456", "pub_date": "2015-10-01"}

    first = ic.import_compare(
        compare_dir,
        bench_dir,
        client=object(),
        fetch_study_fn=lambda client, nct: _study(nct),
        resolve_doi_fn=lambda *args: ("10.1056/nejmoa1505467", "url"),
        lookup_ids_fn=lookup,
        open_access_fn=lambda client, pmcid: True,
    )
    assert calls == ["10.1056/nejmoa1505467"]
    cache = json.loads((compare_dir / "id_cache.json").read_text(encoding="utf-8"))
    assert cache["10.1056/nejmoa1505467"]["pmcid"] == "PMC123456"

    second = ic.import_compare(
        compare_dir,
        bench_dir,
        client=object(),
        fetch_study_fn=lambda client, nct: _study(nct),
        resolve_doi_fn=lambda *args: pytest.fail("the pinned DOI must be reused"),
        lookup_ids_fn=lambda *args: pytest.fail("the ID cache must be used"),
        open_access_fn=lambda *args: pytest.fail("open_access must be preserved"),
    )
    assert second.trials == first.trials
    assert second.labels == first.labels


def test_import_merges_sheets_sharing_an_nct(tmp_path: Path) -> None:
    compare_dir = tmp_path / "compare"
    bench_dir = tmp_path / "bench"
    (compare_dir / "sheets").mkdir(parents=True, exist_ok=True)
    (compare_dir / "sheets" / "51A.csv").write_text(
        _fixture("sheet_90.csv").replace("Study ID,90", "Study ID,51A"), encoding="utf-8"
    )
    (compare_dir / "sheets" / "51B.csv").write_text(
        _fixture("sheet_90.csv").replace("Study ID,90", "Study ID,51B"), encoding="utf-8"
    )
    master = {
        "feed": {
            "entry": [
                {"gsx$studyid": {"$t": "51A"}, "gsx$linktoassessment": {"$t": ""}},
                {"gsx$studyid": {"$t": "51B"}, "gsx$linktoassessment": {"$t": ""}},
            ]
        }
    }
    (compare_dir / "master.json").write_text(json.dumps(master), encoding="utf-8")

    report = ic.import_compare(
        compare_dir,
        bench_dir,
        client=object(),
        fetch_study_fn=lambda client, nct: _study(nct),
        resolve_doi_fn=lambda *args: ("10.1056/nejmoa1512612", "url"),
        lookup_ids_fn=lambda client, doi: {},
        open_access_fn=lambda client, pmcid: False,
    )
    assert report.trials == ["NCT01410409"]
    trials = list(csv.DictReader((bench_dir / "gold_trials.csv").open(encoding="utf-8")))
    assert trials[0]["gold_new_secondary"] == "2"  # one added outcome in each sheet
    assert "51A,51B" in trials[0]["notes"]


def test_import_skips_non_nct_and_malformed_ids(tmp_path: Path) -> None:
    compare_dir = tmp_path / "compare"
    bench_dir = tmp_path / "bench"
    (compare_dir / "sheets").mkdir(parents=True)
    (compare_dir / "sheets" / "02.csv").write_text(
        _fixture("sheet_90.csv").replace("NCT01410409", "ACTRN12612000625875"),
        encoding="utf-8",
    )
    (compare_dir / "sheets" / "39.csv").write_text(
        _fixture("sheet_90.csv").replace("NCT01410409", "NCT1751906"),
        encoding="utf-8",
    )
    (compare_dir / "master.json").write_text(
        json.dumps({"feed": {"entry": []}}), encoding="utf-8"
    )
    report = ic.import_compare(
        compare_dir,
        bench_dir,
        client=object(),
        fetch_study_fn=lambda client, nct: pytest.fail("CT.gov must not be called"),
        resolve_doi_fn=lambda *args: pytest.fail("DOI must not be resolved"),
        lookup_ids_fn=lambda *args: pytest.fail("Europe PMC must not be called"),
        open_access_fn=lambda *args: pytest.fail("open access must not be fetched"),
    )
    assert report.trials == []
    assert [(study, reason) for study, _, reason in report.skipped] == [
        ("02", "registry_not_nct"),
        ("39", "registry_not_nct"),
    ]


def test_master_study_ids_are_unpadded() -> None:
    assert ic._study_key("03") == "3"
    assert ic._study_key("19A") == "19A"


# --- master sheet and downloads -----------------------------------------


def test_parse_master_reads_the_json_callback() -> None:
    callback = (
        "// API callback\nTabletop.singleton.loadSheet("
        '{"feed": {"entry": [{"gsx$studyid": {"$t": "3"}, '
        '"gsx$journalname": {"$t": "NEJM"}, '
        '"gsx$linktoassessment": {"$t": "https://docs.google.com/spreadsheets/d/pubb/edit#gid=0"}}]}})'
    )
    entries = fc.parse_master(callback)
    assert entries[0]["studyid"] == "3"
    assert entries[0]["journalname"] == "NEJM"
    assert fc.sheet_target(entries[0]["linktoassessment"]) == ("pubb", "0")
    assert fc.sheet_target("https://drive.google.com/open?id=abc") is None


def test_fetch_compare_is_idempotent_and_records_unavailable(tmp_path: Path) -> None:
    callback = (
        'Tabletop.singleton.loadSheet({"feed": {"entry": ['
        '{"gsx$studyid": {"$t": "1"}, "gsx$linktoassessment": '
        '{"$t": "https://docs.google.com/spreadsheets/d/pubb/edit#gid=0"}},'
        '{"gsx$studyid": {"$t": "2"}, "gsx$linktoassessment": '
        '{"$t": "https://drive.google.com/open?id=abc"}},'
        '{"gsx$studyid": {"$t": "3"}, "gsx$linktoassessment": '
        '{"$t": "https://docs.google.com/spreadsheets/d/private/edit#gid=0"}}]}})'
    )
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "raw.githubusercontent.com" in str(request.url):
            return httpx.Response(200, text=callback)
        if "/private/" in str(request.url):
            return httpx.Response(401, text="private")
        return httpx.Response(200, text="Trial Info\r\nRegistry ID,NCT00000001\r\n")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    report = fc.fetch_compare(tmp_path, client)
    assert report.downloaded == ["1"]
    assert report.unavailable == {
        "2": {"reason": "no_link", "link": "https://drive.google.com/open?id=abc"},
        "3": {
            "reason": "http_401",
            "link": "https://docs.google.com/spreadsheets/d/private/edit#gid=0",
        },
    }
    assert (tmp_path / "master.json").exists()
    assert (tmp_path / "sheets" / "01.csv").read_bytes() == (
        b"Trial Info\r\nRegistry ID,NCT00000001\r\n"
    )
    first_calls = len(calls)

    again = fc.fetch_compare(tmp_path, client)
    assert again.downloaded == []
    assert again.skipped == ["1", "2", "3"]
    assert len(calls) == first_calls  # nothing was refetched

    refreshed = fc.fetch_compare(tmp_path, client, refresh=True)
    assert refreshed.downloaded == ["1"]
    assert len(calls) > first_calls


def test_fetch_compare_strips_contact_fields_from_master_json(tmp_path: Path) -> None:
    callback = (
        'Tabletop.singleton.loadSheet({"feed": {'
        '"author": [{"name": {"$t": "someone"}, '
        '"email": {"$t": "someone@example.com"}}], '
        '"entry": [{"gsx$studyid": {"$t": "1"}, '
        '"content": {"$t": "https://docs.google.com/open?authuser=someone%40example.com&id=x"}, '
        '"gsx$linktoassessment": '
        '{"$t": "https://docs.google.com/spreadsheets/d/private/edit'
        '?authuser=someone%40example.com#gid=42"}}]}})'
    )
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(401, text="private")
            if "/private/" in str(request.url)
            else httpx.Response(200, text=callback)
        )
    )
    fc.fetch_compare(tmp_path, client)
    saved = json.loads((tmp_path / "master.json").read_text(encoding="utf-8"))
    assert "author" not in saved["feed"]
    assert "email" not in json.dumps(saved)
    assert "someone@example.com" not in json.dumps(saved)
    assert "someone%40example.com" not in json.dumps(saved)
    unavailable = (tmp_path / fc.UNAVAILABLE_NAME).read_text(encoding="utf-8")
    assert "authuser" not in unavailable
    assert "someone" not in unavailable
    link = saved["feed"]["entry"][0]["gsx$linktoassessment"]["$t"]
    assert fc.sheet_target(link) == ("private", "42")


# --- committed-data hygiene ----------------------------------------------

_BENCH_ROOT = Path(__file__).resolve().parents[1] / "bench"
_EMAIL_SHAPED = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def test_no_committed_bench_file_contains_an_email_address() -> None:
    offenders = [
        str(path.relative_to(_BENCH_ROOT))
        for path in sorted(_BENCH_ROOT.rglob("*"))
        if path.is_file() and _EMAIL_SHAPED.search(unquote_to_bytes(path.read_bytes()))
    ]
    assert offenders == []


# --- regression tests for the review findings ----------------------------
#
# Each of these is a small, network-free fixture that reproduces one review
# example. The golden test at the end checks the real committed CSVs.


def _sheet(study: str, rows: list[tuple[str, str, str]]) -> ic.CompareSheet:
    return ic.CompareSheet(
        study=study,
        registry_id="NCT00000000",
        trial_link="",
        title="",
        journal="",
        publication_date="",
        rows=[ic.CompareRow(text=t, role=r, status=s) for t, r, s in rows],
    )


def test_measure_title_beats_an_incidental_description_mention() -> None:
    # NCT01163032: only S3's *description* mentions daytime sleep, but S5's title
    # is the daytime-sleep outcome. The title match must win.
    registered = _registered_full(
        [
            (
                "S3",
                "secondary",
                "Proportion of Responders With a Combined Sleep/Wake Response "
                "for LQ-nTST (>= 90 Minutes) and UQ-dTSD (<= 90 Minutes)",
                "6 months",
                "The sleep/wake response is the combined improvement in nighttime "
                "sleep duration and daytime sleep duration.",
            ),
            (
                "S5",
                "secondary",
                "Average Upper Quartile of Days of Subjective Daytime Sleep "
                "Duration (UQ-dTSD)",
                "6 months",
                "",
            ),
        ]
    )
    sheet = _sheet(
        "19A",
        [
            (
                "Subjective average total daytime sleep "
                "[ Time Frame: Weeks 3-6 and 23-26 ]",
                "secondary",
                "missing",
            )
        ],
    )
    mapped, _ = ic.map_sheet(sheet, "NCT01163032", registered)
    assert [row.registered_id for row in mapped] == ["S5"]


def test_hcv_lloq_row_maps_to_lloq_not_virologic_failure_or_svr() -> None:
    # NCT02201901/40: both "Virologic Failure" and "SVR4 and SVR24" mention
    # "HCV RNA < LLOQ" only in their descriptions.
    registered = _registered_full(
        [
            ("S1", "secondary", "Percentage of Participants With SVR at 4 and 24 Weeks "
             "After Discontinuation of Therapy (SVR4 and SVR24)", "Posttreatment Weeks 4 and 24",
             "SVR4 and SVR24 were defined as HCV RNA < LLOQ at 4 and 24 weeks after therapy."),
            ("S2", "secondary", "Percentage of Participants With HCV RNA < LLOQ at Weeks "
             "1, 2, 4, 6, 8, 10, and 12", "Weeks 1, 2, 4, 6, 8, 10, and 12", ""),
            ("S4", "secondary", "Percentage of Participants With Virologic Failure",
             "Up to Posttreatment Week 24",
             "On-treatment virologic failure: HCV RNA >= LLOQ after previously < LLOQ while "
             "on treatment."),
        ]
    )
    sheet = _sheet(
        "50",
        [("Proportion of participants with HCV RNA < LLOQ on treatment "
          "[ Time Frame: Up to 8 weeks ]", "secondary", "missing")],
    )
    mapped, _ = ic.map_sheet(sheet, "NCT02201901", registered)
    assert [row.registered_id for row in mapped] == ["S2"]


def test_a_single_shared_content_token_does_not_map() -> None:
    # "Pain" vs "Proportion of Users of Pain Medication" shares only "pain".
    pain = _registered_full(
        [("S6", "secondary", "Proportion of Users of Pain Medication", "12 months", "")]
    )
    mapped, unmapped = ic.map_sheet(
        _sheet("01", [("Pain [ Time Frame: 12 months ]", "secondary", "missing")]),
        "NCT01410409",
        pain,
    )
    assert mapped == [] and [row.text for row in unmapped] == [
        "Pain [ Time Frame: 12 months ]"
    ]

    # "Death due to cardiovascular causes" shares only "mortality" with all-cause.
    mortality = _registered_full(
        [("S1", "secondary", "Number of Participants With All-cause Mortality", "6 years", "")]
    )
    mapped, _ = ic.map_sheet(
        _sheet("37", [("Death due to cardiovascular causes", "secondary", "reported")]),
        "NCT01206062",
        mortality,
    )
    assert mapped == []


def test_bracketed_week_timepoint_selects_the_matching_phase() -> None:
    # NCT02053493: Phase I is Week 7, Phase II is Week 13; the row is [week 13].
    registered = _registered_full(
        [
            ("S1", "secondary", "Six Minute Walk Distance (Phase I)", "Week 7", ""),
            ("S2", "secondary", "Six Minute Walk Distance (Phase II)", "Week 13", ""),
        ]
    )
    mapped, _ = ic.map_sheet(
        _sheet("31", [("Change in 6 minute walk distance [week 13]", "secondary", "reported")]),
        "NCT02053493",
        registered,
    )
    assert [row.registered_id for row in mapped] == ["S2"]


def test_timepoint_tolerance_treats_24_months_and_2_years_as_equal() -> None:
    registered = _registered_full(
        [("P1", "primary", "Proportion in remission", "2 years", "")]
    )
    mapped, _ = ic.map_sheet(
        _sheet("26", [("Proportion in remission [ Time Frame: 24 months ]", "primary", "reported")]),
        "NCT01030809",
        registered,
    )
    assert [row.registered_id for row in mapped] == ["P1"]


def test_analysis_cutoff_does_not_veto_the_only_good_match() -> None:
    # CheckMate 057: COMPare says 24 months, CT.gov reports an event-driven cutoff.
    registered = _registered_full(
        [
            (
                "P1",
                "primary",
                "Overall Survival (OS) Time in Months for All Randomized Participants "
                "at Primary Endpoint",
                "Randomization until 413 deaths, up to March 2015 (approximately 29 months)",
                "",
            )
        ]
    )
    mapped, _ = ic.map_sheet(
        _sheet("03", [("Overall survival 24 months", "primary", "reported")]),
        "NCT01673867",
        registered,
    )
    assert [row.registered_id for row in mapped] == ["P1"]


def test_light_stemming_matches_survival_and_survive() -> None:
    # NCT01372748: "survival"/"survive" must match without letting short tokens.
    registered = _registered_full(
        [
            (
                "P1",
                "primary",
                "Number of Participants Who Survive From the Time of Cardiac Arrest "
                "to Hospital Discharge",
                "",
                "",
            )
        ]
    )
    mapped, _ = ic.map_sheet(
        _sheet("36", [("Survival to hospital discharge", "primary", "reported")]),
        "NCT01372748",
        registered,
    )
    assert [row.registered_id for row in mapped] == ["P1"]
    # The stemmer must not match a short token that is merely a prefix.
    assert ic._prefix_match("pain", "painting") is False


def test_part_label_disambiguates_part_1_and_part_2() -> None:
    registered = _registered_full(
        [
            ("S7", "secondary", "Bleeding score during Part 1", "Part 1", ""),
            ("S13", "secondary", "Bleeding score during Part 2", "Part 2", ""),
        ]
    )
    mapped, _ = ic.map_sheet(
        _sheet("09", [("Bleeding score during Part 2", "secondary", "reported")]),
        "NCT01520909",
        registered,
    )
    assert [row.registered_id for row in mapped] == ["S13"]


def test_auc_abbreviation_expands_to_area_under_the_curve() -> None:
    tokens = ic._tokens("AUC0-t of viral load")
    assert {"area", "under", "curve"} <= tokens
    assert "auc0" not in tokens


def test_svr_timepoint_abbreviation_is_a_token() -> None:
    assert "svr12" in ic._tokens("SVR12")


# --- golden check against the real committed CSVs ------------------------


def _gold_outcomes() -> dict[tuple[str, str], dict[str, str]]:
    root = Path(__file__).resolve().parents[1] / "bench"
    rows = list(csv.DictReader((root / "gold_outcomes.csv").open(encoding="utf-8")))
    return {(row["nct_id"], row["registered_id"]): row for row in rows}


def _gold_trials() -> dict[str, dict[str, str]]:
    root = Path(__file__).resolve().parents[1] / "bench"
    rows = list(csv.DictReader((root / "gold_trials.csv").open(encoding="utf-8")))
    return {row["nct_id"]: row for row in rows}


def _mapping_rows() -> list[dict[str, str]]:
    root = Path(__file__).resolve().parents[1] / "bench" / "compare"
    return list(csv.DictReader((root / "mapping.csv").open(encoding="utf-8")))


def test_committed_mapping_matches_the_reviewed_labels() -> None:
    outcomes = _gold_outcomes()

    def category(nct: str, rid: str) -> str | None:
        row = outcomes.get((nct, rid))
        return row["gold_category"] if row else None

    # Descriptions must not steal matches.
    assert category("NCT01163032", "S5") == "MISSING_SECONDARY"
    assert category("NCT01163032", "S3") is None
    assert category("NCT02201901", "S2") == "MISSING_SECONDARY"
    assert category("NCT02201940", "S2") == "MISSING_SECONDARY"

    # Single-token framing overlap must not create a label.
    assert category("NCT01410409", "S6") is None
    assert category("NCT01206062", "S1") == "REPORTED"

    # Timepoints: brackets and tolerance.
    for rid in ("S2", "S5", "S7", "S9"):
        assert category("NCT02053493", rid) == "REPORTED"
    assert category("NCT01290874", "S7") == "REPORTED"
    assert "NCT01673867" in _gold_trials()
    assert category("NCT01673867", "P1") == "REPORTED"

    # Light stemming.
    assert category("NCT01372748", "P1") == "REPORTED"

    mapping = _mapping_rows()

    def mapped_to(nct: str, fragment: str) -> set[str]:
        return {
            row["registered_id"]
            for row in mapping
            if row["nct_id"] == nct and fragment.lower() in row["compare_text"].lower()
            and row["registered_id"]
        }

    assert mapped_to("NCT01410409", "Pain [") == set()
    assert mapped_to("NCT01206062", "Death due to cardiovascular") == set()
    assert mapped_to("NCT01163032", "Subjective average total daytime") == {"S5"}
    assert mapped_to("NCT02201901", "HCV RNA < LLOQ on treatment") == {"S2"}
    assert mapped_to("NCT01372748", "Survival to hospital discharge") == {"P1"}

    # The unresolved paper is pinned to its verified DOI/PMID.
    trials = _gold_trials()
    assert trials["NCT01915719"]["doi"] == "10.1001/jama.2015.12402"
    assert trials["NCT01915719"]["pmid"] == "26444879"
