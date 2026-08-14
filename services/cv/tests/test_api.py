"""HTTP-level tests: the full round trip a user makes.

Upload -> poll -> inspect -> correct -> re-solve -> download IFC.

Run against a temporary data directory so the tests never touch a real one.
"""

from __future__ import annotations

import time

import cv2
import pytest

from plan2ifc.eval import synth


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("api-data")

    # Point the service at a throwaway directory *before* importing the app,
    # since the store and worker pool are built at import time.
    import os

    os.environ["P2I_DATA_DIR"] = str(data_dir)
    os.environ["P2I_DATABASE_URL"] = f"sqlite:///{data_dir}/test.db"

    from fastapi.testclient import TestClient

    import plan2ifc.config as config
    config.service_settings.data_dir = data_dir
    config.service_settings.database_url = f"sqlite:///{data_dir}/test.db"

    from plan2ifc.api.app import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def plan_bytes(tmp_path_factory):
    directory = tmp_path_factory.mktemp("api-plan")
    image, _ = synth.render_plan("1bhk", dimension_units="metric_m")
    path = directory / "plan.png"
    cv2.imwrite(str(path), image)
    return path.read_bytes()


def _wait(client, job_id: str, timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        payload = client.get(f"/api/jobs/{job_id}").json()
        if payload["status"] in ("done", "error"):
            return payload
        time.sleep(0.4)
    raise AssertionError("job did not finish in time")


def test_health_reports_capabilities(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert "ocr" in body["capabilities"]
    assert body["limits"]["max_upload_mb"] > 0


def test_rejects_unsupported_upload(client):
    response = client.post(
        "/api/jobs", files={"file": ("notes.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 400
    assert "Unsupported" in response.json()["detail"]


def test_rejects_empty_upload(client):
    response = client.post("/api/jobs", files={"file": ("plan.png", b"", "image/png")})
    assert response.status_code == 400


def test_full_round_trip(client, plan_bytes):
    created = client.post(
        "/api/jobs", files={"file": ("plan.png", plan_bytes, "image/png")}
    )
    assert created.status_code == 202
    job_id = created.json()["id"]

    job = _wait(client, job_id)
    assert job["status"] == "done", job.get("error")

    result = job["result"]
    assert result["ok"]
    assert result["model"]["spaces"]
    assert result["validation"]["status"] in ("pass", "warn")
    assert result["debug_images"]

    # The source image and every debug render are served back for the review UI.
    assert client.get(f"/api/jobs/{job_id}/source").status_code == 200
    for name in result["debug_images"]:
        assert client.get(f"/api/jobs/{job_id}/debug/{name}").status_code == 200

    # The IFC downloads and looks like a STEP physical file.
    ifc = client.get(f"/api/jobs/{job_id}/ifc")
    assert ifc.status_code == 200
    assert ifc.content.startswith(b"ISO-10303-21;")
    assert b"IFCWALLSTANDARDCASE" in ifc.content.upper()

    # Applying a correction re-solves and bumps the revision.
    space_id = result["model"]["spaces"][0]["id"]
    before_revision = job["revision"]
    review = client.post(
        f"/api/jobs/{job_id}/review",
        json={
            "scale_mm_per_px": 9.0,
            "spaces": {space_id: {"name": "Corrected Room"}},
            "walls": {},
            "new_walls": [],
            "openings": {},
        },
    )
    assert review.status_code == 202
    assert review.json()["edits"] >= 2

    resolved = _wait(client, job_id)
    assert resolved["status"] == "done"
    assert resolved["revision"] > before_revision
    assert resolved["result"]["model"]["scale"]["mm_per_px"] == pytest.approx(9.0)
    names = [s["name"] for s in resolved["result"]["model"]["spaces"]]
    assert "Corrected Room" in names

    # And the correction survives in the stored patch, so a re-run keeps it.
    assert resolved["patch"]["scale_mm_per_px"] == pytest.approx(9.0)


def test_debug_path_traversal_is_blocked(client, plan_bytes):
    created = client.post(
        "/api/jobs", files={"file": ("plan.png", plan_bytes, "image/png")}
    )
    job_id = created.json()["id"]
    for name in ("../../etc/passwd", "..%2fsecret.png", "nope.txt"):
        response = client.get(f"/api/jobs/{job_id}/debug/{name}")
        assert response.status_code in (400, 404)


def test_unknown_job_returns_404(client):
    assert client.get("/api/jobs/doesnotexist").status_code == 404
    assert client.delete("/api/jobs/doesnotexist").status_code == 404
