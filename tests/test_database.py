"""Tests for SQLite database operations and constraints."""

import pytest

from backend.database.db import DesignRepository
from backend.database.models import DesignRecord


def _sample_record(design_id: str = "id-1", status: str = "success", image_path: str = "2026-12-01/a.png") -> DesignRecord:
    return DesignRecord(
        design_id=design_id,
        created_at="2026-12-01T10:00:00+00:00",
        status=status,
        collection="Women",
        garment_type="Anarkali",
        fabric="Silk",
        primary_color="Lavender",
        primary_color_hex="#B57EDC",
        secondary_color="Gold",
        secondary_color_hex="#D4AF37",
        occasion="Wedding",
        fashion_style="Fusion",
        sleeve_design="Full Sleeves",
        neck_design="Round Neck",
        pattern="Embroidery",
        fit_silhouette="Flared",
        presentation_mode="Fashion Editorial Presentation",
        saree_drape_style=None,
        saree_border_detail=None,
        custom_description="Golden motif border",
        generated_prompt="Bespoke lavender silk Anarkali",
        negative_prompt="",
        ai_provider="huggingface",
        model_id="black-forest-labs/FLUX.1-schnell",
        inference_provider="auto",
        width=1024,
        height=1024,
        num_inference_steps=4,
        guidance_scale=None,
        seed_used=42,
        elapsed_seconds=3.5,
        image_path=image_path,
        file_size_bytes=12345,
        dominant_colors=["#B57EDC", "#D4AF37"],
        error_message="",
    )


def test_database_crud_and_filters(tmp_path):
    db_file = tmp_path / "test_stylegen.db"
    repo = DesignRepository(db_file)

    rec1 = _sample_record("d-001", status="success", image_path="2026-12-01/d1.png")
    rec2 = _sample_record("d-002", status="failed", image_path="")
    rec2.garment_type = "Sherwani"
    rec2.collection = "Men"
    rec2.error_message = "Rate limit exceeded"

    repo.insert_design(rec1)
    repo.insert_design(rec2)

    fetched = repo.get_design("d-001")
    assert fetched is not None
    assert fetched.garment_type == "Anarkali"
    assert fetched.dominant_colors == ["#B57EDC", "#D4AF37"]

    success_only = repo.list_designs(status="success")
    assert len(success_only) == 1
    assert success_only[0].design_id == "d-001"

    search_hit = repo.list_designs(search_query="Lavender")
    assert len(search_hit) == 2

    counts = repo.count_by_status()
    assert counts == {"success": 1, "failed": 1}

    deleted = repo.delete_design("d-001")
    assert deleted is not None
    assert repo.get_design("d-001") is None


def test_success_record_requires_image_path(tmp_path):
    repo = DesignRepository(tmp_path / "test_enforce.db")
    bad_rec = _sample_record("d-bad", status="success", image_path="")
    with pytest.raises(ValueError, match="image_path"):
        repo.insert_design(bad_rec)
