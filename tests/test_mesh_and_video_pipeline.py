"""Real mesh, video, EGL and heterogeneous scene integration regressions."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import trimesh
from PIL import Image
from trimesh.visual.color import ColorVisuals

from real2sim_layered.agent import execute_factorized_scene
from real2sim_layered.schemas import (
    CameraDepthBundle,
    ConstitutiveKind,
    ContinuumPartSpec,
    EntitySpec,
    FactorizedSceneIR,
    InstanceTrackBundle,
    KeyframePose,
    LiftedAssetBundle,
    LiftedAssetRecord,
    MechanicsConstraintKind,
    MechanicsConstraintSpec,
    MvoikCase,
    PartSpec,
    PhysicalRegime,
    PhysicsDiagnostics,
    PipelineProfile,
    ReasonerProfile,
    VlmConfig,
)
from real2sim_layered.sim.backends import MuJoCoBackend
from real2sim_layered.sim.registry import BackendRegistry
from real2sim_layered.tools import (
    AlphaConnectedComponentTracker,
    HeuristicFactorizedReasoner,
    Hunyuan3DLifter,
    OpenAICompatVlmClient,
    PassthroughPartDecomposer,
    geometry,
    vlm,
)
from real2sim_layered.tools.geometry import decompose_and_export_mesh


def _photo() -> np.ndarray:
    crop = np.zeros((48, 64, 4), dtype=np.uint8)
    crop[8:40, 10:54] = (250, 0, 250, 255)
    crop[10:38, 12:52] = (45, 150, 70, 255)
    crop[10:38, 32:52] = (170, 75, 30, 255)
    return crop


@pytest.fixture(scope="module")
def mesh_asset(tmp_path_factory: pytest.TempPathFactory) -> LiftedAssetRecord:
    mesh = trimesh.creation.annulus(r_min=0.45, r_max=1, height=0.4, sections=12)
    assert mesh.is_watertight
    assert not mesh.is_convex
    mesh.invert()
    return decompose_and_export_mesh(
        mesh,
        (0.25, 0.25, 0.12),
        tmp_path_factory.mktemp("meshes"),
        "ring",
        source_rgba_crop=_photo(),
    )


def test_real_nonconvex_mesh_exports_uv_photo_hulls_and_cache(
    mesh_asset: LiftedAssetRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert mesh_asset.mesh_path is not None
    assert mesh_asset.texture_path is not None
    assert "\nvt " in mesh_asset.mesh_path.read_text()
    mesh = trimesh.load_mesh(mesh_asset.mesh_path, process=False)
    assert mesh.volume > 0
    np.testing.assert_allclose(mesh.bounds.mean(axis=0), 0, atol=1e-8)
    assert 2 <= len(mesh_asset.collision_mesh_paths) <= 6
    for path in mesh_asset.collision_mesh_paths:
        hull = trimesh.load_mesh(path)
        assert hull.is_watertight
        assert hull.is_convex
        assert hull.volume > 0
    with Image.open(mesh_asset.texture_path) as image:
        texture = np.array(image)
    assert texture.shape == (48, 64, 3)
    np.testing.assert_array_equal(texture[0, 0], texture[9, 11])
    assert not np.any(np.all(texture == [250, 0, 250], axis=-1))
    metadata = mesh_asset.mesh_path.parent / "ring_meta.json"
    original = metadata.stat().st_mtime_ns

    def unexpected_decomposition(*_args: Any) -> Any:
        raise AssertionError("cache hit must bypass decomposition")

    monkeypatch.setattr(geometry, "_collision_hulls", unexpected_decomposition)
    raw = trimesh.creation.annulus(r_min=0.45, r_max=1, height=0.4, sections=12)
    raw.invert()
    cached = decompose_and_export_mesh(
        raw, (0.25, 0.25, 0.12), metadata.parent, "ring", source_rgba_crop=_photo()
    )
    assert cached == mesh_asset
    assert metadata.stat().st_mtime_ns == original


def test_axis_alignment_and_spherical_vertex_texture(tmp_path: Path) -> None:
    raw = trimesh.creation.box(extents=(1, 2, 3))
    raw.visual = ColorVisuals(
        raw, vertex_colors=np.tile([90, 120, 180, 255], (len(raw.vertices), 1))
    )
    record = decompose_and_export_mesh(
        raw, (0.3, 0.3, 0.3), tmp_path, "colored", align_yup_to_zup=True
    )
    np.testing.assert_allclose(record.size_m, (0.1, 0.3, 0.2))
    assert record.texture_path is not None
    with Image.open(record.texture_path) as image:
        np.testing.assert_array_equal(np.array(image)[0, 0], [90, 120, 180])


def _case(tmp_path: Path, count: int = 8) -> MvoikCase:
    paths = []
    for index in range(count):
        rgba = np.zeros((80, 100, 4), dtype=np.uint8)
        rgba[15:40, 10 + index : 35 + index] = (200, 50, 30, 255)
        if index != 2:
            rgba[50:65, 70 - index : 85 - index] = (20, 180, 90, 255)
        path = tmp_path / f"{index:04}.png"
        Image.fromarray(rgba).save(path)
        paths.append(path)
    return MvoikCase(
        case_id="secret_bag_detach",
        regime=PhysicalRegime.RIGID,
        input_dir=tmp_path,
        eval_gt_dir=tmp_path,
        input_frames=paths,
        eval_views={},
        num_frames=count,
        width=100,
        height=80,
    )


def test_tracker_extracts_isolated_full_resolution_crops_and_tracks_visibility(
    tmp_path: Path,
) -> None:
    case = _case(tmp_path)
    crops = tmp_path / "crops"
    tracks = AlphaConnectedComponentTracker(target_size=(50, 40), crop_out_dir=crops).track(
        case, cutoff_frame=4
    )
    assert tracks.instance_ids == ["entity_0", "entity_1"]
    assert tracks.frame_indices == [0, 1, 2, 3]
    np.testing.assert_allclose(tracks.centroids_px_by_instance["entity_0"][0], [22, 27])
    np.testing.assert_allclose(tracks.centroids_px_by_instance["entity_0"][-1], [25, 27])
    assert tracks.visibility_by_instance["entity_1"] == [1, 1, 0, 1]
    assert tracks.area_ratio_by_instance["entity_1"] == [1, 1, 0, 1]
    for entity_id, path in tracks.cropped_rgba_paths.items():
        assert path.name == f"{entity_id}_crop.png"
        with Image.open(path) as image:
            rgba = np.array(image)
        assert not rgba[0].any()
        assert not rgba[-1].any()
        foreground = rgba[rgba[..., 3] > 0]
        assert len(np.unique(foreground, axis=0)) == 1
    without_crops = AlphaConnectedComponentTracker(max_instances=1).track(case)
    assert without_crops.instance_ids == ["entity_0"]
    assert not without_crops.cropped_rgba_paths
    np.testing.assert_allclose(without_crops.centroids_px_by_instance["entity_0"][0], [22, 27])
    assert tracks.detected_split_frame is None


def _scene(part: PartSpec) -> FactorizedSceneIR:
    return FactorizedSceneIR(
        case_token="mesh_render",
        num_frames=10,
        entities=[
            EntitySpec(
                entity_id="object",
                label="object",
                parts=[part],
                keyframes=[KeyframePose(frame_idx=0, position=(0, 0, 0.3))],
            )
        ],
    )


def _mesh_part(record: LiftedAssetRecord) -> PartSpec:
    return PartSpec(
        part_id="ring",
        label="ring",
        mesh_path=record.mesh_path,
        texture_path=record.texture_path,
        collision_mesh_paths=record.collision_mesh_paths,
        size_m=record.size_m,
        rgba=record.mean_rgba,
        mass_kg=0.6,
    )


def test_textured_collision_lowering_preserves_mass(mesh_asset: LiftedAssetRecord) -> None:
    session = MuJoCoBackend().compile(_scene(_mesh_part(mesh_asset)))
    tree = ET.fromstring(session.mjcf_xml)
    visual = tree.find(".//geom[@name='ring_vis']")
    assert visual is not None
    assert visual.get("contype") == "0"
    assert visual.get("conaffinity") == "0"
    assert visual.get("material") == "ring_mat"
    assert session.model.body_mass[session.model.body("ring").id] == pytest.approx(0.6)
    assert session.model.ntex == 1
    assert session.model.nmesh == len(mesh_asset.collision_mesh_paths) + 1
    session.step(20)
    assert np.isfinite(session.data.qpos).all()


def test_visual_convex_envelope_does_not_block_collision_clearance(
    mesh_asset: LiftedAssetRecord,
) -> None:
    ir = _scene(_mesh_part(mesh_asset))
    ir.entities.append(
        EntitySpec(
            entity_id="inside",
            label="inside",
            parts=[PartSpec(part_id="probe", label="probe", size_m=(0.01, 0.01, 0.01))],
            keyframes=[KeyframePose(frame_idx=0, position=(0, 0, 0.3))],
        )
    )
    session = MuJoCoBackend().compile(ir)
    assert session.pair_signed_distance("ring", "probe") > 0.01
    assert session.data.ncon == 0


def test_textured_visual_mesh_without_separate_hulls(mesh_asset: LiftedAssetRecord) -> None:
    part = _mesh_part(mesh_asset).model_copy(update={"collision_mesh_paths": []})
    session = MuJoCoBackend().compile(_scene(part))
    assert session.model.nmesh == 1
    assert session.model.ntex == 1
    assert session.model.body_mass[session.model.body("ring").id] == pytest.approx(part.mass_kg)


def test_real_egl_foreground_alpha_and_segmentation_layout(
    mesh_asset: LiftedAssetRecord, tmp_path: Path
) -> None:
    scene_path = tmp_path / "scene.json"
    scene_path.write_text(_scene(_mesh_part(mesh_asset)).model_dump_json())
    program = """
import sys
from pathlib import Path
import mujoco
import numpy as np
from real2sim_layered.schemas import FactorizedSceneIR, CameraSpec
from real2sim_layered.sim.backends import MuJoCoBackend
session = MuJoCoBackend().compile(FactorizedSceneIR.model_validate_json(Path(sys.argv[1]).read_text()))
camera = CameraSpec(name='front', position=(0, -0.8, 0.6), target=(0, 0, 0.3), width=128, height=96)
checkpoint = session.snapshot()
image = session.render_views([camera], [0])['front'][0]
alpha = image[..., 3]
assert alpha.min() == 0 and alpha.max() == 1
assert 0.01 < alpha.mean() < 0.5
assert image[..., :3][alpha == 1].std() > 0.02
np.testing.assert_array_equal(session.data.qpos, checkpoint.state['qpos'])
with mujoco.Renderer(session.model, height=96, width=128) as renderer:
    options = mujoco.MjvOption()
    options.geomgroup[5] = 1
    renderer.update_scene(session.data, scene_option=options)
    renderer.disable_segmentation_rendering()
    assert renderer.render().shape == (96, 128, 3)
    renderer.enable_segmentation_rendering()
    segmentation = renderer.render()
    assert segmentation.shape == (96, 128, 2)
    floor_id = session.model.geom('__floor').id
    floor_pixels = segmentation[..., 0] == floor_id
    assert floor_pixels.any()
    assert np.all(segmentation[..., 1][floor_pixels] == mujoco.mjtObj.mjOBJ_GEOM)
    renderer.disable_segmentation_rendering()
    assert renderer.render().shape == (96, 128, 3)
print('MuJoCo', mujoco.__version__, 'EGL segmentation = (objid, objtype), alpha foreground', float(alpha.mean()))
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(scene_path)],
        env={**os.environ, "MUJOCO_GL": "egl"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _bag_scene() -> FactorizedSceneIR:
    shell = PartSpec(part_id="shell", label="shell", size_m=(0.12, 0.12, 0.12), mass_kg=0.5)
    strap = PartSpec(
        part_id="strap",
        label="strap",
        constitutive=ConstitutiveKind.FLEXIBLE_1D_2D,
        local_offset_m=(0.12, 0, 0.08),
        mass_kg=0.02,
        continuum=ContinuumPartSpec(dim=1, grid_counts=(7, 1, 1), radius_m=0.004),
    )
    return FactorizedSceneIR(
        case_token="bag_detach",
        num_frames=12,
        entities=[
            EntitySpec(
                entity_id="carrier",
                label="carrier",
                is_kinematic_carrier=True,
                parts=[PartSpec(part_id="carrier", label="carrier")],
                keyframes=[KeyframePose(frame_idx=0, position=(-0.2, 0, 1))],
            ),
            EntitySpec(
                entity_id="bag",
                label="bag",
                parts=[shell, strap],
                keyframes=[KeyframePose(frame_idx=0, position=(0, 0, 1))],
            ),
        ],
        constraints=[
            MechanicsConstraintSpec(
                constraint_id="couple",
                kind=MechanicsConstraintKind.BILATERAL_COUPLING,
                part_a="carrier",
                part_b="shell",
                release_frame=3,
            ),
            MechanicsConstraintSpec(
                constraint_id="attach",
                kind=MechanicsConstraintKind.BOUNDARY_ATTACHMENT,
                part_a="shell",
                part_b="strap",
                persistent=True,
            ),
        ],
    )


@pytest.mark.parametrize("heterogeneous", [False, True])
def test_execute_factorized_scene_real_backend_with_matched_replay(heterogeneous: bool) -> None:
    ir = _bag_scene() if heterogeneous else _scene(PartSpec(part_id="rigid", label="rigid"))
    registry = BackendRegistry()
    registry.register(MuJoCoBackend())
    profile = PipelineProfile(
        profile_name="real_mesh",
        mask_tracker="alpha_cc",
        asset_lifter="procedural_proxy",
        part_decomposer="passthrough",
        reasoner=ReasonerProfile(plugin_id="heuristic_factorized", max_refinement_rounds=0),
        physics_backend="mujoco",
        visual_renderer="mujoco_egl",
    )
    result = execute_factorized_scene(ir, profile, registry, num_steps=20)
    assert result.backend_id == "mujoco"
    assert result.diagnostics is not None
    assert result.diagnostics.stable
    assert not result.diagnostics.warning_flags
    assert set(result.committed_modes) == {entity.entity_id for entity in ir.entities}
    assert len(result.verdicts) == len(ir.entities)
    if heterogeneous:
        replay = ir.model_copy(deep=True)
        for entity in replay.entities:
            entity.is_kinematic_carrier = True
        session = MuJoCoBackend().compile(replay)
        assert session.model.nflex == 0
        assert session.model.nmocap == 3


class _ChatRecorder:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.payload))]
        )


def test_multiframe_vlm_prefix_and_asset_preservation(
    mesh_asset: LiftedAssetRecord, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path)
    tracks = AlphaConnectedComponentTracker().track(case, cutoff_frame=7)
    assets = LiftedAssetBundle(
        lifter_id="test",
        assets={"entity_0": mesh_asset.model_copy(update={"entity_id": "entity_0"})},
    )
    parts = PassthroughPartDecomposer().decompose(assets)
    ir = HeuristicFactorizedReasoner().propose(case, tracks, parts)
    part = ir.entities[0].parts[0]
    assert part.texture_path == mesh_asset.texture_path
    assert part.collision_mesh_paths == mesh_asset.collision_mesh_paths
    payload = ir.model_copy(deep=True)
    for entity in payload.entities:
        for item in entity.parts:
            item.mesh_path = None
            item.texture_path = None
            item.collision_mesh_paths = []
    recorder = _ChatRecorder(
        '<think>{"not": "the answer"}</think>\n```json\n' + payload.model_dump_json() + "\n```"
    )
    client = OpenAICompatVlmClient(VlmConfig(), client=recorder)
    encoded_paths: list[Path] = []
    encode = vlm._encode_image_data_url

    def record_image(path: Path, **kwargs: Any) -> str:
        encoded_paths.append(path)
        return encode(path, **kwargs)

    monkeypatch.setattr(vlm, "_encode_image_data_url", record_image)
    proposed = client.propose_ir(
        case,
        tracks=tracks,
        parts=parts,
        depth=CameraDepthBundle(estimator_id="test"),
        cutoff_frame=7,
    )
    assert proposed.entities[0].parts[0].mesh_path == mesh_asset.mesh_path
    assert encoded_paths == [case.input_frames[index] for index in (0, 1, 2, 4, 5, 6)]
    prompt = json.dumps(recorder.calls[0]["messages"])
    assert case.case_id not in prompt
    images = [
        item for item in recorder.calls[0]["messages"][1]["content"] if item["type"] == "image_url"
    ]
    assert len(images) == 6
    for item in images:
        url = item["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
            assert image.format == "PNG"
    revised = client.refine_ir(
        proposed, PhysicsDiagnostics(backend_id="mujoco", num_steps=1, stable=True), round_idx=1
    )
    assert revised.entities[0].parts[0].texture_path == mesh_asset.texture_path
    assert revised.entities[0].parts[0].collision_mesh_paths == mesh_asset.collision_mesh_paths


def test_hunyuan_requires_depth_and_checkout(tmp_path: Path) -> None:
    case = _case(tmp_path)
    tracks = InstanceTrackBundle(cutoff_frame=1)
    with pytest.raises(ValueError, match="CameraDepthBundle"):
        Hunyuan3DLifter().lift(case, tracks)
    with pytest.raises(RuntimeError, match="checkout"):
        Hunyuan3DLifter(repo_dir=tmp_path / "absent").lift(
            case, tracks, CameraDepthBundle(estimator_id="test")
        )


def test_hunyuan_adapter_isolates_fallback_crops_and_reuses_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path, count=2)
    tracks = AlphaConnectedComponentTracker().track(case)
    captured: list[np.ndarray] = []

    def pipeline(**kwargs: Any) -> list[trimesh.Trimesh]:
        captured.append(np.array(kwargs["image"]))
        assert kwargs["octree_resolution"] == 160
        assert kwargs["num_inference_steps"] == 5
        return [trimesh.creation.box(extents=(1, 2, 1))]

    lifter = Hunyuan3DLifter(repo_dir=tmp_path, out_dir=tmp_path / "assets", device="cpu")
    monkeypatch.setattr(lifter, "_load_pipeline", lambda: pipeline)
    depth = CameraDepthBundle(estimator_id="test", floor_z_m=0.4)
    assets = lifter.lift(case, tracks, depth)
    assert len(captured) == 2
    colors = [crop[crop[..., 3] > 0][0].tolist() for crop in captured]
    assert colors == [[200, 50, 30, 255], [20, 180, 90, 255]]
    left = assets.assets["entity_0"].scene_position
    right = assets.assets["entity_1"].scene_position
    assert left is not None
    assert right is not None
    assert left[0] < right[0]
    assert min(left[2], right[2]) > depth.floor_z_m
    repeated = lifter.lift(case, tracks, depth)
    assert len(captured) == 2
    assert repeated == assets


def test_limited_single_instance_fallback_crop_excludes_other_objects(tmp_path: Path) -> None:
    case = _case(tmp_path, count=2)
    tracks = AlphaConnectedComponentTracker(max_instances=1).track(case)
    crop = geometry._entity_crop(case, tracks, "entity_0")
    np.testing.assert_array_equal(np.unique(crop[crop[..., 3] > 0], axis=0), [[200, 50, 30, 255]])


def test_dino_legacy_attention_and_swiglu_keys_load_strictly() -> None:
    import torch
    from transformers import Dinov2Config, Dinov2Model

    configuration = Dinov2Config(
        hidden_size=24,
        num_hidden_layers=1,
        num_attention_heads=3,
        mlp_ratio=2,
        use_swiglu_ffn=True,
    )
    model = Dinov2Model(configuration)
    canonical = model.state_dict()
    replacements = {
        ".attention.q_proj.": ".attention.attention.query.",
        ".attention.k_proj.": ".attention.attention.key.",
        ".attention.v_proj.": ".attention.attention.value.",
        ".attention.o_proj.": ".attention.output.dense.",
        ".mlp.down_proj.": ".mlp.weights_out.",
    }
    legacy = {}
    for name, value in canonical.items():
        if ".mlp.up_proj." in name:
            continue
        if ".mlp.gate_proj." in name:
            legacy[name.replace(".mlp.gate_proj.", ".mlp.weights_in.")] = torch.cat(
                (value, canonical[name.replace(".mlp.gate_proj.", ".mlp.up_proj.")]), dim=0
            )
            continue
        for current, old in replacements.items():
            name = name.replace(current, old)
        legacy[name] = value
    with geometry._hunyuan_import_shims():
        incompatible = model.load_state_dict(legacy, strict=True)
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, canonical[name])


def test_hunyuan_loader_uses_local_snapshot_turbo_vae_and_flash_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    requests: list[tuple[str, dict[str, Any]]] = []

    class Autoencoder:
        @classmethod
        def from_pretrained(cls, checkpoint: str, **kwargs: Any) -> Autoencoder:
            requests.append((checkpoint, kwargs))
            return cls()

    class Pipeline:
        def __init__(self) -> None:
            self.vae = Autoencoder()
            self.flash_enabled = False

        @classmethod
        def from_pretrained(cls, checkpoint: str, **kwargs: Any) -> Pipeline:
            requests.append((checkpoint, kwargs))
            assert isinstance(sys.modules["pymeshlab"].__dict__["MeshSet"], type)
            return cls()

        def enable_flashvdm(self) -> None:
            self.flash_enabled = True

    def download(model_id: str, **kwargs: Any) -> str:
        assert model_id == "tencent/Hunyuan3D-2mini"
        assert "hunyuan3d-dit-v2-mini-turbo/*.safetensors" in kwargs.get("allow_patterns", [])
        return str(tmp_path / "snapshot")

    importer = geometry.importlib.import_module

    def import_pipeline(name: str, package: str | None = None) -> Any:
        if name == "hy3dgen.shapegen":
            return SimpleNamespace(Hunyuan3DDiTFlowMatchingPipeline=Pipeline)
        return importer(name, package)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(geometry.importlib, "import_module", import_pipeline)
    lifter = Hunyuan3DLifter(repo_dir=tmp_path, device="cpu")
    original_path = sys.path.copy()
    pipeline = lifter._load_pipeline()
    assert pipeline.flash_enabled
    assert lifter._load_pipeline() is pipeline
    assert sys.path == original_path
    assert len(requests) == 2
    assert all(request[0] == str(tmp_path / "snapshot") for request in requests)
    assert requests[0][1]["subfolder"].endswith("mini-turbo")
    assert requests[1][1]["subfolder"].startswith("hunyuan3d-vae-")
    assert all(request[1]["use_safetensors"] for request in requests)


def test_vlm_normalizer_completes_hollow_shell_and_continuum_and_prunes_bad_constraints() -> None:
    from real2sim_layered.schemas import (
        InterfaceKind,
        MechanicsConstraintKind,
        MechanicsConstraintSpec,
    )
    from real2sim_layered.tools.vlm import _normalize_ir_mechanics

    ir = FactorizedSceneIR(
        case_token="clip_0029",
        num_frames=20,
        entities=[
            EntitySpec(
                entity_id="entity_0",
                label="cup",
                parts=[
                    PartSpec(
                        part_id="entity_0_body",
                        label="cup_body",
                        constitutive=ConstitutiveKind.ELASTIC_SOLID,
                        interface=InterfaceKind.HOLLOW_CAVITY,
                        size_m=(0.1, 0.1, 0.12),
                    )
                ],
                keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.1))],
            ),
            EntitySpec(
                entity_id="entity_1",
                label="ball",
                parts=[
                    PartSpec(
                        part_id="entity_1_body",
                        label="ball_body",
                        constitutive=ConstitutiveKind.ELASTIC_SOLID,
                        size_m=(0.08, 0.08, 0.08),
                    )
                ],
                keyframes=[KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.05))],
            ),
        ],
        constraints=[
            MechanicsConstraintSpec(
                constraint_id="bad_missing",
                kind=MechanicsConstraintKind.BILATERAL_COUPLING,
                part_a="entity_0_body",
                part_b="nonexistent_part",
            ),
        ],
    )
    normalized = _normalize_ir_mechanics(ir)
    cup = normalized.entities[0].parts[0]
    ball = normalized.entities[1].parts[0]
    assert cup.constitutive == ConstitutiveKind.RIGID
    assert cup.hollow_shell is not None
    assert cup.hollow_shell.container_part_id == "entity_0_body"
    assert cup.hollow_shell.occupant_entity_id == "entity_1"
    assert ball.mechanical_domain is not None
    assert ball.mechanical_domain.domain_kind.value == "solid"
    assert ball.continuum is None
    assert normalized.constraints == []
    # Normalized IR compiles cleanly in MuJoCo (lowering MechanicalDomainSpec privately) without throwing.
    session = MuJoCoBackend().compile(normalized)
    assert session.model.nbody > 1


def test_vlm_client_retries_once_on_truncated_json() -> None:
    from real2sim_layered.schemas import VlmConfig
    from real2sim_layered.tools.vlm import OpenAICompatVlmClient

    valid_json = _scene(PartSpec(part_id="p0", label="box")).model_dump_json()
    responses = ['{"case_token": "clip_0014", "entities": [', valid_json]
    calls: list[list[dict[str, Any]]] = []

    class _Completions:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs["messages"])
            text = responses[len(calls) - 1]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                usage=SimpleNamespace(total_tokens=100),
            )

    class _Chat:
        completions = _Completions()

    class _FakeClient:
        chat = _Chat()

    vlm = OpenAICompatVlmClient(config=VlmConfig(), client=_FakeClient())
    ir = vlm._call_and_parse([{"type": "text", "text": "test"}], case_token="clip_0014")
    assert len(calls) == 2
    assert ir.case_token == "clip_0014"
    assert ir.reasoner_tokens_used == 200


def test_canonical_cameras_scale_match_input_foreground(tmp_path: Path) -> None:
    from PIL import Image

    from real2sim_layered.cli import _canonical_cameras
    from real2sim_layered.eval import CaseStageArtifacts
    from real2sim_layered.schemas import (
        CameraDepthBundle,
        InstanceTrackBundle,
        LiftedAssetBundle,
        MultiGranularityPartGraph,
        MvoikCase,
        PhysicalRegime,
    )

    frame_path = tmp_path / "00000.png"
    rgba = np.zeros((200, 200, 4), dtype=np.uint8)
    rgba[60:140, 60:140, :] = 255  # 40% height fill
    Image.fromarray(rgba, mode="RGBA").save(frame_path)

    case = MvoikCase(
        case_id="0000_test",
        regime=PhysicalRegime.RIGID,
        input_dir=tmp_path,
        eval_gt_dir=tmp_path,
        input_frames=[frame_path],
        eval_views={},
        num_frames=1,
        width=200,
        height=200,
    )
    ir = _scene(PartSpec(part_id="p0", label="apple", size_m=(0.12, 0.12, 0.12)))
    stages = CaseStageArtifacts(
        tracks=InstanceTrackBundle(cutoff_frame=1, frame_indices=[0], instance_ids=["obj"]),
        depth=CameraDepthBundle(floor_z_m=0.0, estimator_id="test"),
        assets=LiftedAssetBundle(lifter_id="test"),
        part_graph=MultiGranularityPartGraph(decomposer_id="test"),
        ir_initial=ir,
        ir_final=ir,
        revisions=[],
        execution_result={},
    )
    cams = _canonical_cameras(case, stages)
    cam = cams[0]
    dist = float(np.linalg.norm(np.asarray(cam.position) - np.asarray(cam.target)))
    # At 40% height fill and 0.12 m height, distance should be ~0.33 m (not hardcoded 1.15 m)
    assert 0.30 <= dist <= 0.50
    assert cam.target == pytest.approx((0.0, 0.0, 0.3), abs=1e-4)


def test_hollow_shell_with_mesh_renders_textured_visual_and_invisible_walls(
    mesh_asset: LiftedAssetRecord,
) -> None:
    from real2sim_layered.schemas import HollowShellSpec, InterfaceKind

    part = _mesh_part(mesh_asset).model_copy(
        update={
            "interface": InterfaceKind.HOLLOW_CAVITY,
            "hollow_shell": HollowShellSpec(
                container_part_id="ring",
                occupant_entity_id="ring",
                outer_half_extents_m=(0.06, 0.06, 0.06),
                wall_thickness_m=0.008,
                open_face="-z",
            ),
        }
    )
    session = MuJoCoBackend().compile(_scene(part))
    assert session.model.nmesh == 1
    assert session.model.ntex == 1
    vis_id = session.model.geom("ring_vis").id
    assert session.model.geom_group[vis_id] == 1
    assert session.model.geom_contype[vis_id] == 0
    wall_groups = [
        int(session.model.geom_group[gid])
        for gid in range(session.model.ngeom)
        if session.model.geom(gid).name.startswith("ring_wall_")
        or session.model.geom(gid).name.startswith("ring_cap")
        or session.model.geom(gid).name.startswith("ring_top")
        or session.model.geom(gid).name.startswith("ring_bottom")
    ]
    assert wall_groups
    assert all(g == 3 for g in wall_groups)


def test_align_mesh_orientation_to_pointcloud_recovers_long_axis() -> None:
    from real2sim_layered.tools import align_mesh_orientation_to_pointcloud

    # Mesh elongated along Y_w, observed point cloud elongated along X_w (90-deg yaw offset).
    raw = trimesh.creation.box(extents=(0.04, 0.20, 0.04))
    rng = np.random.default_rng(7)
    obs = np.column_stack(
        (
            rng.uniform(-0.10, 0.10, 400),
            rng.uniform(-0.02, 0.0, 400),
            rng.uniform(-0.02, 0.02, 400),
        )
    )
    aligned = align_mesh_orientation_to_pointcloud(raw, obs)
    assert aligned.extents[0] > aligned.extents[1] * 2.5


def test_vlm_grounding_locks_moge2_metric_3d_trajectories() -> None:
    from real2sim_layered.schemas import CameraDepthBundle
    from real2sim_layered.tools.vlm import _preserve_part_geometry

    ir = _scene(PartSpec(part_id="entity_0_body", label="block"))
    ir.entities[0].entity_id = "entity_0"
    ir.entities[0].keyframes = [
        KeyframePose(frame_idx=0, position=(0.25, 0.25, 0.25)),
        KeyframePose(frame_idx=11, position=(-0.25, -0.25, 0.25)),
    ]
    depth = CameraDepthBundle(
        estimator_id="moge2_metric",
        floor_z_m=0.0,
        positions_3d_by_instance={"entity_0": [(0, (0.02, 0.01, 0.22)), (11, (0.02, 0.01, 0.05))]},
    )
    grounded = _preserve_part_geometry(ir, {}, depth=depth)
    kfs = grounded.entities[0].keyframes
    assert len(kfs) == 2
    assert kfs[0].position == pytest.approx((0.02, 0.01, 0.22), abs=1e-4)
    assert kfs[1].position == pytest.approx((0.02, 0.01, 0.05), abs=1e-4)


def test_autonomous_unsupported_drop_activates_l3_autonomous() -> None:
    from real2sim_layered.agent import execute_factorized_scene
    from real2sim_layered.schemas import (
        ActivationMode,
        ForcingKind,
        PipelineProfile,
        ReasonerProfile,
    )
    from real2sim_layered.sim import build_backend_registry
    from real2sim_layered.tools import build_slot_capabilities

    ir = FactorizedSceneIR(
        case_token="drop_test",
        num_frames=20,
        fps=10.0,
        floor_z_m=0.0,
        entities=[
            EntitySpec(
                entity_id="block",
                label="falling_block",
                forcing=ForcingKind.AUTONOMOUS,
                is_kinematic_carrier=False,
                parts=[PartSpec(part_id="block_body", label="body", size_m=(0.08, 0.08, 0.08))],
                keyframes=[
                    KeyframePose(frame_idx=0, position=(0.0, 0.0, 0.25)),
                    KeyframePose(frame_idx=19, position=(0.0, 0.0, 0.05)),
                ],
            )
        ],
    )
    profile = PipelineProfile(
        profile_name="test_l3",
        mask_tracker="alpha_cc",
        depth_camera="canonical_floor",
        asset_lifter="procedural_proxy",
        part_decomposer="passthrough",
        reasoner=ReasonerProfile(plugin_id="heuristic_factorized", max_refinement_rounds=0),
        physics_backend="mujoco",
        visual_renderer="mujoco_egl",
    )
    caps = build_slot_capabilities()
    active = {
        "mask_tracker": caps["alpha_cc"],
        "depth_camera": caps["canonical_floor"],
        "asset_lifter": caps["procedural_proxy"],
        "part_decomposer": caps["passthrough"],
        "reasoner": caps["heuristic_factorized"],
        "visual_renderer": caps["mujoco_egl"],
    }
    result = execute_factorized_scene(
        ir,
        profile,
        build_backend_registry(),
        slot_caps=active,
        num_steps=200,
    )
    assert result.committed_modes["block"] == ActivationMode.L3_AUTONOMOUS
