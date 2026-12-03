"""Local REDEEM workspace and portable session storage, independent of Qt."""

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
from redeem import CartesianKSpace, ImageGeometry, ImageVolume, NoiseMeasurements, ProcessingResult, ReconstructionStore
from redeem import __version__ as core_version, read_mrd, reconstruct_fft, reconstruct_pics, reconstruct_pocs
from redeem.io.mrd_source import mrd_format
from redeem.resources import configured_resources, configured_store
from redeem.result_paths import ResultPathTooLong

from .viewer_display import COMPONENTS, DOMAINS, SCALES


OBJECTS = ("K-space", "Image")
SUPPORT_POLICY = "auto"
MRD2_SUPPORT_POLICY = "records"
SESSION_INPUTS = {"MRD1": "input.h5", "MRD2": "input.mrd"}
METHODS = {
    "fft": "FFT",
    "pocs": "PF + POCS",
    "cs_bart": "BART PICS · L1-wavelet",
    "pics_bart_tv": "BART PICS · TV",
    "pics_bart_tgv": "BART PICS · TGV",
}
BART_PRIORS = {"cs_bart": "wavelet", "pics_bart_tv": "tv", "pics_bart_tgv": "tgv"}


@dataclass(frozen=True)
class ReconstructionSettings:
    """Settings for one reconstruction method and its execution binding."""

    method: str = "fft"
    max_iterations: int | None = None
    tolerance: float | None = None
    regularization: float | None = None
    binding_id: str | None = None
    binding_sha256: str | None = None

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError("Unknown reconstruction method.")
        if self.method != "fft" and (
            type(self.max_iterations) is not int or self.max_iterations <= 0
        ):
            raise ValueError("Maximum iterations must be a positive integer.")
        if self.method == "pocs":
            if type(self.tolerance) not in (int, float) or not math.isfinite(self.tolerance) or self.tolerance <= 0:
                raise ValueError("POCS tolerance must be finite and positive.")
        elif self.tolerance is not None:
            raise ValueError("Tolerance applies to PF + POCS.")
        if self.method in BART_PRIORS:
            if (type(self.regularization) not in (int, float)
                    or not math.isfinite(self.regularization) or self.regularization < 0):
                raise ValueError("BART regularization must be finite and nonnegative.")
            if not self.binding_id or not self.binding_sha256:
                raise ValueError("Select a configured BART compute binding.")
        elif any(value is not None for value in (self.regularization, self.binding_id, self.binding_sha256)):
            raise ValueError("FFT and PF + POCS run on this computer.")
        if self.method == "fft" and self.max_iterations is not None:
            raise ValueError("FFT has no iteration parameter.")

    @property
    def label(self) -> str:
        return METHODS[self.method]


def bart_bindings():
    """Read eligible saved BART bindings without connecting to a resource."""
    return configured_resources(configured_store().load().catalogue, "bart_cs")


@dataclass(frozen=True, eq=False)
class RetainedEMImage:
    """Pixels and display context of an EM tile from an earlier selection."""

    pixels: np.ndarray
    grid: tuple
    mode: str
    setup_name: str
    outside_fov: np.ndarray | None = None

    def __post_init__(self):
        if (self.pixels.ndim != 3 or not all(self.pixels.shape) or self.pixels.dtype.kind not in "buifc"
                or self.mode not in ("B0", "Gradient", "B0 then gradient")
                or not isinstance(self.setup_name, str)):
            raise ValueError("A retained EM view has invalid image data or metadata.")
        if (self.grid != ("acquisition",) and
                (len(self.grid) != 4 or self.grid[0] != "mrd_image"
                 or not all(isinstance(part, str) for part in self.grid[1:3])
                 or type(self.grid[3]) is not int)):
            raise ValueError("A retained EM view has an invalid slice link group.")
        if (self.outside_fov is not None
                and (self.outside_fov.shape != self.pixels.shape or self.outside_fov.dtype != np.bool_)):
            raise ValueError("A retained EM view has an invalid out-of-FOV mask.")


@dataclass(frozen=True)
class View:
    object_name: str | None = None
    index: int = 0
    linked: bool = True
    domain: str | None = None
    component: str | None = None
    scale: str | None = None
    brightness: int = 0
    contrast: int = 0
    retained: RetainedEMImage | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.retained is not None and (
                not isinstance(self.retained, RetainedEMImage)
                or self.object_name not in ("Corrected", "Field map", "EM input")):
            raise ValueError("Only EM tiles can have retained image data.")
        for value, options in ((self.domain, DOMAINS), (self.component, COMPONENTS), (self.scale, SCALES)):
            if value is not None and (not isinstance(value, str) or value not in options):
                raise ValueError("A saved display mode is invalid.")
        for setting in (self.brightness, self.contrast):
            if type(setting) is not int or not -100 <= setting <= 100:
                raise ValueError("A saved brightness or contrast is outside the supported range.")

    @property
    def native_domain(self):
        return "kspace" if self.object_name == "K-space" else "image"

    @property
    def display_domain(self):
        return self.domain or self.native_domain

    @property
    def display_component(self):
        field_image = self.object_name == "Field map" and self.display_domain == "image"
        return self.component or ("real" if field_image else "magnitude")

    @property
    def display_scale(self):
        return self.scale or ("log" if self.display_domain == "kspace" else "linear")


@dataclass(frozen=True)
class Workspace:
    path: Path
    name: str
    source: CartesianKSpace
    result: ProcessingResult | None = None
    cache_path: Path | None = None
    origin: str | None = None
    processing_core_version: str | None = None
    settings: ReconstructionSettings | None = ReconstructionSettings()
    working_results: tuple[Path, ...] = ()
    portable_noise: NoiseMeasurements | None = None
    acquisition_origin: dict | None = None
    adjacent_path: Path | None = None
    adjacent_error: str | None = None

    @property
    def dataset(self) -> str | None:
        return self.source.metadata.get("source_dataset")


def open_acquisition(path: Path, dataset: str | None = None) -> Workspace:
    """Open one native MRD2 selection or MRD1 acquisition group."""
    path = Path(path)
    file_format = mrd_format(path)
    if file_format == "MRD2":
        source = read_mrd(path, dataset=dataset, support_policy=MRD2_SUPPORT_POLICY)
        return Workspace(path.resolve(), path.name, source)
    if file_format == "MRD1":
        from .image_export import read_portable_mrd2_acquisition

        embedded = read_portable_mrd2_acquisition(path, dataset)
        if embedded is not None:
            source, origin, noise = embedded
            return Workspace(path.resolve(), path.name, source, portable_noise=noise, acquisition_origin=origin)
    return open_mrd1(path, dataset)


def open_mrd1(path: Path, dataset: str | None = None) -> Workspace:
    """Read the selected supported Cartesian ISMRMRD acquisition group with CORE."""
    source = read_mrd(path, dataset=dataset, support_policy=SUPPORT_POLICY)
    if source.metadata["source_format"] != "MRD1":
        raise ValueError("Choose an ISMRMRD acquisition file (.h5 or .hdf5).")
    if source.metadata["support_policy"] == "nonzero_lines" and source.metadata["zero_valued_acquired_readouts"]:
        params = source.metadata["mrd_header"].user_parameters
        if params and any(p.name in ("REDEEM_STIRLLR_source", "REDEEM_MaRGE_source")
                          for p in params.user_parameter_string):
            # Prepare Data writes only acquired lines, including genuine zero lines.
            source = read_mrd(path, dataset=dataset, support_policy="records")
    from .image_export import read_portable_acquisition

    origin, noise = read_portable_acquisition(path, source)
    return Workspace(path.resolve(), path.name, source, portable_noise=noise, acquisition_origin=origin)


def configure(workspace: Workspace, settings: ReconstructionSettings | None) -> Workspace:
    """Select new settings without labelling the old image as their result."""
    if workspace.settings == settings:
        return workspace
    return replace(workspace, settings=settings, result=None, cache_path=None, origin=None,
                   processing_core_version=None, adjacent_path=None, adjacent_error=None)


def _reconstruction_cache(cache: Path) -> Path:
    """Keep CORE's recursive lookup inside the desktop reconstruction cache."""
    cache = cache.resolve()
    root = cache / "re"
    if root.resolve() != root:
        raise ValueError("The reconstruction cache must stay in the desktop workspace.")

    # Earlier desktop versions saved reconstructions beside the DE and
    # normalization folders. Move only identified reconstruction snapshots.
    records = list(cache.glob("*/record.json"))
    for folder in cache.glob("????????????"):
        if folder.is_dir() and all(character in "0123456789abcdef" for character in folder.name):
            records.extend(folder.glob("*/*/record.json"))
    for record in records:
        folder = record.parent
        if folder.resolve() != folder or record.is_symlink():
            continue
        if not ((folder / "image.npy").is_file() and (folder / "measured_mask.npy").is_file()):
            continue
        try:
            request = json.loads(record.read_text(encoding="utf-8")).get("request")
        except (ValueError, AttributeError, FileNotFoundError):
            continue
        if not isinstance(request, dict) or request.get("method") not in tuple(METHODS):
            continue
        destination = root / folder.relative_to(cache)
        if destination.resolve() != destination or destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            folder.rename(destination)
        except (FileNotFoundError, FileExistsError):
            # Another desktop process already moved this snapshot.
            if not destination.is_dir():
                raise
    return root


def _adjacent_reconstruction(workspace, key):
    from .image_export import read_automatic_image

    saved = read_automatic_image(workspace, "RE", key)
    if saved is None:
        return None
    path, record, pixels, _ = saved
    try:
        source = workspace.source
        provenance = dict(record["provenance"])
        recon = dict(provenance["reconstruction"])
        if (pixels.shape != source.data.shape or not np.iscomplexobj(pixels)
                or recon["method"] != workspace.settings.method
                or provenance["desktop_reconstruction_settings"] != asdict(workspace.settings)):
            return None
        for name in ("axes_zyx", "shape_zyx", "wavelet_axes_xyz"):
            if name in recon:
                recon[name] = tuple(recon[name])
        provenance["reconstruction"] = recon
        metadata = dict(source.metadata)
        if recon.get("normalization") is not None:
            metadata["normalization"] = dict(recon["normalization"])
        geometry = record["geometry"]
        if geometry is not None:
            geometry = ImageGeometry(affine_xyz_to_world_mm=geometry["affine"], world_frame=geometry["frame"])
        image = ImageVolume(data=pixels, units=record["units"], representation=record["representation"],
                            geometry=geometry, metadata=metadata)
        result = ProcessingResult(non_denoised=image, measured_mask=source.measured_mask, provenance=provenance)
        return replace(workspace, result=result, cache_path=None, origin="adjacent",
                       processing_core_version=record["core_version"], adjacent_path=path, adjacent_error=None)
    except (KeyError, TypeError, ValueError):
        return None


def _save_adjacent_reconstruction(workspace, key, result):
    from .image_export import write_automatic_image

    image = result.non_denoised
    geometry = image.geometry
    return write_automatic_image(workspace, "RE", key, pixels=image.data, units=image.units, geometry=geometry,
                                 metadata=image.metadata, record={
        "units": image.units, "representation": image.representation,
        "geometry": None if geometry is None else {
            "affine": geometry.affine_xyz_to_world_mm.tolist(), "frame": geometry.world_frame,
        },
        "core_version": core_version, "provenance": dict(result.provenance),
    })


def _stored_reconstruction(workspace, cache, compute, parameters, resource=None, *, save_adjacent=False):
    # A verified result beside the scan can be reopened even with an empty private cache.
    execution = {"registered_resource": resource.provenance()} if resource else {}
    parameters = {"output_units": "brightness", **parameters}
    source, method = workspace.source, workspace.settings.method
    if source.metadata.get("source_format") == "MRD2":
        # The stream and selection bind native trajectory and other header evidence.
        native_digest = (
            workspace.acquisition_origin["sha256"] if workspace.acquisition_origin else source.metadata["source_sha256"]
        )
        execution["mrd2_acquisition"] = {"sha256": native_digest, "dataset": workspace.dataset}
    if save_adjacent:
        identity_store = ReconstructionStore(max_memory_bytes=0)
        key = identity_store.request_key(source, method, parameters=parameters, execution=execution)
        saved = _adjacent_reconstruction(workspace, key)
        if saved is not None:
            return saved

    started = False

    def run():
        nonlocal started
        started = True
        return compute()

    try:
        store = ReconstructionStore(_reconstruction_cache(cache), max_memory_bytes=0)
        result, info = store.get_or_compute(source, method, run, parameters=parameters, execution=execution)
    except (OSError, ResultPathTooLong) as error:
        if not save_adjacent or started:
            raise
        result, info = identity_store.get_or_compute(source, method, run, parameters=parameters, execution=execution)
        info["storage_error"] = str(error)
    if not info["path"] and not save_adjacent:
        raise OSError(info.get("storage_error", "The completed image could not be saved."))
    provenance = {**result.provenance, "desktop_reconstruction_settings": asdict(workspace.settings)}
    if resource:
        provenance["requested_resource"] = resource.provenance()
    result = replace(result, provenance=provenance)
    adjacent, adjacent_error = None, None
    if save_adjacent:
        try:
            adjacent = _save_adjacent_reconstruction(workspace, info["key"], result)
        except (OSError, ValueError) as error:
            adjacent_error = str(error)
        if adjacent is None and not info["path"]:
            errors = filter(None, (adjacent_error, info.get("storage_error")))
            adjacent_error = "\n".join(errors) or "The completed image could not be saved."
    path = Path(info["path"]) if info["path"] else None
    paths = tuple(dict.fromkeys((*workspace.working_results, path))) if path else workspace.working_results
    return replace(workspace, result=result, cache_path=path, origin=info["origin"],
                   processing_core_version=core_version, working_results=paths,
                   adjacent_path=adjacent, adjacent_error=adjacent_error)


def fft(workspace: Workspace, cache: Path, *, save_adjacent=False) -> Workspace:
    """Run the FFT route with the existing cache identity."""
    if workspace.settings is None or workspace.settings.method != "fft":
        raise ValueError("Select FFT in Method & params before running it.")
    return _stored_reconstruction(workspace, cache, lambda: reconstruct_fft(workspace.source), {},
                                  save_adjacent=save_adjacent)


def reconstruct(workspace: Workspace, cache: Path, *, save_adjacent=False) -> Workspace:
    """Dispatch the chosen validated settings to public CORE methods."""
    settings = workspace.settings
    if settings is None:
        raise ValueError("Select a reconstruction method in Method & params.")
    if settings.method == "fft":
        return fft(workspace, cache, save_adjacent=save_adjacent)
    parameters = {"max_iterations": settings.max_iterations}
    if settings.method == "pocs":
        parameters["tolerance"] = settings.tolerance
        return _stored_reconstruction(
            workspace, cache, lambda: reconstruct_pocs(workspace.source, **parameters), parameters,
            save_adjacent=save_adjacent,
        )

    binding = next((candidate for candidate in bart_bindings()
                    if candidate.binding["id"] == settings.binding_id), None)
    if binding is None or binding.provenance()["configuration_sha256"] != settings.binding_sha256:
        raise ValueError("The saved BART binding changed or is unavailable. Select it again in Method & params.")
    parameters.update(prior=BART_PRIORS[settings.method], regularization=settings.regularization)
    return _stored_reconstruction(
        workspace, cache, lambda: reconstruct_pics(workspace.source, runtime=binding.runtime(), **parameters),
        parameters, binding, save_adjacent=save_adjacent,
    )


def discard_result(workspace: Workspace, cache: Path) -> None:
    """Remove this workspace's disposable copies from the private cache only."""
    root = cache.resolve()
    paths = [path.resolve() for path in workspace.working_results]
    if any(path == root or not path.is_relative_to(root) for path in paths):
        raise ValueError("A result is outside the REDEEM desktop cache.")
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _acquisition_identity(source: CartesianKSpace) -> dict:
    def digest(array):
        return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()

    geometry = source.geometry
    return {
        "shape": list(source.data.shape),
        "dtype": str(source.data.dtype),
        "kspace_sha256": digest(source.data),
        "mask_sha256": digest(source.measured_mask),
        "geometry": None if geometry is None else {
            "affine": geometry.affine_xyz_to_world_mm.tolist(),
            "frame": geometry.world_frame,
        },
    }


def _validated_views(rows, workspace: Workspace) -> tuple[View, View]:
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("A desktop session must contain two viewer slots.")
    views = tuple(View(**row) for row in rows)
    for view in views:
        if view.object_name not in (*OBJECTS, None):
            raise ValueError("The session references an unsupported viewer object.")
        if view.object_name == "Image" and workspace.result is None:
            raise ValueError("The session references a missing reconstruction.")
        if type(view.index) is not int or not 0 <= view.index < workspace.source.data.shape[0]:
            raise ValueError("A saved slice index is outside the acquisition.")
    return views


def save_session(folder: Path, workspace: Workspace, views: tuple[View, View], linked: bool) -> None:
    """Publish a new portable folder with checked input and exact complex output."""
    if folder.exists():
        raise FileExistsError("Choose a new session folder name.")
    rows = [{"object_name": view.object_name, "index": view.index} for view in views]
    _validated_views(rows, workspace)
    if type(linked) is not bool:
        raise ValueError("The link setting must be on or off.")
    expected_digest = workspace.source.metadata["source_sha256"]
    source_format = workspace.source.metadata["source_format"]
    input_format = mrd_format(workspace.path)
    if input_format not in SESSION_INPUTS:
        raise ValueError("The acquisition has changed. Reopen it before saving the session.")
    input_name = SESSION_INPUTS[input_format]
    support_policy = MRD2_SUPPORT_POLICY if source_format == "MRD2" else SUPPORT_POLICY
    # Stage within the destination's parent so publishing is a single rename.
    with tempfile.TemporaryDirectory(prefix=".rd-", dir=folder.parent) as staging:
        draft = Path(staging) / "session"
        draft.mkdir()
        source_copy = draft / input_name
        shutil.copyfile(workspace.path, source_copy)
        if _file_digest(source_copy) != expected_digest:
            raise ValueError("The acquisition has changed. Reopen it before saving the session.")
        image_record = None
        if workspace.result is not None:
            image = workspace.result.non_denoised
            output = draft / "image.npy"
            np.save(output, image.data, allow_pickle=False)
            image_record = {
                "sha256": _file_digest(output), "units": image.units,
                "core_version": workspace.processing_core_version,
                "provenance": dict(workspace.result.provenance),
            }
        record = {
            "schema": 2, "core_version": core_version, "source_name": workspace.name,
            "dataset": workspace.dataset, "support_policy": support_policy,
            "input_sha256": expected_digest, "acquisition": _acquisition_identity(workspace.source),
            "reconstruction": image_record,
            "settings": asdict(workspace.settings) if workspace.settings is not None else None,
            "views": rows, "linked": linked,
        }
        if source_format == "MRD2":
            record["source_format"] = source_format
        if input_format != source_format:
            record["input_format"] = input_format
        (draft / "session.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        if folder.exists():
            raise FileExistsError("Choose a new session folder name.")
        draft.rename(folder)


def load_session(folder: Path) -> tuple[Workspace, tuple[View, View], bool]:
    """Restore a portable session without running a reconstruction."""
    record = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    schema = record.get("schema")
    source_format = record.get("source_format", "MRD1")
    input_format = record.get("input_format", source_format)
    format_pair = (source_format, input_format)
    if (schema not in (1, 2) or format_pair not in (("MRD1", "MRD1"), ("MRD2", "MRD2"), ("MRD2", "MRD1"))
            or (schema == 1 and source_format == "MRD2")):
        raise ValueError("This REDEEM desktop session format is unsupported.")
    input_path = folder / SESSION_INPUTS[input_format]
    support_policy = MRD2_SUPPORT_POLICY if source_format == "MRD2" else SUPPORT_POLICY
    if record.get("support_policy") != support_policy or mrd_format(input_path) != input_format:
        raise ValueError("This REDEEM desktop session format is unsupported.")
    workspace = open_acquisition(input_path, record["dataset"])
    if (workspace.source.metadata["source_format"] != source_format or workspace.dataset != record["dataset"]
            or workspace.source.metadata["source_sha256"] != record["input_sha256"]
            or _acquisition_identity(workspace.source) != record["acquisition"]):
        raise ValueError("The saved acquisition or its interpreted grid has changed.")
    if schema == 1:
        settings = ReconstructionSettings()
    else:
        saved = record["settings"]
        settings = ReconstructionSettings(**saved) if saved is not None else None
    workspace = replace(workspace, name=record["source_name"], settings=settings)
    image_record = record["fft" if schema == 1 else "reconstruction"]
    if image_record is not None:
        if settings is None:
            raise ValueError("The saved image is missing its reconstruction settings.")
        path = folder / ("fft.npy" if schema == 1 else "image.npy")
        if _file_digest(path) != image_record["sha256"]:
            raise ValueError("The saved reconstruction image has changed.")
        pixels = np.load(path, allow_pickle=False)
        if pixels.shape != workspace.source.data.shape or not np.iscomplexobj(pixels):
            raise ValueError("The saved reconstruction image is incompatible with its acquisition.")
        provenance = image_record["provenance"]
        saved_settings = asdict(settings)
        if (provenance["reconstruction"]["method"] != settings.method
                or (schema == 2 and provenance.get("desktop_reconstruction_settings") != saved_settings)):
            raise ValueError("The saved image and reconstruction settings disagree.")
        provenance = {**provenance, "desktop_reconstruction_settings": saved_settings}
        image = ImageVolume(data=pixels, units=image_record["units"], geometry=workspace.source.geometry,
                            metadata=workspace.source.metadata)
        result = ProcessingResult(non_denoised=image, measured_mask=workspace.source.measured_mask,
                                  provenance=provenance)
        workspace = replace(workspace, result=result, origin="session",
                            processing_core_version=image_record["core_version"])
    if type(record["linked"]) is not bool:
        raise ValueError("The saved link setting is invalid.")
    return workspace, _validated_views(record["views"], workspace), record["linked"]

