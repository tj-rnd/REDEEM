"""Read a selected image record from MRD1 HDF5 or the MRD2 binary stream."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
from xml.etree.ElementTree import ParseError

import h5py
import numpy as np

from redeem import ImageGeometry, ImageVolume, ProcessingResult
from redeem.io.mrd_source import mrd1_datasets, mrd_format

from .em_hdf5 import FORMAT as EM_SETUP_FORMAT

from .denoising import _array_hash
from .image_export import EXPORT_CONTEXT
from .workspace import ReconstructionSettings, Workspace, _file_digest, open_acquisition


@dataclass(frozen=True)
class ImageChoice:
    series: str
    index: int
    shape: tuple[int, ...]
    description: str | None = None

    @property
    def label(self):
        summary = self.description or self.series
        return f"{summary} · image {self.index + 1} · {' × '.join(map(str, self.shape))}"


@dataclass(frozen=True, eq=False)
class QuantitativeImage:
    """Stored scalar map values for display, including invalid voxels."""
    data: np.ndarray
    units: str


@dataclass(frozen=True)
class ImageSource:
    path: Path
    sha256: str
    choice: ImageChoice
    image: ImageVolume | QuantitativeImage
    name: str
    acquisition: Workspace | None = None


def _stream_images(path):
    import mrd

    types = tuple(getattr(mrd.StreamItem, 'Image' + suffix) for suffix in (
        'ComplexDouble', 'ComplexFloat', 'Double', 'Float', 'Int16', 'Int32', 'Uint16', 'Uint32',
    ))
    with mrd.BinaryMrdReader(str(path), skip_completed_check=True) as reader:
        reader.read_header()
        for item in reader.read_data():
            if isinstance(item, types):
                yield item.value


def _volume_shape(shape):
    if len(shape) == 4 and shape[0] == 1:
        shape = shape[1:]
    if len(shape) == 2:
        shape = (1, *shape)
    return tuple(shape) if len(shape) == 3 and all(shape) else None


def _stream_product(record):
    """Recognize the explicitly tagged image sets and ADC map in the supplied export."""
    values = record.meta.get('qa.snraware.product.v1', [])
    product = getattr(values[0], 'value', None) if len(values) == 1 else None
    values = record.meta.get('qa.snraware.units', [])
    units = getattr(values[0], 'value', None) if len(values) == 1 else None
    units = units if isinstance(units, str) and units.strip() else None
    if product == 'adc' and not np.iscomplexobj(record.data):
        return 'ADC map', units, True
    if type(product) is int and product >= 0:
        return f'Image set {product}', units, False
    return None, None, False


def image_choices(path: Path) -> list[ImageChoice]:
    """List scalar images without interpreting acquisition k-space as pixels."""
    choices = []
    is_hdf5 = h5py.is_hdf5(path)
    if is_hdf5:
        with h5py.File(path, 'r') as file:
            if file.attrs.get("format") == EM_SETUP_FORMAT:
                kind = "B0" if file.attrs.get("version") == 1 else "REDEEM"
                raise ValueError(f"{path.name} is a {kind} correction setup. Open it under EM setup.")

            def visit(name, node):
                if not isinstance(node, h5py.Group) or not {'header', 'attributes', 'data'} <= node.keys():
                    return
                data = node['data']
                if not isinstance(data, h5py.Dataset) or data.ndim != 5:
                    return
                shape = _volume_shape(data.shape[1:])
                if shape and len(node['header']) == len(node['attributes']) == len(data):
                    choices.extend(ImageChoice(name, i, shape) for i in range(len(data)))

            file.visititems(visit)
    elif mrd_format(path) == 'MRD2':
        for index, record in enumerate(_stream_images(path)):
            shape = _volume_shape(record.data.shape)
            if shape:
                description, units, _ = _stream_product(record)
                if description and units:
                    description = f"{description} ({'mm²/s' if units == 'mm2/s' else units})"
                choices.append(ImageChoice('MRD2 stream', index, shape, description))
    else:
        raise ValueError(f"{path.name} is not an ISMRMRD HDF5 or MRD2 image file.")
    if choices:
        return choices
    if is_hdf5:
        try:
            mrd1_datasets(path)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"{path.name} contains acquisition k-space. Open it under k-space in RE, "
                "then drag RE's Image output to Input image after reconstruction."
            )
    else:
        import mrd

        with mrd.BinaryMrdReader(str(path), skip_completed_check=True) as reader:
            reader.read_header()
            if any(isinstance(item, mrd.StreamItem.Acquisition) for item in reader.read_data()):
                raise ValueError(f"{path.name} contains acquisition k-space. Open it under k-space in RE.")
    raise ValueError(f"{path.name} has no supported single-channel image record.")


def _exported_acquisition(path, choice, image, stored_pixels):
    """Recover the matched scan and readout calibration carried by a Desktop export."""
    with h5py.File(path, "r") as file:
        context = file[choice.series].get(EXPORT_CONTEXT)
        if context is None or choice.index != 0:
            return None
        manifest = json.loads(context.attrs["manifest"])
        if (manifest["schema"] != 1 or manifest["pixels"] != _array_hash(stored_pixels)
                or manifest["units"] != image.units):
            raise ValueError("The exported image does not match its acquisition declaration.")

    dataset = choice.series.rpartition("/")[0]
    acquisition = open_acquisition(path, dataset)
    scan = acquisition.source
    if acquisition.acquisition_origin is None:
        raise ValueError("The exported image is missing its acquisition binding.")
    settings = ReconstructionSettings(**manifest["reconstruction"]) if manifest["reconstruction"] else None
    result = None
    if manifest["stage"] == "RE" and settings is not None:
        if image.data.shape != scan.data.shape:
            raise ValueError("The exported reconstruction no longer matches the acquisition grid.")
        result = ProcessingResult(non_denoised=image, measured_mask=scan.measured_mask,
                                  provenance={"reconstruction": {"method": settings.method}})
    return replace(acquisition, settings=settings, result=result, acquisition_origin=(
        acquisition.acquisition_origin if manifest["stage"] != "EM" else None
    ))


def open_image(path: Path, choice: ImageChoice) -> ImageSource:
    path = path.resolve()
    digest = _file_digest(path)
    is_hdf5 = h5py.is_hdf5(path)
    units, geometry = "brightness", None
    quantitative = False
    if is_hdf5:
        import ismrmrd

        group, _, name = choice.series.rpartition('/')
        dataset = ismrmrd.Dataset(str(path), group or '/', create_if_needed=False, mode='r')
        try:
            record = dataset.read_image(name, choice.index)
        finally:
            dataset.close()
        pixels = record.data[0]
        try:
            meta = ismrmrd.Meta.deserialize(record.attribute_string)
        except (ParseError, AssertionError):
            meta = {}
        if meta.get("REDEEM_ProcessingStage") in ("RE", "DE", "EM"):
            value = meta.get("REDEEM_ImageUnits")
            if isinstance(value, str) and value.strip():
                units = value
            if "REDEEM_AffineXYZToWorldMM" in meta and "REDEEM_WorldFrame" in meta:
                geometry = ImageGeometry(affine_xyz_to_world_mm=json.loads(meta["REDEEM_AffineXYZToWorldMM"]),
                                         world_frame=meta["REDEEM_WorldFrame"])
        names = ('position', 'field_of_view', 'read_dir', 'phase_dir', 'slice_dir')
        head = record.getHead()
    else:
        from contextlib import closing

        with closing(_stream_images(path)) as records:
            record = next((item for index, item in enumerate(records) if index == choice.index), None)
        if record is None:
            raise ValueError("The selected image is missing from the MRD2 stream.")
        pixels = record.data
        if pixels.ndim == 4 and pixels.shape[0] == 1:
            pixels = pixels[0]
        if pixels.ndim == 2:
            pixels = pixels[None]
        _, stream_units, quantitative = _stream_product(record)
        units = stream_units or ("stored units" if quantitative else units)
        names = ('position', 'field_of_view', 'col_dir', 'line_dir', 'slice_dir')
        head = record.head
    if pixels.shape != choice.shape or _file_digest(path) != digest:
        raise ValueError("The MRD image changed while it was being opened.")

    # Keep native header coordinates with the source. No new world-frame
    # convention or alignment to an independently imported image is assumed.
    header = {name: np.asarray(value).tolist() for name in names
              if (value := getattr(head, name, None)) is not None}
    if quantitative:
        # Keep NaNs as missing map voxels. Processing stages require ImageVolume.
        values = np.array(pixels, copy=True)
        values.setflags(write=False)
        return ImageSource(path, digest, choice, QuantitativeImage(values, units), path.name)
    stored_pixels = pixels
    real_only = not np.iscomplexobj(pixels)
    if real_only:
        pixels = pixels.astype(np.complex128 if pixels.dtype.itemsize >= 4 else np.complex64)
    image = ImageVolume(data=pixels, units=units, geometry=geometry,
                        metadata={'mrd_image_header': header, 'real_only': real_only})
    acquisition = _exported_acquisition(path, choice, image, stored_pixels) if is_hdf5 else None
    if acquisition is not None and acquisition.source.metadata["source_sha256"] != digest:
        raise ValueError("The exported acquisition changed while its image was being opened.")
    return ImageSource(path, digest, choice, image, path.name, acquisition)

