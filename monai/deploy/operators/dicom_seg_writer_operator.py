# Copyright 2021-2026 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
import logging
import os
from pathlib import Path
from random import randint
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Union

import numpy as np
from typeguard import typechecked

from monai.deploy.utils.importutil import optional_import
from monai.deploy.utils.version import get_sdk_semver

dcmread, _ = optional_import("pydicom", name="dcmread")
generate_uid, _ = optional_import("pydicom.uid", name="generate_uid")
ImplicitVRLittleEndian, _ = optional_import("pydicom.uid", name="ImplicitVRLittleEndian")
Dataset, _ = optional_import("pydicom.dataset", name="Dataset")
FileDataset, _ = optional_import("pydicom.dataset", name="FileDataset")
DA, _ = optional_import("pydicom.valuerep", name="DA")
TM, _ = optional_import("pydicom.valuerep", name="TM")
PyDicomSequence, _ = optional_import("pydicom.sequence", name="Sequence")
sitk, _ = optional_import("SimpleITK")
codes, _ = optional_import("pydicom.sr.codedict", name="codes")
if TYPE_CHECKING:
    import highdicom as hd
    from pydicom.sr.coding import Code
else:
    Code, _ = optional_import("pydicom.sr.coding", name="Code")
    hd, _ = optional_import("highdicom")

from monai.deploy.core import ConditionType, Fragment, Image, Operator, OperatorSpec
from monai.deploy.core.domain.dicom_series import DICOMSeries
from monai.deploy.core.domain.dicom_series_selection import StudySelectedSeries
from monai.deploy.operators.dicom_utils import ModelInfo


class SegmentDescription:
    @typechecked
    def __init__(
        self,
        segment_label: str,
        segmented_property_category: Code,
        segmented_property_type: Code,
        algorithm_name: str,
        algorithm_version: str,
        algorithm_family: Code = codes.DCM.ArtificialIntelligence,
        tracking_id: Optional[str] = None,
        tracking_uid: Optional[str] = None,
        anatomic_regions: Optional[Sequence[Code]] = None,
        primary_anatomic_structures: Optional[Sequence[Code]] = None,
    ):
        """Class encapsulating the description of a segment within the segmentation.

        Args:
        segment_label: str
            User-defined label identifying this segment,
            DICOM VR Long String (LO) (see C.8.20-4
            https://dicom.nema.org/medical/Dicom/current/output/chtml/part03/sect_C.8.20.4.html
            "Segment Description Macro Attributes")
        segmented_property_category: pydicom.sr.coding.Code
            Category of the property the segment represents,
            e.g. ``Code("49755003", "SCT", "Morphologically Abnormal
            Structure")`` (see CID 7150
            http://dicom.nema.org/medical/dicom/current/output/chtml/part16/sect_CID_7150.html
            "Segmentation Property Categories")
        segmented_property_type: pydicom.sr.coding.Code
            Property the segment represents,
            e.g. ``Code("108369006", "SCT", "Neoplasm")`` (see CID 7151
            http://dicom.nema.org/medical/dicom/current/output/chtml/part16/sect_CID_7151.html
            "Segmentation Property Types")
        algorithm_name: str
            Name of algorithm used to generate the segment, also as the name assigned by a
            manufacturer to a specific software algorithm,
            DICOM VR Long String (LO) (see C.8.20-2
            https://dicom.nema.org/medical/dicom/2019a/output/chtml/part03/sect_C.8.20.2.html
            "Segmentation Image Module Attribute", and see 10-19
            https://dicom.nema.org/medical/dicom/2020b/output/chtml/part03/sect_10.16.html
            "Algorithm Identification Macro Attributes")
        algorithm_version: str
            The software version identifier assigned by a manufacturer to a specific software algorithm,
            DICOM VR Long String (LO) (see 10-19
            https://dicom.nema.org/medical/dicom/2020b/output/chtml/part03/sect_10.16.html
            "Algorithm Identification Macro Attributes")
        tracking_id: Optional[str], optional
            Tracking identifier (unique only with the domain of use).
        tracking_uid: Optional[str], optional
            Unique tracking identifier (universally unique) in the DICOM format
            for UIDs. This is only permissible if a ``tracking_id`` is also
            supplied. You may use ``pydicom.uid.generate_uid`` to generate a
            suitable UID. If ``tracking_id`` is supplied but ``tracking_uid`` is
            not supplied, a suitable UID will be generated for you.
        anatomic_regions: Optional[Sequence[pydicom.sr.coding.Code]], optional
            Anatomic region(s) into which segment falls,
            e.g. ``Code("41216001", "SCT", "Prostate")`` (see CID 4
            http://dicom.nema.org/medical/dicom/current/output/chtml/part16/sect_CID_4.html
            "Anatomic Region", CID 403
            http://dicom.nema.org/medical/dicom/current/output/chtml/part16/sect_CID_4031.html
            "Common Anatomic Regions", as as well as other CIDs for
            domain-specific anatomic regions)
        primary_anatomic_structures: Optional[Sequence[pydicom.sr.coding.Code]], optional
            Anatomic structure(s) the segment represents
            (see CIDs for domain-specific primary anatomic structures)
        """
        self._segment_label = segment_label
        self._segmented_property_category = segmented_property_category
        self._segmented_property_type = segmented_property_type
        self._tracking_id = tracking_id

        self._anatomic_regions = anatomic_regions
        self._primary_anatomic_structures = primary_anatomic_structures

        # Generate a UID if one was not provided
        if tracking_id is not None and tracking_uid is None:
            tracking_uid = hd.UID()
        self._tracking_uid = tracking_uid

        self._algorithm_identification = hd.AlgorithmIdentificationSequence(
            name=algorithm_name,
            family=algorithm_family,
            version=algorithm_version,
        )

    def to_segment_description(self, segment_number: int) -> hd.seg.SegmentDescription:
        """Get a corresponding highdicom Segment Description object.

        Args:
        segment_number: int
            Number of the segment. Must start at 1 and increase by 1 within a
            given segmentation object.

        Returns
        highdicom.seg.SegmentDescription:
            highdicom Segment Description containing the information in this
            object.
        """
        return hd.seg.SegmentDescription(
            segment_number=segment_number,
            segment_label=self._segment_label,
            segmented_property_category=self._segmented_property_category,
            segmented_property_type=self._segmented_property_type,
            algorithm_identification=self._algorithm_identification,
            algorithm_type="AUTOMATIC",
            tracking_uid=self._tracking_uid,
            tracking_id=self._tracking_id,
            anatomic_regions=self._anatomic_regions,
            primary_anatomic_structures=self._primary_anatomic_structures,
        )


# @md.env(pip_packages=["pydicom >= 2.3.0", "highdicom >= 0.18.2, "SimpleITK>=2.0.0"])
class DICOMSegmentationWriterOperator(Operator):
    """
    This operator writes out a DICOM Segmentation Part 10 file to disk

    Named inputs:
        seg_image: The Image object of the segment.
        study_selected_series_list: The DICOM series from which the segment was derived.
        output_folder: Optional, folder for file output, overriding what is set on the object.

    Named output:
        None

    File output:
        Generated DICOM instance file in the output folder set on this object or optional input.
    """

    DEFAULT_OUTPUT_FOLDER = Path.cwd() / "output"
    # Supported input image format, based on extension. Intended for file based input.
    SUPPORTED_EXTENSIONS = [".nii", ".nii.gz", ".mhd"]
    # DICOM instance file extension. Case insensitive in string comparison.
    DCM_EXTENSION = ".dcm"

    def __init__(
        self,
        fragment: Fragment,
        *args,
        segment_descriptions: List[SegmentDescription],
        output_folder: Path,
        model_info: Optional[ModelInfo] = None,
        custom_tags: Optional[Dict[str, str]] = None,
        omit_empty_frames: bool = True,
        input_array_layout: Optional[str] = None,
        **kwargs,
    ):
        """Instantiates the DICOM Seg Writer instance with optional list of segment label strings.

        Each unique, non-zero integer value in the segmentation image represents a segment that must be
        described by an item of the segment descriptions list with the corresponding segment number.
        Items in the list must be arranged starting at segment number 1 and increasing by 1.

        For example, in the CT Spleen Segmentation application, the whole image background has a value
        of 0, and the Spleen segment of value 1. This then only requires the caller to pass in a list
        containing a segment description, which is used as label for the Spleen in the DICOM Seg instance.

        Note: this interface is subject to change. It is planned that a new object will encapsulate the
        segment label information, including label value, name, description etc.

        Args:
            fragment (Fragment): An instance of the Application class which is derived from Fragment.
            segment_descriptions: List[SegmentDescription]
                Object encapsulating the description of each segment present in the segmentation.
            output_folder: Folder for file output, overridden by named input on compute.
                           Defaults to current working dir's child folder, output.
            model_info (ModelInfo, optional): Object encapsulating model creator, name, version and UID.
            custom_tags: Optional[Dict[str, str]], optional
                Dictionary for setting custom DICOM tags using Keywords and str values only
            omit_empty_frames: bool, optional
                Whether to omit frames that contain no segmented pixels from the output segmentation.
                Defaults to True, same as the underlying lib API.
            input_array_layout: Optional[str], optional
                Explicit spatial layout of the segmentation array emitted by the app:
                "whd" = (W, H, D) i.e. (width, height, depth) = (col, row, slice),
                "dhw" = (D, H, W) i.e. (slice, row, col) (frame-major).
                When set, this declaration is AUTHORITATIVE and the shape-based
                heuristic in _to_highdicom_frame_major is bypassed. This is required
                for cubic or in-plane-square source series, where the heuristic
                cannot distinguish the layouts by shape and will transpose the
                in-plane axes incorrectly (CCHMC v3.6 geometry finding).
                When None (default), the legacy heuristic runs unchanged, so
                existing apps are unaffected.
        """

        if input_array_layout is not None and input_array_layout not in ("whd", "dhw"):
            raise ValueError(f"input_array_layout must be 'whd' or 'dhw', got {input_array_layout!r}")
        self._input_array_layout = input_array_layout
        self._seg_descs = [sd.to_segment_description(n) for n, sd in enumerate(segment_descriptions, 1)]
        self._custom_tags = custom_tags
        self._omit_empty_frames = omit_empty_frames
        self.output_folder = output_folder if output_folder else DICOMSegmentationWriterOperator.DEFAULT_OUTPUT_FOLDER
        self.model_info = model_info if model_info else ModelInfo()

        self.input_name_seg = "seg_image"
        self.input_name_series = "study_selected_series_list"
        self.input_name_output_folder = "output_folder"

        super().__init__(fragment, *args, **kwargs)

    def setup(self, spec: OperatorSpec):
        """Set up the named input(s), and output(s) if applicable, aka ports.

        Args:
            spec (OperatorSpec): The Operator specification for inputs and outputs etc.
        """
        spec.input(self.input_name_seg)
        spec.input(self.input_name_series)
        spec.input(self.input_name_output_folder).condition(ConditionType.NONE)  # Optional input not requiring sender.

    def compute(self, op_input, op_output, context):
        """Performs computation for this operator and handles I/O.

        For now, only a single segmentation image object or file is supported and the selected DICOM
        series for inference is required, because the DICOM Seg IOD needs to refer to original instance.
        When there are multiple selected series in the input, the first series' containing study will
        be used for retrieving DICOM Study module attributes, e.g. StudyInstanceUID.

        Raises:
            FileNotFoundError: When image object not in the input, and segmentation image file not found either.
            ValueError: Neither image object nor image file's folder is in the input, or no selected series.
        """

        # Gets the input, prepares the output folder, and then delegates the processing.
        study_selected_series_list = op_input.receive(self.input_name_series)
        if not study_selected_series_list or len(study_selected_series_list) < 1:
            raise ValueError(f"Missing input, [{StudySelectedSeries}].")
        for study_selected_series in study_selected_series_list:
            if not isinstance(study_selected_series, StudySelectedSeries):
                raise ValueError(f"Element in input is not expected type, {StudySelectedSeries}.")

        seg_image = op_input.receive(self.input_name_seg)

        # In case the input is not the Image object, rather image file path.
        if not isinstance(seg_image, (Image, np.ndarray)) and (isinstance(seg_image, (Path, str))):
            seg_image_file, _ = self.select_input_file(str(seg_image))
            if Path(seg_image_file).is_file():
                seg_image = self._image_file_to_numpy(seg_image_file)
            else:
                raise ValueError("Input 'seg_image' is not an Image or a path.")

        # If the optional named input, output_folder, has content, use it instead of the one set on the object.
        # Since this input is optional, must check if data present and if Path or str.
        output_folder = None
        try:
            output_folder = op_input.receive(self.input_name_output_folder)
        except Exception:
            pass

        if not output_folder or not isinstance(output_folder, (Path, str)):
            output_folder = self.output_folder

        output_folder.mkdir(parents=True, exist_ok=True)
        self.process_images(seg_image, study_selected_series_list, output_folder)

    def process_images(
        self, image: Union[Image, Path], study_selected_series_list: List[StudySelectedSeries], output_dir: Path
    ):
        """ """

        if isinstance(image, Image):
            seg_image_numpy = image.asnumpy()
        elif isinstance(image, (Path, str)):
            seg_image_numpy = self._image_file_to_numpy(str(image))
        else:
            if not isinstance(image, np.ndarray):
                raise ValueError("'image' is not a numpy array, Image object, or supported image file.")
            seg_image_numpy = image

        # Pick DICOM Series that was used as input for getting the seg image.
        # For now, first one in the list.
        for study_selected_series in study_selected_series_list:
            if not isinstance(study_selected_series, StudySelectedSeries):
                raise ValueError(f"Element in input is not expected type, {StudySelectedSeries}.")
            selected_series = study_selected_series.selected_series[0]
            dicom_series = selected_series.series
            self.create_dicom_seg(seg_image_numpy, dicom_series, output_dir)
            break

    def _to_highdicom_frame_major(self, image: np.ndarray, dicom_series: DICOMSeries) -> np.ndarray:
        """Normalize a segmentation array to highdicom's expected layout.

        highdicom >= 0.28 expects (num_planes, rows, cols[, channels]); apps
        typically emit channel-first (1, rows, cols, slices) or rows-first
        (rows, cols, slices) arrays, which older highdicom accepted directly.
        Without this normalization, 3D volumes with slices != rows crash the
        Segmentation constructor with a plane_positions/pixel_measures error.

        Layout disambiguation: the shape-based heuristic below is ambiguous for
        cubic or in-plane-square source series (every axis permutation has the
        same shape). Apps whose source series may be square in-plane must pass
        ``input_array_layout`` at construction; the declared layout is then
        authoritative and the heuristic is skipped entirely. When the layout is
        not declared, the legacy heuristic runs unchanged (existing apps keep
        their current behavior).
        """
        arr = np.asarray(image)
        if self._input_array_layout is not None:
            # Explicit layout declaration: authoritative, no shape guessing.
            if self._input_array_layout == "whd":
                if arr.ndim == 4 and arr.shape[0] == 1:
                    # channel-first single channel: (1, W, H, D) -> (W, H, D)
                    arr = arr[0]
                if arr.ndim not in (3, 4):
                    raise ValueError(
                        f"input_array_layout={self._input_array_layout!r} requires a 3D or 4D "
                        f"array, got ndim={arr.ndim}"
                    )
                # (W, H, D) -> frame-major (S, R, C): D->planes, H->rows, W->cols
                axes = (2, 1, 0) if arr.ndim == 3 else (2, 1, 0, arr.ndim - 1)
                arr = np.transpose(arr, axes)
            elif arr.ndim in (3, 4):
                pass  # "dhw": already frame-major (S, R, C[, segs]); preserve singleton frame axis
            else:
                raise ValueError(
                    f"input_array_layout={self._input_array_layout!r} requires a 3D or 4D "
                    f"array, got ndim={arr.ndim}"
                )
            return arr
        # Legacy heuristic (when no layout is declared).
        sop_instances = dicom_series.get_sop_instances()
        num_frames = len(sop_instances)
        src0 = sop_instances[0].get_native_sop_instance()
        rows = src0.Rows
        cols = src0.Columns
        if arr.ndim == 4 and arr.shape[0] == 1 and num_frames != 1:
            # channel-first single channel: (1, R, C, S) -> (R, C, S)
            arr = arr[0]
        if arr.ndim == 3:
            # Transpose only when unambiguous rows-first (R, C, S) and NOT already frame-major (S, R, C).
            # Preserves cubic (N, N, N) frame-major inputs by default.
            already_frame_major = arr.shape == (num_frames, rows, cols)
            if not already_frame_major and arr.shape == (rows, cols, num_frames):
                arr = np.transpose(arr, (2, 0, 1))
        elif arr.ndim == 4:
            # Transpose only when unambiguous rows-first (R, C, S, segs) and NOT already frame-major (S, R, C, segs).
            already_frame_major = arr.shape[:3] == (num_frames, rows, cols)
            if not already_frame_major and arr.shape[:3] == (rows, cols, num_frames):
                arr = np.transpose(arr, (2, 0, 1, 3))
        return arr

    def create_dicom_seg(self, image: np.ndarray, dicom_series: DICOMSeries, output_dir: Path):
        # Generate SOP instance UID, and use it as dcm file name too
        seg_sop_instance_uid = hd.UID()  # generate_uid() can be used too.

        output_dir.mkdir(parents=True, exist_ok=True)  # Bubble up the exception if fails.
        output_path = output_dir / f"{seg_sop_instance_uid}{DICOMSegmentationWriterOperator.DCM_EXTENSION}"

        dicom_dataset_list = [i.get_native_sop_instance() for i in dicom_series.get_sop_instances()]
        image = self._to_highdicom_frame_major(image, dicom_series)

        try:
            version_str = get_sdk_semver()  # SDK Version
        except Exception:
            version_str = ""  # Fall back to blank for unknown version

        seg = hd.seg.Segmentation(
            source_images=dicom_dataset_list,
            pixel_array=image,
            segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
            segment_descriptions=self._seg_descs,
            series_instance_uid=hd.UID(),
            series_number=random_with_n_digits(4),
            sop_instance_uid=seg_sop_instance_uid,
            instance_number=1,
            manufacturer="The MONAI Consortium",
            manufacturer_model_name="MONAI Deploy App SDK",
            software_versions=version_str,
            device_serial_number="0000",
            omit_empty_frames=self._omit_empty_frames,
        )

        # Adding a few tags that are not in the Dataset
        # Also try to set the custom tags that are of string type
        dt_now = datetime.datetime.now()
        seg.SeriesDate = DA(dt_now.strftime("%Y%m%d"))
        seg.SeriesTime = TM(dt_now.strftime("%H%M%S"))
        seg.TimezoneOffsetFromUTC = (
            dt_now.astimezone().isoformat()[-6:].replace(":", "")
        )  # '2022-09-27T22:36:20.143857-07:00'

        if self._custom_tags:
            for k, v in self._custom_tags.items():
                if isinstance(k, str) and isinstance(v, str):
                    try:
                        if k in seg:
                            data_element = seg.data_element(k)
                            if data_element:
                                data_element.value = v
                        else:
                            seg.update({k: v})  # type: ignore
                    except Exception as ex:
                        # Best effort for now.
                        logging.warning(f"Tag {k} was not written, due to {ex}")

        # write model info
        # code copied from write_common_modules method in monai.deploy.operators.dicom_utils

        # Contributing Equipment Sequence
        # The Creator shall describe each algorithm that was used to generate the results in the
        # Contributing Equipment Sequence (0018,A001). Multiple items may be included. The Creator
        # shall encode the following details in the Contributing Equipment Sequence:
        #  • Purpose of Reference Code Sequence (0040,A170) shall be (Newcode1, 99IHE, 1630 "Processing Algorithm")
        #  • Manufacturer (0008,0070)
        #  • Manufacturer’s Model Name (0008,1090)
        #  • Software Versions (0018,1020)
        #  • Device UID (0018,1002)

        if self.model_info:
            # First create the Purpose of Reference Code Sequence
            seq_purpose_of_reference_code = PyDicomSequence()
            seg_purpose_of_reference_code = Dataset()
            seg_purpose_of_reference_code.CodeValue = "Newcode1"
            seg_purpose_of_reference_code.CodingSchemeDesignator = "99IHE"
            seg_purpose_of_reference_code.CodeMeaning = "Processing Algorithm"
            seq_purpose_of_reference_code.append(seg_purpose_of_reference_code)

            seq_contributing_equipment = PyDicomSequence()
            seg_contributing_equipment = Dataset()
            seg_contributing_equipment.PurposeOfReferenceCodeSequence = seq_purpose_of_reference_code
            # '(121014, DCM, “Device Observer Manufacturer")'
            seg_contributing_equipment.Manufacturer = self.model_info.creator
            # u'(121015, DCM, “Device Observer Model Name")'
            seg_contributing_equipment.ManufacturerModelName = self.model_info.name
            # u'(111003, DCM, “Algorithm Version")'
            seg_contributing_equipment.SoftwareVersions = self.model_info.version
            seg_contributing_equipment.DeviceUID = self.model_info.uid  # u'(121012, DCM, “Device Observer UID")'
            seq_contributing_equipment.append(seg_contributing_equipment)
            seg.ContributingEquipmentSequence = seq_contributing_equipment

        seg.save_as(output_path)

        try:
            # Test reading back
            _ = self._read_from_dcm(str(output_path))
        except Exception as ex:
            print("DICOMSeg creation failed. Error:\n{}".format(ex))
            raise

    def _read_from_dcm(self, file_path: str):
        """Read dcm file into pydicom Dataset

        Args:
            file_path (str): The path to dcm file
        """
        return dcmread(file_path)

    def select_input_file(self, input_folder, extensions=SUPPORTED_EXTENSIONS):
        """Select the input files based on supported extensions.

        Args:
            input_folder (string): the path of the folder containing the input file(s)
            extensions (array): the supported file formats identified by the extensions.

        Returns:
            file_path (string) : The path of the selected file
            ext (string): The extension of the selected file
        """

        def which_supported_ext(file_path, extensions):
            for ext in extensions:
                if file_path.casefold().endswith(ext.casefold()):
                    return ext
            return None

        if os.path.isdir(input_folder):
            for file_name in os.listdir(input_folder):
                file_path = os.path.join(input_folder, file_name)
                if os.path.isfile(file_path):
                    ext = which_supported_ext(file_path, extensions)
                    if ext:
                        return file_path, ext
            raise IOError("No supported input file found ({})".format(extensions))
        elif os.path.isfile(input_folder):
            ext = which_supported_ext(input_folder, extensions)
            if ext:
                return input_folder, ext
        else:
            raise FileNotFoundError("{} is not found.".format(input_folder))

    def _image_file_to_numpy(self, input_path: str):
        """Converts image file to numpy"""

        img = sitk.ReadImage(input_path)
        data_np = sitk.GetArrayFromImage(img)
        if data_np is None:
            raise RuntimeError("Failed to convert image file to numpy: {}".format(input_path))
        return data_np.astype(np.uint8)


def random_with_n_digits(n):
    assert isinstance(n, int), "Argument n must be a int."
    n = n if n >= 1 else 1
    range_start = 10 ** (n - 1)
    range_end = (10**n) - 1
    return randint(range_start, range_end)


def test():
    from monai.deploy.operators.dicom_data_loader_operator import DICOMDataLoaderOperator
    from monai.deploy.operators.dicom_series_selector_operator import DICOMSeriesSelectorOperator
    from monai.deploy.operators.dicom_series_to_volume_operator import DICOMSeriesToVolumeOperator

    current_file_dir = Path(__file__).parent.resolve()
    data_path = current_file_dir.joinpath("../../../inputs/spleen_ct_tcia")
    out_dir = Path.cwd() / "output_seg_op"
    segment_descriptions = [
        SegmentDescription(
            segment_label="Spleen",
            segmented_property_category=codes.SCT.Organ,
            segmented_property_type=codes.SCT.Spleen,
            algorithm_name="Test algorithm",
            algorithm_family=codes.DCM.ArtificialIntelligence,
            algorithm_version="0.0.2",
        )
    ]

    fragment = Fragment()
    loader = DICOMDataLoaderOperator(fragment, name="dcm_loader")
    series_selector = DICOMSeriesSelectorOperator(fragment, name="series_selector")
    dcm_to_volume_op = DICOMSeriesToVolumeOperator(fragment, name="series_to_vol")
    seg_writer = DICOMSegmentationWriterOperator(
        fragment, segment_descriptions=segment_descriptions, output_folder=out_dir, name="seg_writer"
    )

    # Testing with more granular functions
    study_list = loader.load_data_to_studies(data_path.absolute())
    series = study_list[0].get_all_series()[0]

    dcm_to_volume_op.prepare_series(series)
    voxels = dcm_to_volume_op.generate_voxel_data(series)
    metadata = dcm_to_volume_op.create_metadata(series)
    image = dcm_to_volume_op.create_volumetric_image(voxels, metadata)
    # Very crude thresholding
    image_numpy = (image.asnumpy() > 400).astype(np.uint8)

    seg_writer.create_dicom_seg(image_numpy, series, out_dir)

    # Testing with the main entry functions
    study_list = loader.load_data_to_studies(data_path.absolute())
    study_selected_series_list = series_selector.filter(None, study_list)
    image = dcm_to_volume_op.convert_to_image(study_selected_series_list)
    # Very crude thresholding
    image_numpy = (image.asnumpy() > 400).astype(np.uint8)
    image = Image(image_numpy)
    seg_writer.process_images(image, study_selected_series_list, out_dir)


if __name__ == "__main__":
    test()
