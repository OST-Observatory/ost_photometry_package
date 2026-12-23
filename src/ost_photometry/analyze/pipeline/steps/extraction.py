"""Photometry extraction step (single or multi image per filter)."""

import numpy as np

from .... import terminal_output
from ....core.parallel import start_plot_process
from ....output_layout import diagnostics_dir
from ... import plots
from ...diagnostic_plot_hooks import run_diagnostic_plots_phase
from ...extinction import fill_missing_airmass
from ...extraction import extract_multiprocessing, main_extract
from ...scintillation import apply_scintillation_to_image_series
from .. import base
from ..config import PipelineConfig
from ..context import AnalysisContext


def _fill_missing_airmass(image_series, config: PipelineConfig) -> None:
    """Airmass from pointing, time and site for frames without ``AIRMASS``."""
    location = getattr(config, "observatory_location", None)
    computed, missing = fill_missing_airmass(image_series.image_list, location)
    if computed:
        terminal_output.print_to_terminal(
            f"AIRMASS missing in {computed} {image_series.filter_} image(s); "
            "computed from pointing, mid-exposure time and observatory_location.",
            indent=1,
            style_name="INFO",
        )
    if missing:
        terminal_output.print_to_terminal(
            f"AIRMASS unknown for {missing} {image_series.filter_} image(s) "
            "(no header value, pointing or site); airmass-dependent terms "
            "(scintillation, extinction) use X = 1 there.",
            indent=1,
            style_name="WARNING",
        )


def _ooi_coordinates(context: AnalysisContext):
    """Sky positions of the objects of interest (SkyCoord) or ``None``."""
    from astropy.coordinates import SkyCoord

    ra, dec = [], []
    for obj in getattr(context, "objects_of_interest", None) or []:
        r, d = getattr(obj, "ra", None), getattr(obj, "dec", None)
        try:
            r, d = float(r), float(d)
        except (TypeError, ValueError):
            continue
        if np.isfinite(r) and np.isfinite(d):
            ra.append(r)
            dec.append(d)
    return SkyCoord(ra, dec, unit="deg", frame="icrs") if ra else None


def _site_altitude_m(config: PipelineConfig) -> float:
    location = getattr(config, "observatory_location", None)
    try:
        return float(location.height.to_value("m"))
    except AttributeError:
        return 0.0


class ExtractionStep(base.PipelineStep):
    """Extract flux and positions: single reference image or all images per filter."""

    name = "extraction"

    def skip(
        self,
        context: AnalysisContext,
        config: PipelineConfig,
    ) -> bool:
        return config.skip_extraction or context.extraction_done

    def run(
        self,
        context: AnalysisContext,
        config: PipelineConfig,
    ) -> AnalysisContext:
        ext = config.extraction
        mode = context.get_extraction_mode(config)
        forced = {
            "forced_coordinates": _ooi_coordinates(context) if ext.forced_photometry_ooi else None,
            "forced_radius_fwhm": ext.forced_photometry_radius_fwhm,
        }
        ref_id = ext.reference_image_index
        if ref_id == "auto":
            ref_id = 0
        fwhm_dict = ext.fwhm_object_psf

        for filter_ in context.filter_list:
            terminal_output.print_to_terminal(
                f"Analyzing {filter_} images",
                style_name="HEADER",
            )

            image_series = context.image_series_dict[filter_]
            fwhm = fwhm_dict.get(filter_) if fwhm_dict else None

            if mode == "single":
                ref_image = image_series.image_list[ref_id]
                main_extract(ref_image, **ext.main_extract_kwargs(fwhm=fwhm), **forced)
            else:
                extract_multiprocessing(
                    image_series,
                    ext.n_cores_multiprocessing,
                    fwhm_object_psf=fwhm_dict,
                    **ext.extract_multiprocessing_kwargs(),
                    **forced,
                )

            _fill_missing_airmass(image_series, config)

            if ext.scintillation_noise:
                apply_scintillation_to_image_series(
                    image_series,
                    altitude_m=_site_altitude_m(config),
                    coefficient=ext.scintillation_coefficient,
                    aperture_m=ext.telescope_aperture_m,
                )

            if mode == "multi" and ext.transform_object_positions_to_reference:
                from ...analyze import transform_object_positions

                transform_object_positions(
                    image_series,
                    output_dir=context.output_dir,
                )

        if mode == "single" and ext.photometry_extraction_method == "PSF":
            epsf_dict = {}
            img_dict = {}
            residual_dict = {}
            for key, image_series in context.image_series_dict.items():
                ref_idx = image_series.reference_image_index
                img = image_series.image_list[ref_idx]
                epsf_dict[key] = [img.epsf]
                img_dict[key] = img.get_data()
                if img.residual_image is not None:
                    residual_dict[key] = img.residual_image

            start_plot_process(
                plots.plot_epsf,
                (str(diagnostics_dir(context.output_dir, "extraction")), epsf_dict),
                {"file_type": ext.file_type_plots},
            )
            start_plot_process(
                plots.plot_residual,
                (
                    img_dict,
                    residual_dict,
                    str(diagnostics_dir(context.output_dir, "extraction")),
                ),
                {"file_type": ext.file_type_plots},
            )

        run_diagnostic_plots_phase(context, config, "extraction")

        context.extraction_done = True
        return context
