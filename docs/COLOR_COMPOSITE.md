# Colour images from the stacks

`ost_photometry.imaging` turns the per-filter stacks of one target (all
filters on one pixel grid, e-/s) into a colour image. Scripts:
`auxiliary_scripts/astro_imaging/3_color_composite.py` (stacks of
`1_reduce_and_stack.py` / `2_restack.py`) and
`auxiliary_scripts/archive_pipeline/5_color_composite.py` (every target of
`stacks/summary.ecsv` or `restack/summary.ecsv`).

```python
from ost_photometry.imaging import ColorSettings, compose, stacks_from_directory, write_images

result = compose(stacks_from_directory("output/"),
                 ColorSettings(palette="lrgb", remove_gradient=True,
                               star_color_calibration=True))
write_images(result, "output/color/M104_lrgb")   # .tif (16 bit), .png, .jpg
```

## Palettes

Filter names are normalised (`Halpha` / `H alpha` → `Ha`, `O III` → `OIII`,
`S II` → `SII`, `Clear` / `C` → `L`).

| Palette | R | G | B | Luminance | Stretch |
|---------|---|---|---|-----------|---------|
| `rgb` | R | G or V | B | – | linked |
| `lrgb` | R | G or V | B | L (Clear) | linked |
| `sho` | SII | Ha | OIII | – | per channel |
| `hoo` | Ha | OIII | OIII | – | per channel |
| `custom` | `custom_mix` | | | `luminance` | linked unless all narrowband |
| `auto` | LRGB → RGB → SHO → HOO, the first the filters allow | | | | |

`custom_mix` example (Hα into red): `{"R": {"Ha": 0.7, "R": 0.3}, "G": {"V": 1}, "B": {"B": 1}}`.

## Processing order (`ColorSettings`)

1. Masked pixels get the median of their neighbours; the image is cut to the
   field all filters cover (`crop_to_common_field`; with an `UNCERT`
   extension pixels with more than twice the median uncertainty, i.e. fewer
   than about a quarter of the frames, count as not covered); cold / dead
   pixels are replaced (`cosmetic_correction`).
2. Optional banding removal per filter (`remove_banding` = `"horizontal"`,
   `"vertical"` or `"both"`; stripes as displayed): the sky level of every
   row / column (median of its sky pixels, stars and objects masked,
   outliers clipped, the sky profile of the other direction subtracted
   first) minus a robust polynomial of `gradient_degree` along the profile
   is subtracted from the line. Bands of any width go, from single rows to
   column bands hundreds of pixels wide; the smooth gradient stays for
   `remove_gradient`, objects are masked. Unlike Siril's "Canon Banding
   Reduction" nothing needs tuning. Lines covered by an object get the
   level of their neighbours.
3. Optional gradient removal per filter (`remove_gradient`): `polynomial`
   (default, degree `gradient_degree` = 2, fitted to the sigma-clipped sky of
   a 16-tile grid with stars and the halos of extended objects masked) or
   `background2d` (`gradient_box`; follows smaller structures, but large
   objects end up partly in the model).
4. Mixing into R / G / B.
5. Sky neutralisation (default): the sky of every channel is set to zero.
6. White balance: `star_color_calibration` (median star neutral, isolated
   unsaturated stars, saturation from `SATLEVEL / EXPTIME`; broadband only) or
   fixed `channel_factors`.
7. Stretch: `auto` (midtone transfer: black point at sky − `shadows_sigma` σ,
   sky at `target_background`), `asinh` or `linear`; linked or per channel.
8. LRGB: the stretched luminance replaces the CIELAB lightness;
   `saturation` scales the chroma.

The result carries a log (palette, mix, sky levels, factors, stars used,
stretch parameters, crop, `banding` with the removed stripe amplitude per
filter, `banding_strength` of the directions not corrected); `write_images`
stores it as JSON in the TIFF description. `sky_colour_spread` measures how
much the sky colour varies over the field; above 0.08 the log suggests
`remove_gradient=True`.

`banding_strength` compares the banding profiles of three parts of every
line (left / middle / right for rows): only stripes running through the
whole line correlate, the noise of the line medians and structure in one
part (blotches, objects) drop out. `fine` (narrower than about a dozen
lines) and `broad` are amplitudes in units of the sky noise, `coherence` the
smallest correlation of the broad profiles of two parts. The log suggests
`remove_banding` for `fine` above 0.04 and for `broad` above 0.06 with a
`coherence` of at least 0.5 (stripes visible once stretched; broad bands of
different filters show as colour bands). The projection of a ring or
blotch of the flats onto the columns can be as strong as a band but changes
along them (low coherence): correcting it in 1-D leaves light / dark
stripes where the ring is not, so there is no suggestion then.

## Limits

No deconvolution, noise or star reduction, no photometric colour calibration
against catalogues, no rotation to north up. Colour gradients from flats that
do not match between filters (dust donuts, vignetting) are only partly
removed: the polynomial follows smooth shapes, not rings. Banding removal
takes whole rows / columns: stripes over only part of the width, and bands
of a detector rotated against the stack grid (frames of a rotated camera
reprojected onto it), stay; rings and blotches of the flats are 2-D and
only partly projected into it (see `coherence` above).
