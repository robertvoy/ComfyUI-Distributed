import copy
from contextlib import contextmanager

import torch

from .logging import debug_log
from .usdu_utils import resize_region, resize_tensor


@contextmanager
def crop_model_cond(model, crop_regions, init_size, canvas_size, tile_size, latent_crop=False):
    """Clone model and crop compatible model patches for tile-local sampling.

    The clone gets cropped copies. The patch objects are shared with the original
    model (and ComfyUI's cached MODEL output), so they are never changed.
    """
    try:
        patched_model = model.clone()
    except Exception:
        # Fallback to original model when clone/patch access is unavailable.
        yield model
        return

    patches = (
        patched_model
        .model_options
        .get("transformer_options", {})
        .get("patches", {})
    )
    tile_patches = {}  # id(shared patch) -> cropped copy; one patch can sit in several lists
    for _module, module_patches in patches.items():
        for patch in module_patches:
            if id(patch) in tile_patches:
                continue
            if type(patch).__name__ not in ("DiffSynthCnetPatch", "ZImageControlPatch"):
                continue
            try:
                tile_patches[id(patch)] = ModelPatchCropper(patch).crop(crop_regions, canvas_size, tile_size, latent_crop)
            except Exception as exc:
                debug_log(f"crop_model_cond: patch crop skipped for {type(patch).__name__}: {exc}")
    for name, module_patches in patches.items():
        # clone() copies the dicts, so this only changes the clone.
        patches[name] = [tile_patches.get(id(patch), patch) for patch in module_patches]
    yield patched_model


class ModelPatchCropper:
    """Builds a tile-local copy of a model patch; the shared patch is left as it is."""

    def __init__(self, patch):
        self.patch = patch
        self.patch_class = type(patch).__name__
        required_attrs = (
            "image",
            "model_patch",
            "vae",
            "strength",
        )
        missing = [attr for attr in required_attrs if not hasattr(patch, attr)]
        if missing:
            raise AttributeError(
                f"{self.patch_class} missing required attrs: {', '.join(missing)}"
            )

    def crop(self, crop_regions, canvas_size, tile_size, latent_crop=True):
        patch = self.patch

        if not isinstance(crop_regions, list):
            crop_regions = [crop_regions]

        # Stretch the crops the way the tile image is. ComfyUI would cut them to the tile's shape.
        size = tile_size[::-1]  # (H, W)

        def crop_image(image):
            if image is None:
                return None
            crops = []
            for crop_region in crop_regions:
                x1, y1, x2, y2 = resize_region(crop_region, canvas_size, (image.shape[2], image.shape[1]))
                crops.append(image[:, y1:y2, x1:x2, :])
            return resize_tensor(torch.cat(crops, dim=0).movedim(-1, 1), size, mode="area").movedim(1, -1)

        def crop_mask(mask):
            # A mask can have its own resolution; its last two dims are (H, W).
            if mask is None:
                return None
            crops = []
            for crop_region in crop_regions:
                x1, y1, x2, y2 = resize_region(crop_region, canvas_size, (mask.shape[-1], mask.shape[-2]))
                crops.append(mask[..., y1:y2, x1:x2])
            cropped = torch.cat(crops, dim=0)
            return resize_tensor(cropped.flatten(0, -3).unsqueeze(1), size).reshape(*cropped.shape[:-2], *size)

        tile_patch = copy.copy(patch)
        cropped_image = crop_image(patch.image)
        if latent_crop:
            image_size = (patch.image.shape[2], patch.image.shape[1])  # (W,H)
            tile_patch.image = cropped_image
            downscale_ratio = patch.vae.spacial_compression_encode()
            cropped_latents = []
            for crop_region in crop_regions:
                resized_crop = resize_region(crop_region, canvas_size, image_size)
                x1, y1, x2, y2 = tuple(x // downscale_ratio for x in resized_crop)
                cropped_latent = patch.encoded_image[:, :, y1:y2, x1:x2]
                cropped_latents.append(cropped_latent)
            tile_patch.encoded_image = torch.cat(cropped_latents, dim=0)
            tile_patch.encoded_image_size = (
                tile_patch.encoded_image.shape[2] * downscale_ratio,
                tile_patch.encoded_image.shape[3] * downscale_ratio,
            )
        else:
            # Pass only what this patch has: DiffSynthCnetPatch takes no inpaint_image.
            kwargs = {}
            if hasattr(patch, "inpaint_image"):
                kwargs["inpaint_image"] = crop_image(patch.inpaint_image)
            if hasattr(patch, "mask"):
                kwargs["mask"] = crop_mask(patch.mask)
            if hasattr(patch, "sigma_range"):
                kwargs["sigma_range"] = patch.sigma_range
            tile_patch.__init__(patch.model_patch, patch.vae, cropped_image, patch.strength, **kwargs)
        return tile_patch
