"""Training augmentation around the serving encoder and regional preprocessor."""

from io import BytesIO

from PIL import Image

from .evaluate_paired import VARIANTS, exposure
from server.skin_appearance import decode_photo
from server.skin_index_features import SkinFeatures as FeatureExtractor


def app_image(photo):
    with BytesIO() as buffer:
        photo.save(buffer, format="JPEG", quality=90)
        return decode_photo(buffer.getvalue())


class SkinFeatures(FeatureExtractor):
    def from_photo(self, data, variants=VARIANTS, *, reuse_original_boxes=False):
        source = decode_photo(data)
        source.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        patches, boxes = {}, None
        for variant in variants:
            photo = app_image(exposure(source, variant))
            if boxes is None or not reuse_original_boxes:
                boxes = self.boxes(photo)
            patches.update(self.patches(photo, boxes, variant))
        return self.embed(patches)
