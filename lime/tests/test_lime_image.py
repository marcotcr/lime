import unittest

import numpy as np

from lime.lime_image import LimeImageExplainer


class TestImageSegmentLabels(unittest.TestCase):
    def test_neighborhood_columns_correspond_to_sorted_segment_ids(self):
        image = np.ones((2, 2, 3))
        segments = np.array([[9, 2], [9, 2]])

        def predict(images):
            return images[:, 0, [1, 0], 0]

        explainer = LimeImageExplainer(random_state=42)
        data, predictions = explainer.data_labels(
            image, np.zeros_like(image), segments, predict,
            num_samples=25, batch_size=4, progress_bar=False)
        np.testing.assert_array_equal(predictions, data)

    def test_one_based_segments_keep_their_ids_in_explanations(self):
        image = np.ones((2, 2, 3))
        segments = np.array([[1, 2], [1, 2]])

        def predict(images):
            score = images[:, 0, 1, 0]
            return np.column_stack((1 - score, score))

        explainer = LimeImageExplainer(random_state=42)
        explanation = explainer.explain_instance(
            image, predict, hide_color=0, top_labels=1, num_samples=100,
            segmentation_fn=lambda image: segments, progress_bar=False)
        np.testing.assert_array_equal(explanation.segments, segments)
        self.assertEqual(explanation.local_exp[1][0][0], 2)
        _, mask = explanation.get_image_and_mask(1, num_features=1)
        np.testing.assert_array_equal(mask, segments == 2)
