import unittest
import numpy as np
import tensorflow as tf
from run_dynamic_fusion import FeatureGate, WeightedConcat, derived, make_models, shuffle_recording_gates


class DynamicFusionTests(unittest.TestCase):
    def test_feature_axes(self):
        x = np.tile(np.arange(32, dtype=np.float32)[None, :, None], (2, 1, 40))
        features = derived(x)
        np.testing.assert_allclose(features["DeltaLogMel"][:, 2:-2], 1, atol=1e-5)
        np.testing.assert_allclose(np.median(features["MedianLogMel"], axis=1), 0)

    def test_gate_modes_and_mixing(self):
        context = tf.constant([[1., 0.], [0., 1.]])
        for mode in ("uniform", "global", "dynamic"):
            gate = FeatureGate(mode)
            gate(context)
            gate.projection.set_weights([np.array([[2., -2.], [-2., 2.]], dtype=np.float32), np.zeros(2)])
            result = gate(context).numpy()
            np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)
            if mode == "dynamic":
                self.assertGreater(abs(result[0, 0] - result[1, 0]), .9)
            else:
                np.testing.assert_allclose(result[0], result[1])
        mixed = WeightedConcat()([tf.ones((2, 3)), tf.ones((2, 3))*2,
                                  tf.constant([[1., 0.], [0., 1.]])]).numpy()
        np.testing.assert_allclose(mixed[0], [1, 1, 1, 0, 0, 0])
        np.testing.assert_allclose(mixed[1], [0, 0, 0, 2, 2, 2])

    def test_cluster_shuffle(self):
        index = np.repeat(np.arange(4), 3)
        gates = np.column_stack((np.arange(12)/12, 1-np.arange(12)/12))
        result = shuffle_recording_gates(gates, index, np.random.default_rng(42))
        for group in range(4):
            np.testing.assert_allclose(result[index == group], np.tile(result[index == group][0], (3, 1)))
        np.testing.assert_allclose(result.mean(axis=0), gates.mean(axis=0))

    def test_matching_shapes_and_parameters(self):
        counts = []
        for mode in ("uniform", "global", "dynamic"):
            tf.keras.backend.clear_session()
            model, probe, head = make_models(13, mode)
            counts.append(model.count_params())
            values = [np.zeros((2, 32, 40, 1), np.float32), np.zeros((2, 32, 13, 1), np.float32)]
            output = probe(values, training=False)
            self.assertEqual(tuple(output[0].shape), (2, 8))
            self.assertEqual(tuple(output[2].shape), (2, 128))
            self.assertEqual(tuple(head.input_shape), (None, 256))
        self.assertEqual(len(set(counts)), 1)


if __name__ == "__main__":
    unittest.main()
