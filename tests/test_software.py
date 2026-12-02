import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from robosilicon.data import SPLITS, episode_seeds, generate, sha256
from robosilicon.fixed import FixedPolicy, Layer, export_rom, pack, quantize, requantize
from robosilicon.sim import HORIZON, PALETTE, Tabletop, preprocess


class TabletopTests(unittest.TestCase):
    def test_seed_replay_and_expert(self):
        for seed in (1000, 1001, 1002, 30015, 30018, 30023):
            first, second = Tabletop(seed), Tabletop(seed)
            while not first.done:
                self.assertEqual(first.task, second.task)
                np.testing.assert_array_equal(first.observe().image, second.observe().image)
                self.assertEqual(preprocess(first.observe()).shape, (16,))
                first.step(first.expert())
                second.step(second.expert())
            self.assertTrue(first.success, f"seed {seed}: {first.reason}")
            self.assertEqual(first.steps, second.steps)

    def test_timeout_and_terminal_step(self):
        env = Tabletop(1000)
        for _ in range(HORIZON):
            env.step(np.array([0, 0, -1]))
        self.assertEqual(env.reason, "timeout")
        self.assertFalse(env.success)
        with self.assertRaises(RuntimeError):
            env.step(np.array([0, 0, -1]))

    def test_wrong_object_release_fails(self):
        env = Tabletop(1000)
        wrong = 1 - env.task[0]
        env.robot[:] = env.objects[wrong]
        env.step(np.array([0, 0, 1]))
        self.assertEqual(env.held, wrong)
        env.step(np.array([0, 0, -1]))
        self.assertEqual(env.reason, "incorrect release")

    def test_camera_conditioning_moves_the_centroids(self):
        env = Tabletop(1000)
        obs = env.observe()
        obs.task = (0, 0)
        left = preprocess(obs)
        obs.task = (1, 1)
        right = preprocess(obs)
        np.testing.assert_array_equal(left[:4], right[4:8])
        np.testing.assert_array_equal(left[4:8], right[:4])
        np.testing.assert_array_equal(left[11:15], [1, 0, 1, 0])
        obs.image[(obs.image == PALETTE[0]).all(axis=-1)] = 0
        with self.assertRaisesRegex(ValueError, "missing a palette marker"):
            preprocess(obs)

    def test_splits_are_disjoint_and_reproducible(self):
        splits = [set(episode_seeds(name)) for name in SPLITS]
        self.assertEqual(len(set.union(*splits)), sum(map(len, splits)))
        with self.assertRaises(ValueError):
            episode_seeds("train", 9001)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.dict(SPLITS, {name: (start, 3) for name, (start, _) in SPLITS.items()}):
                generate(root / "a", 3)
                generate(root / "b", 3)
            for name in (*[name + ".npz" for name in SPLITS], "manifest.json"):
                self.assertEqual(sha256(root / "a" / name), sha256(root / "b" / name))
            with np.load(root / "a/test.npz", allow_pickle=False) as data:
                self.assertEqual(len(data["image_indices"]), 3)
                self.assertEqual(data["images"].shape, (3, 40, 40, 3))
                self.assertEqual(len(np.unique(data["episode"][data["image_indices"]])), 3)


class FixedPolicyTests(unittest.TestCase):
    def test_signed_ties_saturation_and_relu(self):
        values = np.array([-1000, -6, -2, -1, 0, 1, 2, 6, 1000], dtype=np.int32)
        np.testing.assert_array_equal(
            requantize(values, 2, False), [-127, -2, -1, 0, 0, 0, 1, 2, 127]
        )
        np.testing.assert_array_equal(
            requantize(values, 2, True), [0, 0, 0, 0, 0, 0, 1, 2, 127]
        )
        np.testing.assert_array_equal(
            quantize(np.array([-128, -1.5, -0.5, 0.5, 1.5, 128]), 1), [-127, -2, -1, 1, 2, 127]
        )

    def test_dot_product_with_minus_128_bias_and_padded_rom(self):
        layer = Layer(np.array([[1, 2], [-2, 1], [1, -1]], dtype=np.int8),
                      np.array([19, -1, 5], dtype=np.int32), 2, 1)
        policy = FixedPolicy((1, .5), (layer,))
        x = np.array([-128, 3], dtype=np.int8)
        np.testing.assert_array_equal(layer.forward(x, False), [-26, 65, -32])
        np.testing.assert_array_equal(policy.decode(policy.forward(x)), [-13, 32.5, -16])
        self.assertEqual(pack(x, 8), "0380")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            policy.save(root / "int8.npz")
            np.testing.assert_array_equal(FixedPolicy.load(root / "int8.npz").forward(x), [-26, 65, -32])
            export_rom(policy, root)
            self.assertEqual((root / "weights.hex").read_text().splitlines(), ["0001fe01", "00ff0102"])
            self.assertEqual((root / "biases.hex").read_text().strip(), "0000000000000005ffffffff00000013")

    def test_accumulator_bound_with_adversarial_input(self):
        with self.assertRaisesRegex(ValueError, "overflow"):
            Layer(np.array([[-127]], dtype=np.int8),
                  np.array([2**31 - 1024], dtype=np.int32), 2, 1)


if __name__ == "__main__":
    unittest.main()
