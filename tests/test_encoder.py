"""Adapter contract tests with fakes; these do not validate pretrained weights."""

import contextlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from skillcir.encoders import OpenCLIPEncoder


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)
        self.devices = []

    def to(self, device):
        self.devices.append(device)
        return self

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeImage:
    def __init__(self, value):
        self.value = value
        self.closed = False
        self.converted = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def convert(self, mode):
        assert mode == "RGB"
        self.converted = FakeImage(self.value)
        return self.converted

    def close(self):
        self.closed = True


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.to.return_value = self.model
        self.model.float.return_value = self.model
        self.model.eval.return_value = self.model
        self.model.encode_text.side_effect = lambda inputs: inputs
        self.model.encode_image.side_effect = lambda inputs: inputs
        self.tokenizer = Mock(side_effect=lambda texts: FakeTensor([[len(t), 1] for t in texts]))
        self.preprocess = Mock(side_effect=lambda image: FakeTensor([image.value, 1]))
        self.clip = SimpleNamespace(
            create_model_and_transforms=Mock(return_value=(self.model, None, self.preprocess)),
            get_tokenizer=Mock(return_value=self.tokenizer),
        )
        self.torch = SimpleNamespace(
            device=Mock(side_effect=lambda device: device),
            inference_mode=Mock(side_effect=contextlib.nullcontext),
            stack=Mock(side_effect=lambda values: FakeTensor(np.stack([v.values for v in values]))),
        )
        self.images = []

        def open_image(path):
            image = FakeImage(int(Path(path).stem))
            self.images.append(image)
            return image

        self.pil = ModuleType("PIL")
        self.pil.Image = SimpleNamespace(open=Mock(side_effect=open_image))
        self.modules = patch.dict(sys.modules, {
            "open_clip": self.clip, "torch": self.torch, "PIL": self.pil,
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def encoder(self, **kwargs):
        return OpenCLIPEncoder("ViT-B-32", "laion2b_s34b_b79k", batch_size=2, **kwargs)

    def test_explicit_fp32_cpu_eval_loading(self):
        encoder = self.encoder()
        self.clip.create_model_and_transforms.assert_called_once_with(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device="cpu", precision="fp32"
        )
        self.clip.get_tokenizer.assert_called_once_with("ViT-B-32")
        self.model.to.assert_called_once_with("cpu")
        self.model.float.assert_called_once_with()
        self.model.eval.assert_called_once_with()
        self.assertEqual(encoder.encoder_id, "open_clip:ViT-B-32:laion2b_s34b_b79k")

    def test_text_batching_order_normalization_dtype(self):
        encoder = self.encoder(device="cuda:1")
        actual = encoder.encode_texts(["a", "bbbb", "cc"])
        expected = np.array([[1, 1], [4, 1], [2, 1]], dtype=np.float32)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(self.tokenizer.call_args_list[0].args, (["a", "bbbb"],))
        self.assertEqual(self.tokenizer.call_args_list[1].args, (["cc"],))
        self.assertEqual(self.model.encode_text.call_count, 2)
        self.assertEqual(self.torch.inference_mode.call_count, 1)
        for call in self.model.encode_text.call_args_list:
            self.assertEqual(call.args[0].devices, ["cuda:1"])

    def test_images_are_batched_rgb_closed_and_in_order(self):
        actual = self.encoder().encode_images([Path("3.jpg"), "1.png", "2.webp"])
        expected = np.array([[3, 1], [1, 1], [2, 1]], dtype=np.float32)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual([len(call.args[0]) for call in self.torch.stack.call_args_list], [2, 1])
        self.assertTrue(all(image.closed and image.converted.closed for image in self.images))
        self.assertEqual(self.model.encode_image.call_count, 2)
        self.assertEqual(self.torch.inference_mode.call_count, 1)

    def test_images_close_even_when_preprocessing_fails(self):
        self.preprocess.side_effect = RuntimeError("invalid image")
        with self.assertRaisesRegex(RuntimeError, "invalid image"):
            self.encoder().encode_images(["1.png"])
        self.assertTrue(self.images[0].closed)
        self.assertTrue(self.images[0].converted.closed)

    def test_invalid_configuration_does_not_load_model(self):
        for params in (
            {"model_name": ""}, {"pretrained": " "}, {"device": ""},
            {"batch_size": 0}, {"batch_size": -1}, {"batch_size": 1.5}, {"batch_size": True},
        ):
            kwargs = {"model_name": "ViT-B-32", "pretrained": "public_tag"}
            kwargs.update(params)
            with self.subTest(params=params), self.assertRaises(ValueError):
                OpenCLIPEncoder(**kwargs)
        self.clip.create_model_and_transforms.assert_not_called()

    def test_pretrained_argument_is_required(self):
        with self.assertRaises(TypeError):
            OpenCLIPEncoder("ViT-B-32")

    def test_empty_and_invalid_inputs(self):
        encoder = self.encoder()
        for values in ([], [""], ["  "], [None], ["ok", 7]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                encoder.encode_texts(values)
        for values in ([], [""], [" "], [None], [2]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                encoder.encode_images(values)
        for method, value in ((encoder.encode_texts, "abc"), (encoder.encode_images, Path("1.png"))):
            with self.assertRaises(TypeError):
                method(value)

    def test_invalid_model_outputs(self):
        encoder = self.encoder()
        for array in ([1, 2], [[1, 2], [3, 4]], [[]], [[0, 0]], [[np.nan, 1]], [[np.inf, 1]]):
            self.model.encode_text.side_effect = None
            self.model.encode_text.return_value = FakeTensor(array)
            with self.subTest(array=array), self.assertRaises(ValueError):
                encoder.encode_texts(["one"])

    def test_local_checkpoint_id_does_not_expose_directories(self):
        encoder = OpenCLIPEncoder("ViT-B-32", "/home/user/checkpoints/weights.pt")
        self.assertIn("local:", encoder.encoder_id)
        self.assertNotIn("weights.pt", encoder.encoder_id)
        self.assertNotIn("company", encoder.encoder_id)
        self.assertNotIn("/home/user", encoder.encoder_id)

    def test_missing_optional_dependency_has_actionable_error(self):
        with patch.dict(sys.modules, {"open_clip": None}):
            with self.assertRaisesRegex(ImportError, "optional open-clip-torch and torch"):
                self.encoder()


if __name__ == "__main__":
    unittest.main()
