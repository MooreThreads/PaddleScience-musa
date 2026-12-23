# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import importlib.util
import pathlib
import sys
import types
import typing
import unittest
from unittest import mock


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


class _FakeInferenceConfig:
    Precision = types.SimpleNamespace(Half="half", Int8="int8", Float32="float32")

    def __init__(self, *_):
        self.calls = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))

        return record


def _load_predictor_module():
    fake_inference = types.ModuleType("paddle.inference")
    fake_inference.Config = _FakeInferenceConfig
    fake_inference.Predictor = object
    fake_inference.create_predictor = lambda config: object()

    fake_paddle = types.ModuleType("paddle")
    fake_paddle.framework = types.SimpleNamespace(use_pir_api=lambda: False)
    fake_paddle.inference = fake_inference

    fake_utils = types.ModuleType("ppsci.utils")
    fake_utils.logger = types.SimpleNamespace(
        message=lambda *_: None, warning=lambda *_: None
    )
    fake_ppsci = types.ModuleType("ppsci")
    fake_ppsci.utils = fake_utils
    fake_typing_extensions = types.ModuleType("typing_extensions")
    fake_typing_extensions.Literal = typing.Literal

    module_name = "_musa_routing_base"
    spec = importlib.util.spec_from_file_location(
        module_name, REPO_ROOT / "deploy/python_infer/base.py"
    )
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules,
        {
            "paddle": fake_paddle,
            "paddle.inference": fake_inference,
            "ppsci": fake_ppsci,
            "ppsci.utils": fake_utils,
            "typing_extensions": fake_typing_extensions,
        },
    ):
        spec.loader.exec_module(module)
    return module


def _literal_values(source_path, class_name, field_name):
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for statement in node.body:
                if (
                    isinstance(statement, ast.AnnAssign)
                    and isinstance(statement.target, ast.Name)
                    and statement.target.id == field_name
                    and isinstance(statement.annotation, ast.Subscript)
                ):
                    return {
                        value.value
                        for value in ast.walk(statement.annotation.slice)
                        if isinstance(value, ast.Constant)
                    }
    raise AssertionError(f"{class_name}.{field_name} annotation not found")


class TestMusaConfiguration(unittest.TestCase):
    def test_solver_and_inference_configuration_accept_musa(self):
        config_source = REPO_ROOT / "ppsci/utils/config.py"

        self.assertIn("musa", _literal_values(config_source, "SolverConfig", "device"))
        self.assertIn("musa", _literal_values(config_source, "InferConfig", "device"))


class TestMusaNativeInferenceRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = _load_predictor_module()

    def _create_config(self, device):
        predictor = object.__new__(self.base.Predictor)
        predictor.pdmodel_path = "model.pdmodel"
        predictor.pdiparams_path = "model.pdiparams"
        predictor.device = device
        predictor.engine = "native"
        predictor.precision = "fp32"
        predictor.ir_optim = True
        predictor.gpu_mem = 500
        predictor.gpu_id = mock.sentinel.logical_device
        predictor.max_batch_size = 10
        predictor.min_subgraph_size = 15
        predictor.num_cpu_threads = 2

        with mock.patch.object(self.base.osp, "exists", return_value=True):
            _, config = predictor._create_paddle_predictor()
        return config

    def test_musa_uses_only_custom_device_route(self):
        config = self._create_config("musa")
        route_calls = [
            call
            for call in config.calls
            if call[0] in {"enable_custom_device", "enable_use_gpu", "disable_gpu"}
        ]

        self.assertEqual(route_calls, [("enable_custom_device", ("musa",), {})])

    def test_cpu_and_gpu_routes_remain_distinct_from_musa(self):
        cpu_calls = self._create_config("cpu").calls
        gpu_calls = self._create_config("gpu").calls

        self.assertIn(("disable_gpu", (), {}), cpu_calls)
        self.assertNotIn(("enable_custom_device", ("musa",), {}), cpu_calls)
        self.assertIn("enable_use_gpu", [call[0] for call in gpu_calls])
        self.assertNotIn(("enable_custom_device", ("musa",), {}), gpu_calls)

    def test_device_validation_accepts_musa(self):
        predictor = object.__new__(self.base.Predictor)

        self.assertIsNone(predictor._check_device("musa"))


if __name__ == "__main__":
    unittest.main()
