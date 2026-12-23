#!/usr/bin/env python3
"""Fail-closed PaddleScience CPU/MUSA MLP forward/backward comparison."""

from __future__ import annotations

import json
import os

import numpy as np


THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

RTOL = 1e-5
ATOL = 1e-6


def run_mlp(paddle, ppsci, device: str, parameter_values):
    # Construct deterministically on CPU, then copy the model to the requested
    # place. This keeps random parameter initialization outside the MUSA oracle;
    # every retained value is overwritten below with the shared CPU fixture.
    paddle.device.set_device("cpu")
    model = ppsci.arch.MLP(
        input_keys=("x",),
        output_keys=("u",),
        num_layers=2,
        hidden_size=8,
        activation="tanh",
    )
    model.to(device)
    paddle.device.set_device(device)
    if paddle.device.get_device() != device:
        raise RuntimeError(
            f"requested {device}, but Paddle selected {paddle.device.get_device()}"
        )
    named_parameters = list(model.named_parameters())
    if parameter_values is None:
        parameter_values = {
            name: np.linspace(
                -0.2 + index * 0.01,
                0.2 + index * 0.01,
                int(np.prod(parameter.shape)),
                dtype=np.float32,
            ).reshape(parameter.shape)
            for index, (name, parameter) in enumerate(named_parameters)
        }
    if tuple(parameter_values) != tuple(name for name, _ in named_parameters):
        raise RuntimeError("CPU and MUSA MLP parameter names differ")
    for name, parameter in named_parameters:
        if tuple(parameter.shape) != parameter_values[name].shape:
            raise RuntimeError(f"CPU and MUSA parameter shape differs for {name}")
        parameter.set_value(parameter_values[name])

    input_values = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(8, 1)
    x = paddle.to_tensor(input_values, place=device, stop_gradient=False)
    target = paddle.square(x)
    prediction = model({"x": x})["u"]
    loss = paddle.mean(paddle.square(prediction - target))
    loss.backward()

    gradients = {name: parameter.grad for name, parameter in named_parameters}
    tensors = [x, prediction, loss, x.grad]
    tensors.extend(parameter for _, parameter in named_parameters)
    tensors.extend(gradients.values())
    if any(tensor is None for tensor in tensors):
        raise RuntimeError(f"{device} backward omitted an input or parameter gradient")
    expected_place = device.split(":", 1)[0]
    bad_places = [
        str(tensor.place)
        for tensor in tensors
        if expected_place not in str(tensor.place).lower()
    ]
    if bad_places:
        raise RuntimeError(
            f"{device} execution used tensors on unexpected places={bad_places}"
        )
    if not all(np.isfinite(tensor.numpy()).all() for tensor in tensors):
        raise RuntimeError(f"{device} forward or backward produced a non-finite tensor")

    return parameter_values, {
        "output": prediction.numpy(),
        "loss": loss.numpy(),
        "input_gradient": x.grad.numpy(),
        "parameter_gradients": {
            name: gradient.numpy() for name, gradient in gradients.items()
        },
        "places": sorted({str(tensor.place) for tensor in tensors}),
    }


def compare(name: str, cpu_value, musa_value) -> float:
    np.testing.assert_allclose(
        musa_value,
        cpu_value,
        rtol=RTOL,
        atol=ATOL,
        err_msg=f"CPU/MUSA mismatch for {name}",
    )
    return float(np.max(np.abs(musa_value - cpu_value)))


def main() -> None:
    bad_threads = {
        name: os.environ.get(name)
        for name in THREAD_ENV
        if os.environ.get(name) != "2"
    }
    if bad_threads:
        raise RuntimeError(f"thread pools must all equal 2, got {bad_threads}")

    import paddle
    import ppsci
    from paddle.base import core

    custom_types = paddle.device.get_all_custom_device_type()
    available = paddle.device.get_available_custom_device()
    reported_musa_devices = [
        device for device in available if device.split(":", 1)[0] == "musa"
    ]
    if "musa" not in custom_types:
        raise RuntimeError(f"Paddle-MUSA is not loaded; custom device types={custom_types}")
    musa_device_count = core.get_custom_device_count("musa")
    # Paddle reports a singleton custom device by its bare type ("musa"),
    # while set_device/get_device use its indexed logical name ("musa:0").
    # Require both the singleton runtime count and that exact reported form;
    # run_mlp independently verifies that selecting musa:0 really succeeds.
    if musa_device_count != 1 or reported_musa_devices not in (["musa"], ["musa:0"]):
        raise RuntimeError(
            "expected exactly scheduler-visible logical musa:0; "
            f"available custom devices={available}, count={musa_device_count}"
        )

    parameter_values, cpu = run_mlp(paddle, ppsci, "cpu", None)
    _, musa = run_mlp(paddle, ppsci, "musa:0", parameter_values)

    maximum_absolute_differences = {
        "output": compare("output", cpu["output"], musa["output"]),
        "loss": compare("loss", cpu["loss"], musa["loss"]),
        "input_gradient": compare(
            "input_gradient", cpu["input_gradient"], musa["input_gradient"]
        ),
        "parameter_gradients": {
            name: compare(
                f"parameter_gradient:{name}",
                cpu["parameter_gradients"][name],
                musa["parameter_gradients"][name],
            )
            for name in cpu["parameter_gradients"]
        },
    }

    print(
        json.dumps(
            {
                "verdict": "GO",
                "paddle": paddle.__version__,
                "musa_device": paddle.device.get_device(),
                "available_musa_devices_reported": reported_musa_devices,
                "logical_musa_devices": ["musa:0"],
                "musa_device_count": musa_device_count,
                "model": "ppsci.arch.MLP",
                "hidden_layers": 2,
                "forward_shape": list(musa["output"].shape),
                "cpu_loss": float(cpu["loss"]),
                "musa_loss": float(musa["loss"]),
                "parameter_gradients_compared": len(cpu["parameter_gradients"]),
                "maximum_absolute_differences": maximum_absolute_differences,
                "tolerances": {"rtol": RTOL, "atol": ATOL},
                "cpu_tensor_places": cpu["places"],
                "musa_tensor_places": musa["places"],
                "finite": True,
                "thread_pools": {name: os.environ[name] for name in THREAD_ENV},
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
