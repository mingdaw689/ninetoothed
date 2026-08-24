"""测试自适应分发（默认 backend=None 行为）。

本测试套件验证 NineToothed 的运行时设备分发功能：
- backend=None（默认）返回 AdaptiveHandle
- 懒编译：仅在首次使用特定设备时编译
- 缓存复用：后续调用复用已编译的后端
- 错误处理：无 tensor、不支持的设备、AOT 模式等
"""

import pytest
import torch

from ninetoothed import Symbol, Tensor, jit, make
from ninetoothed.compiler.runtime import AdaptiveHandle, Handle

from tests.utils import get_available_devices


def test_default_returns_adaptive_handle():
    """验证 backend=None（默认）返回 AdaptiveHandle。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x, y):
        return x.tile((BLOCK_SIZE,)), y.tile((BLOCK_SIZE,))

    def application(x, y):
        return x + y

    tensors = (Tensor(1), Tensor(1))
    kernel = make(arrangement, application, tensors)  # backend=None (默认)

    assert isinstance(kernel, AdaptiveHandle)


def test_explicit_backend_returns_handle():
    """验证显式指定 backend 返回标准 Handle。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x, y):
        return x.tile((BLOCK_SIZE,)), y.tile((BLOCK_SIZE,))

    def application(x, y):
        return x + y

    tensors = (Tensor(1), Tensor(1))
    kernel = make(arrangement, application, tensors, backend="triton")

    assert isinstance(kernel, Handle)
    assert not isinstance(kernel, AdaptiveHandle)


def test_lazy_compilation_cpu():
    """验证 CPU 后端在首次 CPU 调用时才编译。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x, y, out):
        return (
            x.tile((BLOCK_SIZE,)),
            y.tile((BLOCK_SIZE,)),
            out.tile((BLOCK_SIZE,)),
        )

    def application(x, y, out):
        out = x + y  # noqa: F841

    tensors = (Tensor(1), Tensor(1), Tensor(1))
    kernel = make(arrangement, application, tensors)

    # 初始状态：没有编译任何后端
    assert len(kernel._handles) == 0

    x_cpu = torch.randn(1024, device="cpu")
    y_cpu = torch.randn(1024, device="cpu")
    out_cpu = torch.empty_like(x_cpu)

    # 首次 CPU 调用：触发 CPU 后端编译
    kernel(x_cpu, y_cpu, out_cpu, BLOCK_SIZE=1024)

    # 验证：仅 CPU 后端被编译
    assert "cpu" in kernel._handles
    assert "cuda" not in kernel._handles
    assert torch.allclose(out_cpu, x_cpu + y_cpu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_lazy_compilation_gpu():
    """验证 GPU 后端在首次 GPU 调用时才编译。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x, y, out):
        return (
            x.tile((BLOCK_SIZE,)),
            y.tile((BLOCK_SIZE,)),
            out.tile((BLOCK_SIZE,)),
        )

    def application(x, y, out):
        out = x + y  # noqa: F841

    tensors = (Tensor(1), Tensor(1), Tensor(1))
    kernel = make(arrangement, application, tensors)

    x_gpu = torch.randn(1024, device="cuda")
    y_gpu = torch.randn(1024, device="cuda")
    out_gpu = torch.empty_like(x_gpu)

    # 首次 GPU 调用：触发 GPU 后端编译
    kernel(x_gpu, y_gpu, out_gpu, BLOCK_SIZE=1024)

    # 验证：仅 GPU 后端被编译
    assert "cuda" in kernel._handles
    assert "cpu" not in kernel._handles
    assert torch.allclose(out_gpu, x_gpu + y_gpu)


def test_reuse_compiled_backend():
    """验证后续调用复用已编译的后端。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x, y, out):
        return (
            x.tile((BLOCK_SIZE,)),
            y.tile((BLOCK_SIZE,)),
            out.tile((BLOCK_SIZE,)),
        )

    def application(x, y, out):
        out = x + y  # noqa: F841

    tensors = (Tensor(1), Tensor(1), Tensor(1))
    kernel = make(arrangement, application, tensors)

    x_cpu = torch.randn(1024, device="cpu")
    y_cpu = torch.randn(1024, device="cpu")
    out_cpu = torch.empty_like(x_cpu)

    # 首次调用
    kernel(x_cpu, y_cpu, out_cpu, BLOCK_SIZE=1024)
    handle_first = kernel._handles["cpu"]

    # 再次调用
    kernel(x_cpu, y_cpu, out_cpu, BLOCK_SIZE=1024)
    handle_second = kernel._handles["cpu"]

    # 验证：使用的是同一个 Handle 对象（缓存复用）
    assert handle_first is handle_second


def test_warmup_precompiles():
    """验证 warmup() 预编译后端。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x, y):
        return x.tile((BLOCK_SIZE,)), y.tile((BLOCK_SIZE,))

    def application(x, y):
        return x + y

    tensors = (Tensor(1), Tensor(1))
    kernel = make(arrangement, application, tensors)

    # 初始：没有编译
    assert len(kernel._handles) == 0

    # 预编译所有后端
    kernel.warmup()

    # 验证：两个后端都已编译
    assert "cpu" in kernel._handles
    assert "cuda" in kernel._handles


def test_no_tensor_raises():
    """验证无 tensor 参数时抛出清晰的错误。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x):
        return x.tile((BLOCK_SIZE,))

    def application(x):
        return x

    tensors = (Tensor(1),)
    kernel = make(arrangement, application, tensors)

    # 调用时不传 tensor，只传 meta 参数
    with pytest.raises(ValueError, match="未找到 torch.Tensor"):
        kernel(BLOCK_SIZE=1024)


def test_unsupported_device_raises():
    """验证不支持的设备类型抛出清晰的错误。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x, y):
        return x.tile((BLOCK_SIZE,)), y.tile((BLOCK_SIZE,))

    def application(x, y):
        return x + y

    tensors = (Tensor(1), Tensor(1))
    kernel = make(arrangement, application, tensors)

    # 模拟一个不支持的设备类型（需要有 shape 属性才能通过设备检测）
    class MockTensor:
        class MockDevice:
            type = "mps"  # Metal Performance Shaders

        device = MockDevice()
        shape = (1024,)  # 添加 shape 属性

    with pytest.raises(ValueError, match="不支持的设备类型 'mps'"):
        kernel(MockTensor(), MockTensor(), BLOCK_SIZE=1024)


def test_aot_mode_raises():
    """验证 AOT 模式下自适应分发抛出错误。"""

    def arrangement(x):
        return x

    def application(x):
        return x

    tensors = (Tensor(1),)

    # AOT 模式（caller="cuda"）不支持自适应分发
    with pytest.raises(ValueError, match="自适应分发.*仅支持 JIT 模式"):
        make(arrangement, application, tensors, caller="cuda")


def test_jit_decorator_adaptive():
    """验证 @jit 装饰器默认使用自适应分发。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    @jit
    def kernel(
        x: Tensor(1).tile((BLOCK_SIZE,)),
        y: Tensor(1).tile((BLOCK_SIZE,)),
        out: Tensor(1).tile((BLOCK_SIZE,)),
    ):
        out = x + y  # noqa: F841

    # 验证返回 AdaptiveHandle
    assert isinstance(kernel, AdaptiveHandle)

    x_cpu = torch.randn(1024, device="cpu")
    y_cpu = torch.randn(1024, device="cpu")
    out_cpu = torch.empty_like(x_cpu)

    kernel(x_cpu, y_cpu, out_cpu, BLOCK_SIZE=1024)
    assert torch.allclose(out_cpu, x_cpu + y_cpu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cross_device_correctness():
    """验证同一个 kernel 在 CPU 和 GPU 上都能正确执行。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x, y, out):
        return (
            x.tile((BLOCK_SIZE,)),
            y.tile((BLOCK_SIZE,)),
            out.tile((BLOCK_SIZE,)),
        )

    def application(x, y, out):
        out = x + y  # noqa: F841

    tensors = (Tensor(1), Tensor(1), Tensor(1))
    kernel = make(arrangement, application, tensors)

    # CPU 执行
    x_cpu = torch.randn(4096, device="cpu")
    y_cpu = torch.randn(4096, device="cpu")
    out_cpu = torch.empty_like(x_cpu)
    kernel(x_cpu, y_cpu, out_cpu, BLOCK_SIZE=1024)

    # GPU 执行
    x_gpu = x_cpu.cuda()
    y_gpu = y_cpu.cuda()
    out_gpu = torch.empty_like(x_gpu)
    kernel(x_gpu, y_gpu, out_gpu, BLOCK_SIZE=1024)

    # 验证两者结果一致
    expected = x_cpu + y_cpu
    assert torch.allclose(out_cpu, expected)
    assert torch.allclose(out_gpu.cpu(), expected)


def test_kernel_cpu_property():
    """验证 .kernel_cpu 属性强制编译 CPU 后端。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x):
        return x.tile((BLOCK_SIZE,))

    def application(x):
        return x

    tensors = (Tensor(1),)
    kernel = make(arrangement, application, tensors)

    # 初始：未编译
    assert "cpu" not in kernel._handles

    # 访问 .kernel_cpu 强制编译
    cpu_handle = kernel.kernel_cpu

    # 验证：CPU 后端已编译
    assert "cpu" in kernel._handles
    assert isinstance(cpu_handle, Handle)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_kernel_gpu_property():
    """验证 .kernel_gpu 属性强制编译 GPU 后端。"""
    BLOCK_SIZE = Symbol("BLOCK_SIZE", meta=True)

    def arrangement(x):
        return x.tile((BLOCK_SIZE,))

    def application(x):
        return x

    tensors = (Tensor(1),)
    kernel = make(arrangement, application, tensors)

    # 初始：未编译
    assert "cuda" not in kernel._handles

    # 访问 .kernel_gpu 强制编译
    gpu_handle = kernel.kernel_gpu

    # 验证：GPU 后端已编译
    assert "cuda" in kernel._handles
    assert isinstance(gpu_handle, Handle)
