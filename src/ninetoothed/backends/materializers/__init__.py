"""Built-in backend materializer registry."""

from ninetoothed.backends.core import Target
from ninetoothed.backends.materializers.base import MaterializerRegistry


def create_default_registry() -> MaterializerRegistry:
    from ninetoothed.backends.materializers.cuda import CudaMaterializer
    from ninetoothed.backends.materializers.tilelang import TileLangMaterializer
    from ninetoothed.backends.materializers.triton import TritonMaterializer

    registry = MaterializerRegistry()
    registry.register(TritonMaterializer())
    # 新增：注册 TRITON_CPU 的 materializer。
    # 复用 TritonMaterializer 的物化逻辑（CPU 与 GPU 生成代码结构一致），
    # 仅通过 target 参数区分，运行时由生成代码中的条件导入选择 triton_cpu。
    registry.register(TritonMaterializer(target=Target.TRITON_CPU))
    registry.register(CudaMaterializer())
    registry.register(TileLangMaterializer())

    return registry


_DEFAULT_REGISTRY: MaterializerRegistry | None = None


def materializer_for(target: Target | str):
    global _DEFAULT_REGISTRY

    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = create_default_registry()

    return _DEFAULT_REGISTRY.get(target)


__all__ = ["create_default_registry", "materializer_for"]
