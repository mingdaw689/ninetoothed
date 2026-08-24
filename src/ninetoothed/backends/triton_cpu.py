"""Triton-CPU backend implementation.

Triton-CPU 后端用于在 CPU 上执行 Triton 内核。它使用 triton_cpu 包而非标准的 triton 包。
代码生成逻辑与 GPU Triton 后端相同（语法完全一致），差异仅在运行时导入不同的模块.

设计理念：
- 复用 GPU Triton 的 SSA emitter（语法一致）
- 在生成的代码中通过条件导入选择 triton_cpu
- 调度策略可针对 CPU 特性优化（如更大的 BLOCK_SIZE）
"""

from typing import TYPE_CHECKING, Any, Mapping

from ninetoothed.backends.core import (
    Artifact,
    Backend,
    Capability,
    Target,
)
from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.triton import TARGET_CPU
from ninetoothed.compiler.layout import LayoutTransfer
from ninetoothed.compiler.passes import (
    Context,
    OptimizeSchedule,
    ScheduleCandidate,
)
from ninetoothed.ir import Kernel

if TYPE_CHECKING:
    from ninetoothed.compiler.passes import Registry


class TritonCPUBackend(Backend):
    """Triton-CPU 后端实现.

    该后端生成的代码语法与 GPU Triton 相同，但在运行时会导入 triton_cpu 模块。
    适用于在 CPU 上执行 Triton 风格的内核代码。
    """

    name = Target.TRITON_CPU
    capability = Capability(
        name=name,
        emits_source=True,
        can_execute=True,
        requires_external_compiler=True,
        notes=(
            "Triton-CPU backend for CPU execution.",
            "Uses triton_cpu package; syntax identical to GPU triton.",
            "Generated code conditionally imports triton_cpu based on backend tag.",
        ),
    )

    def emit(self, kernel: Kernel) -> Artifact:
        """生成 Triton-CPU 代码.

        复用标准 Triton emitter 生成代码，然后修改 artifact 的 backend 标记为 TRITON_CPU。
        这样在 materializer 阶段可以识别并使用 triton_cpu 模块.

        Args:
            kernel: 要编译的内核 IR

        Returns:
            标记为 TRITON_CPU 后端的 Artifact
        """
        # 使用 CPU 版本的 emitter target 生成代码。
        # 这样生成的源码头部会写入 _BACKEND = 'triton_cpu'，运行时条件导入 triton_cpu。
        artifact = common.emit(kernel, TARGET_CPU)

        # 修改 backend 标记为 TRITON_CPU
        return Artifact(
            backend=Target.TRITON_CPU,
            kernel_name=artifact.kernel_name,
            language=artifact.language,
            sources=artifact.sources,
            entrypoint=artifact.entrypoint,
            metadata=artifact.metadata,
        )


class TritonCPUOptimizeSchedule(OptimizeSchedule):
    """Triton-CPU 的调度优化 pass.

    CPU 的最优调度策略可能与 GPU 不同：
    - CPU 通常受益于更大的 BLOCK_SIZE（减少循环开销）
    - 不需要考虑 warp/shared memory 的硬件限制
    - 可能更偏好简单的 tiling 而非复杂的 stage pipelining

    当前实现：暂时复用 GPU Triton 的调度逻辑，未来可根据 CPU 特性定制。
    """

    name = "ssa.triton_cpu.optimize_schedule"
    supported_backends = (Target.TRITON_CPU,)

    def schedule_candidates(
        self,
        analysis: Mapping[str, Any],
        schedule: Mapping[str, Any],
        context: Context,
    ) -> tuple[ScheduleCandidate, ...]:
        """生成 CPU 调度候选方案.

        当前策略：
        - 对于 layout-transfer，使用较大的 tile size（CPU 缓存友好）
        - 对于 blocked-linalg，保持与 GPU 类似的策略（未来可优化）

        Args:
            analysis: 内核分析结果
            schedule: 当前调度配置
            context: 编译上下文

        Returns:
            调度候选方案的元组
        """
        if schedule.get("granularity") == "layout-transfer":
            transfer = schedule.get("layout_transfer")

            if not isinstance(transfer, LayoutTransfer) or not transfer.requires_tiling:
                return ()

            # CPU 偏好更大的 tile size 以减少循环开销
            return (
                ScheduleCandidate(
                    name="cpu-transpose-32x32",
                    schedule={
                        "tile": {"block_m": 32, "block_n": 32},
                        "num_warps": 1,  # CPU 不使用 warp 概念
                        "num_stages": 1,
                    },
                    tags=("layout-transfer", "cpu-default"),
                ),
                ScheduleCandidate(
                    name="cpu-transpose-64x64",
                    schedule={
                        "tile": {"block_m": 64, "block_n": 64},
                        "num_warps": 1,
                        "num_stages": 1,
                    },
                    tags=("layout-transfer", "cpu-throughput"),
                ),
            )

        del analysis, context

        if schedule.get("granularity") != "blocked-linalg":
            return ()

        # 对于矩阵乘法等操作，CPU 也使用 blocking 但可能偏好不同的 tile size
        return (
            ScheduleCandidate(
                name="cpu-balanced",
                schedule={
                    "tile": {"block_m": 64, "block_n": 64, "block_k": 64},
                    "num_warps": 1,  # CPU 不使用 warp
                    "num_stages": 1,  # CPU 不需要多 stage pipelining
                },
                tags=("default", "cpu-optimized"),
            ),
            ScheduleCandidate(
                name="cpu-small",
                schedule={
                    "tile": {"block_m": 32, "block_n": 32, "block_k": 64},
                    "num_warps": 1,
                    "num_stages": 1,
                },
                constraints={"max_m": 256, "max_n": 256, "max_k": 256},
                tags=("small-problem",),
            ),
            ScheduleCandidate(
                name="cpu-large",
                schedule={
                    "tile": {"block_m": 128, "block_n": 128, "block_k": 64},
                    "num_warps": 1,
                    "num_stages": 1,
                },
                tags=("throughput",),
            ),
        )

    def optimization_policy(
        self,
        backend: Target,
        analysis: Mapping[str, Any],
        schedule: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """CPU 优化策略.

        CPU 的优化策略与 GPU 不同：
        - num_warps 固定为 1（CPU 概念不同）
        - num_stages 通常为 1（不需要软件 pipelining）

        Args:
            backend: 后端类型
            analysis: 分析结果
            schedule: 调度配置

        Returns:
            优化策略字典
        """
        del backend
        granularity = str(schedule.get("granularity", "elementwise-grid"))

        # 所有 granularity 类型都使用简单的 CPU 配置
        if granularity == "exp-reduction-dot-region":
            return {
                "schedule": {"num_warps": 1, "num_stages": 1},
            }

        if granularity == "layout-transfer":
            return {
                "schedule": {"num_warps": 1, "num_stages": 1},
            }

        if granularity == "blocked-linalg":
            # CPU 不需要特殊的低精度 intrinsic 优化
            return {
                "preserve_linalg": False,
                "schedule": {"num_warps": 1, "num_stages": 1},
            }

        if granularity == "parallel-reduction":
            return {"schedule": {"num_warps": 1, "num_stages": 1}}

        return {"schedule": {"num_warps": 1, "num_stages": 1}}


def register_ssa_passes(registry: "Registry") -> None:
    """注册 Triton-CPU 的 SSA 编译 passes.

    将 TritonCPUOptimizeSchedule pass 注册到编译器 pass registry 中.

    Args:
        registry: Pass registry 实例
    """
    from ninetoothed.backends.registry import register_pass_bundle

    register_pass_bundle(
        registry,
        backend=Target.TRITON_CPU,
        optimize_schedule=TritonCPUOptimizeSchedule,
    )
